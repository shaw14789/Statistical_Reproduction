import argparse
import math
import sys
import traceback

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import MODEL, ROOT, append, load, now, save, verify_lock
from detector import Detector, key_matrix

sys.path.insert(0, str(ROOT / 'code/vendor'))
from quality_endpoint_attribution import ScoreJob, collate_nll_batch, encode_nll_item, make_rouge_scorer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['calibration', 'test'], required=True)
    parser.add_argument('--worker', type=int, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    verify_lock()
    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=False, local_files_only=True)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
        device_map={'': 0}, local_files_only=True, low_cpu_mem_usage=True,
        attn_implementation='sdpa').eval()
    detector = Detector(key_matrix())
    rouge, rouge_backend = make_rouge_scorer('rouge_score', True)
    dataset = {row['sample_id']: row for row in load(ROOT / 'data/prompts.json')}
    files = sorted((ROOT / 'generation' / args.stage).glob('p*.json'))
    assert len(files) == (600 if args.stage == 'calibration' else 2400)
    owned = [path for ordinal, path in enumerate(files) if ordinal % args.workers == args.worker]
    pending = [path for path in owned if not (ROOT / 'scores' / args.stage / path.name).exists()]
    for start in range(0, len(pending), 5):
        batch = [load(path) for path in pending[start:start + 5]]
        scored = []
        encoded = []
        valid_offsets = []
        for offset, row in enumerate(batch):
            result = {field: row[field] for field in ('sample_id', 'repeat', 'condition', 'split')}
            result.update({'created_utc': now(), 'generation_status': row['status'],
                           'nll_status': 'missing', 'detector_status': 'missing', 'rouge_status': 'missing',
                           'nll_model': str(MODEL), 'same_as_generation_model': True})
            text = row['text']
            tokens = tokenizer.encode(text, add_special_tokens=False)
            try:
                if len(tokens) < 2:
                    raise ValueError('Fewer than two detector tokens (locked invalidity rule)')
                detector_result = detector.score(tokens)
                if not math.isfinite(detector_result['evidence_score']):
                    raise ValueError('Nonfinite detector score')
                result.update(detector_result)
                result['detector_status'] = 'ok'
            except Exception as exc:
                result['detector_error'] = repr(exc)
            try:
                if not text.strip():
                    raise ValueError('Empty decoded text')
                result['rouge_l_f1'] = float(rouge(text, dataset[row['sample_id']]['natural']))
                result['rouge_backend'] = rouge_backend
                result['rouge_status'] = 'ok'
            except Exception as exc:
                result['rouge_error'] = repr(exc)
            try:
                job = ScoreJob(key=str(pending[start + offset].name), algorithm='ExpEdit',
                    sample_id=str(row['sample_id']), source_kind=row['condition'], run_index=row['repeat'],
                    prompt=row['prompt'], text=text, reference=dataset[row['sample_id']]['natural'])
                item = encode_nll_item(tokenizer, job, 'prompt_conditioned', 2048)
                assert not item[2], 'Unexpected NLL truncation'
                encoded.append(item)
                valid_offsets.append(offset)
            except Exception as exc:
                result['nll_error'] = repr(exc)
            raw_tokens = row['generated_token_ids']
            if raw_tokens and raw_tokens[-1] == tokenizer.eos_token_id:
                raw_tokens = raw_tokens[:-1]
            grams = [tuple(raw_tokens[position:position + 4]) for position in range(max(0, len(raw_tokens) - 3))]
            result.update({'output_tokens_excluding_terminal_eos': len(raw_tokens),
                'output_words': len(text.split()), 'text_nonempty': bool(text.strip()),
                'distinct_4': len(set(grams)) / len(grams) if grams else None,
                'repeated_4gram': (len(grams) - len(set(grams))) / len(grams) if grams else None,
                'fourgram_status': 'ok' if grams else 'fewer_than_four_tokens',
                'mean_support_size': float(np.mean(row['support_sizes'])),
                'minimum_support_size': min(row['support_sizes']), 'maximum_support_size': max(row['support_sizes']),
                'mean_retained_mass': float(np.mean(row['retained_masses']))})
            scored.append(result)
        if encoded:
            inputs, labels, masks = collate_nll_batch(torch, encoded, tokenizer.pad_token_id, model.device)
            try:
                with torch.inference_mode():
                    logits = model(input_ids=inputs, attention_mask=masks).logits[:, :-1].float()
                    targets = labels[:, 1:]
                    losses = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                        targets.reshape(-1), ignore_index=-100, reduction='none').reshape(targets.shape)
                    counts = targets.ne(-100).sum(1)
                    means = losses.sum(1) / counts
                for batch_index, offset in enumerate(valid_offsets):
                    mean_nll = float(means[batch_index].item())
                    if not math.isfinite(mean_nll):
                        scored[offset]['nll_error'] = 'Nonfinite NLL'
                        continue
                    scored[offset].update({'nll_status': 'ok', 'nll': mean_nll,
                        'nll_token_count': int(counts[batch_index].item()), 'nll_truncated': False,
                        'nll_mask': 'prompt and right padding -100; decoded text retokenized without special tokens, no added EOS'})
            except Exception:
                append(ROOT / 'logs/scoring_failures.jsonl', {'created_utc': now(), 'stage': args.stage,
                    'source_files': [str(path) for path in pending[start:start + 5]],
                    'traceback': traceback.format_exc()})
                raise
        for path, result in zip(pending[start:start + 5], scored):
            save(ROOT / 'scores' / args.stage / path.name, result)
        print(f'{now()} score worker={args.worker} stage={args.stage} completed={min(start+5,len(pending))}/{len(pending)}', flush=True)
    save(ROOT / 'scores' / args.stage / f'worker_{args.worker}.done.json', {'completed_utc': now(), 'owned': len(owned)})


if __name__ == '__main__':
    main()

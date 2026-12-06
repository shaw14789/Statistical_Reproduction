import argparse
import os
import sys
import time
import traceback

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import CONDITIONS, MODEL, ROOT, append, load, now, save, sha256, verify_lock
from detector import key_matrix

sys.path.insert(0, str(ROOT / 'code/vendor'))
from adaptive_core import adaptive_mass_exponential, categorical_from_uniform, fixed_topk_exponential


def generate_group(model, tokenizer, prompt, sample_id, repeat, matrix, max_tokens=256):
    seed = 20261109 + repeat * 1000003 + sample_id
    matched_rng = torch.Generator(device=model.device).manual_seed(seed + 104729)
    categorical_rng = torch.Generator(device=model.device).manual_seed(seed + 224737)
    shift_rng = torch.Generator(device='cpu').manual_seed(seed + 13007)
    shift = int(torch.randint(256, (1,), generator=shift_rng).item())
    encoded = tokenizer.encode(prompt, return_tensors='pt', add_special_tokens=True).to(model.device)
    inputs = encoded.repeat(5, 1)
    attention_mask = torch.ones_like(inputs)
    past = None
    generated = [[] for _ in CONDITIONS]
    sizes = [[] for _ in CONDITIONS]
    masses = [[] for _ in CONDITIONS]
    online_nll = [[] for _ in CONDITIONS]
    active = [True] * 5
    for position in range(max_tokens):
        with torch.inference_mode():
            output = model(input_ids=inputs if past is None else inputs[:, -1:],
                           attention_mask=attention_mask, past_key_values=past, use_cache=True)
        probabilities = torch.softmax(output.logits[:, -1, :32000].float(), dim=-1)
        past = output.past_key_values
        matched = torch.rand((1, 32000), generator=matched_rng, device=model.device)
        categorical = torch.rand((1, 1), generator=categorical_rng, device=model.device)
        keyed = matrix[(shift + position) % 256].unsqueeze(0)
        selected = []
        step_sizes = []
        step_masses = []
        for index, condition in enumerate(CONDITIONS):
            probability = probabilities[index:index + 1]
            if index == 0:
                token = categorical_from_uniform(probability, categorical)
                width = torch.tensor([32000], device=model.device)
                mass = torch.tensor([1.0], device=model.device)
            else:
                uniforms = matched if '_m_' in condition else keyed
                if condition.startswith('old_'):
                    token, audit = fixed_topk_exponential(probability, uniforms, 12)
                else:
                    token, audit = adaptive_mass_exponential(probability, uniforms, 0.90, min_k=1, max_k=0)
                width, mass = audit['support_size'], audit['retained_mass']
            selected.append(token.reshape(()))
            step_sizes.append(width.reshape(()))
            step_masses.append(mass.reshape(()))
        tokens = torch.stack(selected)
        token_list = tokens.tolist()
        step_nll = -torch.log(probabilities.gather(1, tokens[:, None]).squeeze(1).clamp_min(torch.finfo(torch.float32).tiny))
        for index, token_id in enumerate(token_list):
            if active[index]:
                generated[index].append(token_id)
                sizes[index].append(step_sizes[index])
                masses[index].append(step_masses[index])
                online_nll[index].append(step_nll[index])
                if token_id == tokenizer.eos_token_id:
                    active[index] = False
        if not any(active):
            break
        inputs = torch.cat((inputs, tokens[:, None]), dim=1)
        attention_mask = torch.cat((attention_mask, attention_mask.new_ones((5, 1))), dim=1)
    records = []
    for index, condition in enumerate(CONDITIONS):
        token_ids = generated[index]
        records.append({'created_utc': now(), 'algorithm': 'ExpEdit', 'status': 'ok',
            'sample_id': sample_id, 'repeat': repeat, 'condition': condition, 'prompt': prompt,
            'generation_seed': seed, 'u_seed': seed + 224737, 'm_seed': seed + 104729,
            'shift_seed': seed + 13007, 'key': 42, 'keyed_shift': shift if '_w_' in condition else None,
            'text': tokenizer.decode(token_ids, skip_special_tokens=True).strip(),
            'generated_token_ids': token_ids, 'generated_token_count': len(token_ids),
            'stopped_by_eos': bool(token_ids and token_ids[-1] == tokenizer.eos_token_id),
            'support_sizes': torch.stack(sizes[index]).cpu().tolist(),
            'retained_masses': torch.stack(masses[index]).cpu().tolist(),
            'online_selected_token_nll': torch.stack(online_nll[index]).cpu().tolist(),
            'online_nll_includes_terminal_eos': True})
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['preflight', 'calibration', 'test'], required=True)
    parser.add_argument('--worker', type=int, default=0)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    lock = None
    if args.stage != 'preflight':
        lock = verify_lock()
    if args.stage == 'test':
        threshold = load(ROOT / 'calibration_thresholds.json')
        assert threshold['status'] == 'locked'
        assert threshold['protocol_sha256'] == sha256(ROOT / 'PROTOCOL_LOCKED.json')
        assert sha256(ROOT / 'code/analyze.py') == threshold['analysis_code_sha256']
    tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=False, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
        device_map={'': 0}, local_files_only=True, low_cpu_mem_usage=True,
        attn_implementation='sdpa').eval()
    assert len(tokenizer) == model.config.vocab_size == 32000
    matrix_numpy = key_matrix()
    matrix = torch.from_numpy(matrix_numpy).to(model.device)
    dataset = load(ROOT / 'data/prompts.json')
    selected = [row for row in dataset if row['split'] == args.stage]
    if args.stage == 'preflight':
        selected = dataset[:1]
    output = ROOT / 'generation' / args.stage
    output.mkdir(parents=True, exist_ok=True)
    save(output / f'worker_{args.worker}.manifest.json', {
        'created_utc': now(), 'stage': args.stage, 'worker': args.worker, 'workers': args.workers,
        'protocol_sha256': sha256(ROOT / 'PROTOCOL_LOCKED.json') if lock else None,
        'model_path': str(MODEL), 'dtype': 'bfloat16', 'attention': 'sdpa',
        'device': torch.cuda.get_device_name(), 'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'conditions': CONDITIONS, 'key_matrix_sha256': __import__('hashlib').sha256(matrix_numpy.tobytes()).hexdigest(),
        'recovery': 'Independent prompt-repeat block streams reconstructed from seed; compare any existing valid cell before completing missing cells; never replace valid outputs.'})
    start = time.monotonic()
    completed_groups = 0
    for ordinal, row in enumerate(selected):
        if ordinal % args.workers != args.worker:
            continue
        for repeat in range(1 if args.stage == 'preflight' else 3):
            files = [output / f'p{row["sample_id"]:03d}_r{repeat}_{condition}.json' for condition in CONDITIONS]
            if all(path.exists() for path in files):
                continue
            try:
                records = generate_group(model, tokenizer, row['prompt'], row['sample_id'], repeat,
                                         matrix, 32 if args.stage == 'preflight' else 256)
                for path, record in zip(files, records):
                    if path.exists():
                        saved = load(path)
                        assert saved['generated_token_ids'] == record['generated_token_ids'], 'Recovery drift'
                    else:
                        record['split'] = row['split'] if args.stage != 'preflight' else 'temporary_preflight'
                        save(path, record)
                completed_groups += 1
                print(f'{now()} worker={args.worker} stage={args.stage} sample={row["sample_id"]} repeat={repeat} groups={completed_groups} elapsed={time.monotonic()-start:.1f}', flush=True)
            except Exception:
                append(ROOT / 'logs/generation_failures.jsonl', {'created_utc': now(), 'stage': args.stage,
                    'sample_id': row['sample_id'], 'repeat': repeat, 'traceback': traceback.format_exc()})
                raise
    save(output / f'worker_{args.worker}.done.json', {'completed_utc': now(),
         'groups_generated_this_invocation': completed_groups, 'elapsed_seconds': time.monotonic() - start})


if __name__ == '__main__':
    main()

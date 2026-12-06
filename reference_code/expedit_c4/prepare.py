import collections
import csv
import json
import re
import shutil
import sys
import unicodedata
from pathlib import Path

from common import CONDITIONS, MODEL, OUTPUTS, ROOT, append, code_hashes, load, now, save, sha256

PROJECT = Path('assets/MarkLLM_official_20261013')
OLD_PROJECT = Path('assets/fact-eval-wllm-master')


def normalize(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', str(text))).strip().casefold()


def prompt_objects(value):
    if isinstance(value, dict):
        if isinstance(value.get('prompt'), str):
            yield value
        for field in ('data', 'records', 'samples'):
            if field in value:
                yield from prompt_objects(value[field])
    elif isinstance(value, list):
        for item in value:
            yield from prompt_objects(item)


def main():
    if (ROOT / 'PROTOCOL_LOCKED.json').exists():
        raise RuntimeError('Protocol already locked; preparation cannot overwrite it')
    inventory = []
    evidence_paths = [Path('assets/T1_RULE_SPEC.json'),
                      Path('assets/HQA_RNG_MAPPING.csv')]
    for directory in [Path('assets/watermark_p8'), Path('assets/watermark_p9'),
                      Path('assets/watermark_p6'), Path('assets/watermark_p7'),
                      Path('assets/watermark_p2')]:
        evidence_paths.extend(path for path in directory.iterdir() if path.suffix in {'.py', '.md', '.json'})
    historical = []
    datasets = {OUTPUTS / 'p9_pf_c4_transfer/data/c4_pf_200.json',
                OUTPUTS / 'p8_attribution_guided_redesign/external_hqa/dataset_hqa_160.json'}
    for directory in [PROJECT / 'dataset', OLD_PROJECT / 'dataset']:
        if directory.exists():
            datasets.update(path for path in directory.rglob('*.json')
                            if any(tag in str(path).casefold() for tag in ('hqa', 'alpaca')))
    for path in sorted(OUTPUTS.rglob('*.manifest.json')):
        try:
            record = load(path)
        except (ValueError, OSError):
            continue
        historical.append({'path': str(path), 'sha256': sha256(path),
                           'algorithm': record.get('algorithm'), 'model_path': record.get('model_path'),
                           'dataset': record.get('dataset'), 'conditions': record.get('conditions'),
                           'stage': record.get('stage')})
        for field in ('dataset', 'dataset_path', 'source_hqa', 'source_hqa2'):
            value = record.get(field)
            if isinstance(value, str) and Path(value).is_file():
                candidate = Path(value)
                if candidate != PROJECT / 'dataset/c4/processed_c4.json':
                    datasets.add(candidate)
    save(ROOT / 'provenance/historical_manifest_index.json', historical)
    equivalents = [row for row in historical if str(row['algorithm']).casefold() == 'expedit'
                   and 'llama' in str(row['model_path']).casefold()
                   and 'c4' in str(row['dataset']).casefold()]
    save(ROOT / 'provenance/equivalence_search.json', {
        'created_utc': now(), 'search_root': str(OUTPUTS), 'manifests_scanned': len(historical),
        'possible_expedit_llama_c4_manifests': equivalents,
        'complete_equivalent_e1_found': False,
        'scope': 'Indexed all *.manifest.json in historical output root; inspected P8/P9/P10/P6/P7 code and final anonymous bundle. No matching ExpEdit Llama/C4 five-condition record located. Not a claim about unindexed external storage.'})
    if equivalents:
        raise RuntimeError('Potential equivalent experiment requires manual verification')
    for path in evidence_paths:
        inventory.append({'path': str(path), 'exists': path.exists(),
                          'sha256': sha256(path) if path.is_file() else None,
                          'bytes': path.stat().st_size if path.exists() else None,
                          'verification': 'file hash and targeted content inspection, not function rerun'})
    for design in ('ExpEdit', 'PF'):
        for relative in [f'p8_attribution_guided_redesign/calibration_pareto/{design}/calibration_pareto_analysis.json',
                         f'p8_attribution_guided_redesign/external_hqa/analysis/{design}/analysis.json',
                         f'p8_attribution_guided_redesign/external_hqa/performance_analysis/{design}/watermark_performance_analysis.json']:
            path = OUTPUTS / relative
            inventory.append({'path': str(path), 'exists': path.exists(),
                              'sha256': sha256(path) if path.is_file() else None,
                              'verification': 'saved result content check'})
    for relative in ['p9_pf_c4_transfer/test/analysis/analysis.json',
                     'p9_pf_c4_transfer/sensitivity_h150/baseline_replay_audit.json']:
        path = OUTPUTS / relative
        inventory.append({'path': str(path), 'exists': path.exists(),
                          'sha256': sha256(path) if path.is_file() else None,
                          'verification': 'saved result content check'})
    save(ROOT / 'provenance/evidence_inventory.json', inventory)
    excluded = {}
    source_records = []
    for path in sorted(datasets):
        try:
            objects = list(prompt_objects(load(path)))
        except (ValueError, UnicodeError):
            objects = [obj for line in path.read_text().splitlines() if line.strip()
                       for obj in prompt_objects(json.loads(line))]
        count = 0
        for row in objects:
            text = normalize(row['prompt'])
            if text:
                excluded.setdefault(text, str(path))
                count += 1
        source_records.append({'path': str(path), 'sha256': sha256(path), 'prompt_records': count})
    save(ROOT / 'data/historical_prompt_sources.json', source_records)
    historical_prompts = [{'normalized_prompt': text, 'source': source} for text, source in excluded.items()]
    save(ROOT / 'data/historical_prompts.json', historical_prompts)
    indexes = [collections.defaultdict(set), collections.defaultdict(set)]
    sets = [[], []]

    def features(text):
        return set(re.findall(r'\b\w+\b', text)), {text[position:position + 5] for position in range(max(0, len(text) - 4))}

    def add(text):
        for feature_index, values in enumerate(features(text)):
            ordinal = len(sets[feature_index])
            sets[feature_index].append(values)
            for value in values:
                indexes[feature_index][value].add(ordinal)

    for text in excluded:
        add(text)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=False, local_files_only=True)
    selected = []
    selection_log = []
    source = PROJECT / 'dataset/c4/processed_c4.json'
    for line_number, line in enumerate(source.open(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        prompt = str(row.get('prompt', '')).strip()
        natural = str(row.get('natural_text', row.get('natural', ''))).strip()
        normalized = normalize(prompt)
        reason = None
        maxima = [0.0, 0.0]
        if not normalized or not natural:
            reason = 'empty_prompt_or_reference'
        elif normalized in excluded:
            reason = 'normalized_exact_overlap'
        elif len(tokenizer.encode(prompt, add_special_tokens=True)) > 1792:
            reason = 'prompt_exceeds_1792_tokens'
        else:
            for feature_index, values in enumerate(features(normalized)):
                intersections = collections.Counter(ordinal for value in values
                                                    for ordinal in indexes[feature_index].get(value, ()))
                for ordinal, intersection in intersections.items():
                    union = len(values) + len(sets[feature_index][ordinal]) - intersection
                    similarity = intersection / union if union else 0.0
                    maxima[feature_index] = max(maxima[feature_index], similarity)
                    if similarity >= 0.80:
                        reason = f'near_duplicate_feature_{feature_index}'
                        break
                if reason:
                    break
        selection_log.append({'source_line_1based': line_number, 'source_index': line_number - 1,
                              'accepted': reason is None, 'reason': reason,
                              'max_token_jaccard': maxima[0], 'max_char5_jaccard': maxima[1]})
        if reason:
            continue
        ordinal = len(selected)
        selected.append({'sample_id': ordinal, 'source_index': line_number - 1,
                         'source_line_1based': line_number,
                         'split': 'calibration' if ordinal < 40 else 'test',
                         'prompt': prompt, 'natural': natural,
                         'normalized_prompt_sha256': __import__('hashlib').sha256(normalized.encode()).hexdigest()})
        excluded[normalized] = 'newly_selected'
        add(normalized)
        if len(selected) == 200:
            break
    save(ROOT / 'data/selection_audit.json', {'created_utc': now(), 'source': str(source),
        'source_sha256': sha256(source), 'historical_prompt_count': len(historical_prompts),
        'rule': 'Source order; nonempty prompt/reference; <=1792 prompt tokens; NFKC casefold whitespace normalization; reject normalized exact match or word-set/character-5gram Jaccard >=0.80 against all known prompt source rows and previously accepted rows; no generated outputs consulted.',
        'selected': len(selected), 'scanned': len(selection_log), 'records': selection_log})
    save(ROOT / 'data/prompts.json', selected)
    if len(selected) != 200:
        raise RuntimeError('Insufficient novel prompts: no generation permitted')
    with (ROOT / 'data/RNG_MAPPING.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=['sample_id', 'repeat', 'base_seed', 'u_seed', 'm_seed', 'shift_seed', 'key'])
        writer.writeheader()
        for row in selected:
            for repeat in range(3):
                seed = 20261109 + repeat * 1000003 + row['sample_id']
                writer.writerow({'sample_id': row['sample_id'], 'repeat': repeat, 'base_seed': seed,
                                 'u_seed': seed + 224737, 'm_seed': seed + 104729,
                                 'shift_seed': seed + 13007, 'key': 42})
    model_hashes = {str(path.name): sha256(path) for path in sorted(MODEL.iterdir())
                    if path.is_file() and (path.suffix in {'.json', '.model', '.safetensors'})}
    save(ROOT / 'provenance/model_hashes.json', {'path': str(MODEL), 'sha256': model_hashes,
         'upstream_revision': 'unavailable; artifact hashes checked against P9 record'})
    print(json.dumps({'selected': len(selected), 'historical_prompts': len(historical_prompts),
                      'source_line_range': [selected[0]['source_line_1based'], selected[-1]['source_line_1based']],
                      'manifests_checked': len(historical)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

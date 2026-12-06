import argparse
import csv
import itertools
import math
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from common import CONDITIONS, ROOT, load, now, save, sha256


def write_csv(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(field for row in records for field in row))
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def jaccard(left, right):
    left_words = set(re.findall(r'\b\w+\b', left.casefold()))
    right_words = set(re.findall(r'\b\w+\b', right.casefold()))
    union = left_words | right_words
    return len(left_words & right_words) / len(union) if union else 0.0


def cross(left, right):
    return float(np.mean([jaccard(first['text'], second['text']) for first in left for second in right]))


def within(group):
    return float(np.mean([jaccard(first['text'], second['text']) for first, second in itertools.combinations(group, 2)]))


def valid_text(group):
    return len(group) == 3 and all(re.search(r'\b\w+\b', row['text']) for row in group)


def threshold_from_m(scores):
    values = [float(value) for value in np.unique(scores) if np.mean(scores >= value) <= 0.05 + 1e-12]
    return min(values) if values else float(np.nextafter(max(scores), np.inf))


def detection(matched, keyed, threshold):
    matched, keyed = np.asarray(matched), np.asarray(keyed)
    if not len(matched) or not len(keyed):
        return {'valid_prompts_per_class': 0, 'status': 'no_valid_prompts'}
    false_positives = int((matched >= threshold).sum())
    true_positives = int((keyed >= threshold).sum())
    false_negatives = len(keyed) - true_positives
    denominator = 2 * true_positives + false_positives + false_negatives
    return {'valid_prompts_per_class': len(matched), 'threshold': threshold,
        'auroc': float(roc_auc_score([0]*len(matched) + [1]*len(keyed), np.r_[matched, keyed])),
        'fpr': false_positives / len(matched), 'tpr': true_positives / len(keyed),
        'f1': 2 * true_positives / denominator if denominator else 0.0,
        'false_positives': false_positives, 'true_positives': true_positives,
        'false_negatives': false_negatives, 'status': 'ok'}


def collect(root, stage):
    dataset = [row for row in load(root / 'data/prompts.json') if row['split'] == stage]
    generated, scored = {}, {}
    input_hashes = {}
    for directory, destination in [(root / 'generation' / stage, generated), (root / 'scores' / stage, scored)]:
        for path in sorted(directory.glob('p*.json')):
            row = load(path)
            identity = (int(row['sample_id']), int(row['repeat']), row['condition'])
            assert identity not in destination, f'Duplicate unit {identity}'
            destination[identity] = row
            input_hashes[str(path.relative_to(root))] = sha256(path)
    expected = {(row['sample_id'], repeat, condition) for row in dataset for repeat in range(3) for condition in CONDITIONS}
    assert set(generated) <= expected and set(scored) <= expected, 'Unexpected planned unit'
    return dataset, generated, scored, expected, input_hashes


def summarize(root, stage, output, calibrate=False):
    output.mkdir(parents=True, exist_ok=True)
    dataset, generated, scored, expected, hashes = collect(root, stage)
    if calibrate:
        assert len(generated) == len(scored) == len(expected) == 600, 'Calibration incomplete'
    prompt_rows = []
    exclusions = []
    for prompt in dataset:
        sample = prompt['sample_id']
        result = {'sample_id': sample, 'source_line_1based': prompt['source_line_1based'], 'split': stage}
        groups = {condition: [generated[(sample, repeat, condition)] for repeat in range(3)
                              if (sample, repeat, condition) in generated] for condition in CONDITIONS}
        score_groups = {condition: [scored[(sample, repeat, condition)] for repeat in range(3)
                                    if (sample, repeat, condition) in scored] for condition in CONDITIONS}
        for design in ('old', 'new'):
            suffix = 'topk12' if design == 'old' else 'mass090'
            matched, keyed = f'{design}_m_{suffix}', f'{design}_w_{suffix}'
            for label, first, reference in [('mu', matched, 'standard_u'), ('wu', keyed, 'standard_u'), ('wm', keyed, matched)]:
                valid = valid_text(groups[first]) and valid_text(groups[reference])
                result[f'{design}_{label}_delta_j'] = cross(groups[first], groups[reference]) - within(groups[reference]) if valid else None
                if not valid:
                    exclusions.append({'sample_id': sample, 'endpoint': f'{design}_{label}_delta_j',
                                       'reason': 'missing generation or fewer than three nonempty word-bearing outputs per needed condition'})
            for condition in (matched, keyed):
                values = score_groups[condition]
                if len(values) == 3 and all(row.get('detector_status') == 'ok' for row in values):
                    result[f'{condition}_detector_mean'] = float(np.mean([row['evidence_score'] for row in values]))
                else:
                    result[f'{condition}_detector_mean'] = None
                    exclusions.append({'sample_id': sample, 'endpoint': f'{condition}_detector_mean',
                                       'reason': 'missing score or detector invalid; other metrics retained'})
        for condition in CONDITIONS:
            values = score_groups[condition]
            for metric, status in [('nll', 'nll_status'), ('rouge_l_f1', 'rouge_status'),
                                   ('distinct_4', 'fourgram_status'), ('repeated_4gram', 'fourgram_status'),
                                   ('output_tokens_excluding_terminal_eos', None), ('output_words', None),
                                   ('mean_support_size', None)]:
                valid = len(values) == 3 and all(row.get(metric) is not None and
                      (status is None or row.get(status) == 'ok') for row in values)
                result[f'{condition}_{metric}'] = float(np.mean([row[metric] for row in values])) if valid else None
                if not valid:
                    exclusions.append({'sample_id': sample, 'endpoint': f'{condition}_{metric}',
                                       'reason': f'missing or invalid {metric}; no automatic cross-metric exclusion'})
        for design in ('old', 'new'):
            suffix = 'topk12' if design == 'old' else 'mass090'
            for label, first, second in [('mu', f'{design}_m_{suffix}', 'standard_u'),
                                         ('wu', f'{design}_w_{suffix}', 'standard_u'),
                                         ('wm', f'{design}_w_{suffix}', f'{design}_m_{suffix}')]:
                first_value, second_value = result[f'{first}_nll'], result[f'{second}_nll']
                result[f'{design}_{label}_delta_nll'] = first_value - second_value if first_value is not None and second_value is not None else None
        prompt_rows.append(result)
    write_csv(output / 'prompt_statistics.csv', prompt_rows)
    save(output / 'endpoint_exclusions.json', exclusions)
    coverage = {'planned_prompts': len(dataset), 'planned_units': len(expected),
                'saved_generation_units': len(generated), 'saved_score_units': len(scored),
                'missing_generation': [list(identity) for identity in sorted(expected - set(generated))],
                'missing_score': [list(identity) for identity in sorted(expected - set(scored))],
                'pairing': 'All repeated records grouped by prompt; principal old/new use same complete prompt set; per-metric exclusions never propagate to unrelated metrics.'}
    save(output / 'coverage.json', coverage)
    save(output / 'input_hashes.json', hashes)
    detection_results = {}
    thresholds = {}
    detection_ids = {}
    if not calibrate:
        thresholds = load(root / 'calibration_thresholds.json')['thresholds']
    for design in ('old', 'new'):
        suffix = 'topk12' if design == 'old' else 'mass090'
        m_field, w_field = f'{design}_m_{suffix}_detector_mean', f'{design}_w_{suffix}_detector_mean'
        valid = [row for row in prompt_rows if row[m_field] is not None and row[w_field] is not None]
        matched = np.asarray([row[m_field] for row in valid])
        keyed = np.asarray([row[w_field] for row in valid])
        if calibrate:
            assert len(valid) == 40, 'Calibration detection requires all 40 prompt means'
            thresholds[design] = threshold_from_m(matched)
        detection_results[design] = detection(matched, keyed, thresholds[design])
        detection_results[design]['planned_prompts_per_class'] = len(dataset)
        detection_ids[design] = [row['sample_id'] for row in valid]
    save(output / 'detection_prompt_ids.json', detection_ids)
    save(output / 'detection.json', detection_results)
    if calibrate:
        baseline, candidate = detection_results['old'], detection_results['new']
        payload = {'status': 'locked', 'created_utc': now(), 'protocol_sha256': sha256(root / 'PROTOCOL_LOCKED.json'),
            'analysis_code_sha256': sha256(root / 'code/analyze.py'), 'thresholds': thresholds,
            'rule': 'evidence=-native_min_edit_distance; classify evidence>=threshold. Lowest distinct observed M prompt-mean score with empirical FPR<=0.05; if none, nextafter(max M,+infinity). Ties remain together, never split.',
            'calibration_results': detection_results,
            'new_eligibility': {'auroc_floor': max(0.80, baseline['auroc'] - 0.02),
                'tpr_floor': baseline['tpr'] - 0.10,
                'passed': candidate['auroc'] >= max(0.80, baseline['auroc'] - 0.02) and candidate['tpr'] >= baseline['tpr'] - 0.10},
            'consequence': 'tau remains 0.90; complete planned test after matching audit regardless of eligibility; never search another parameter',
            'calibration_input_hashes_sha256': sha256(output / 'input_hashes.json')}
        target = root / 'calibration_thresholds.json'
        if target.exists():
            old = load(target)
            assert old['thresholds'] == thresholds and old['calibration_results'] == detection_results
        else:
            save(target, payload)
        return payload
    principal = [row for row in prompt_rows if row['old_mu_delta_j'] is not None and row['new_mu_delta_j'] is not None]
    primary = {'planned_prompts': 160, 'valid_paired_prompts': len(principal),
               'excluded_prompt_ids': [row['sample_id'] for row in prompt_rows if row not in principal],
               'definition': 'R=abs(mean_p(old cross9 M/U - within3 U/U))-abs(mean_p(new cross9 M/U-within3 U/U))',
               'bootstrap_seed': 20261109, 'bootstrap_draws': 20000, 'interval': 'percentile 95%',
               'one_primary_endpoint': True}
    if principal:
        values = np.asarray([[row['old_mu_delta_j'], row['new_mu_delta_j']] for row in principal])
        indices = np.random.default_rng(20261109).integers(0, len(values), (20000, len(values)))
        estimates = values[indices].mean(axis=1)
        differences = np.abs(estimates[:, 0]) - np.abs(estimates[:, 1])
        old, new = values.mean(axis=0)
        lower, upper = np.quantile(differences, [0.025, 0.975])
        reduction = abs(old) - abs(new)
        primary.update({'theta_old': float(old), 'theta_new': float(new), 'R': float(reduction),
            'ci95_lower': float(lower), 'ci95_upper': float(upper),
            'relative_reduction': float(reduction / abs(old)) if old else None,
            'classification': '目标缩小且有区间支持' if lower > 0 else '未缩小/变差' if upper < 0 else '目标变化证据不足'})
    else:
        primary['classification'] = '因缺失记录未能完成主要终点'
    descriptions = []
    for field in prompt_rows[0]:
        if field in ('sample_id', 'split', 'source_line_1based'):
            continue
        valid = [row[field] for row in prompt_rows if row[field] is not None]
        descriptions.append({'endpoint': field, 'planned_prompts': len(dataset),
                             'valid_prompts': len(valid), 'mean': float(np.mean(valid)) if valid else None})
    paired_changes = []
    for role in ('m', 'w'):
        for metric in ('nll', 'rouge_l_f1', 'distinct_4', 'repeated_4gram', 'output_tokens_excluding_terminal_eos', 'output_words'):
            first, second = f'old_{role}_topk12_{metric}', f'new_{role}_mass090_{metric}'
            valid = [row for row in prompt_rows if row[first] is not None and row[second] is not None]
            difference = np.asarray([row[second] - row[first] for row in valid])
            item = {'role': role, 'endpoint': metric, 'direction': 'new minus old',
                    'planned_prompts': len(dataset), 'valid_paired_prompts': len(valid)}
            if len(valid):
                indices = np.random.default_rng(20261109).integers(0, len(valid), (20000, len(valid)))
                lower, upper = np.quantile(difference[indices].mean(1), [0.025, 0.975])
                item.update({'mean_change': float(difference.mean()), 'ci95_lower': float(lower), 'ci95_upper': float(upper)})
            paired_changes.append(item)
    support_summary = {}
    for condition in CONDITIONS:
        widths = [width for row in generated.values() if row['condition'] == condition for width in row['support_sizes']]
        support_summary[condition] = {'positions': len(widths), 'mean': float(np.mean(widths)) if widths else None,
             'quantiles_0_25_50_75_100': np.quantile(widths, [0, .25, .5, .75, 1]).tolist() if widths else None}
    summary = {'primary': primary, 'detection': detection_results, 'coverage': coverage,
               'companion_results_are_descriptive': True, 'nll_model_same_as_generator': True,
               'auroc_comparison_uses_design_specific_negatives': True,
               'interpretation_boundary': 'Fixed key/model/dataset/decoder setting; model and task both changed, not pure dataset effect. Delta J is not additive. Detector eligibility does not guarantee independent-test FPR.'}
    save(output / 'primary.json', primary)
    save(output / 'summary.json', summary)
    save(output / 'support_summary.json', support_summary)
    write_csv(output / 'companion_endpoints.csv', descriptions)
    write_csv(output / 'paired_metric_changes.csv', paired_changes)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--stage', choices=['calibration', 'test'], required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    result = summarize(root, args.stage, args.output or root / 'analysis' / args.stage, args.stage == 'calibration')
    print(__import__('json').dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

"""Reassemble Table S21 from saved summaries; Python standard library only."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOLERANCE = 1e-12
SCOPE = "Saved-summary reassembly and arithmetic/lock verification only; no new score classification, model scoring, calibration, confidence intervals, or significance tests."


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot():
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(ROOT.rglob('*')) if p.is_file()}


def load(name):
    return json.loads((ROOT / name).read_text(encoding='utf-8-sig'))


def equal(actual, expected, label):
    if not math.isfinite(float(actual)) or abs(float(actual) - float(expected)) > TOLERANCE:
        raise ValueError(f'{label}: {actual!r} != {expected!r}')


def count(rate, n):
    product = Decimal(str(rate)) * n
    value = product.to_integral_value()
    if abs(product - value) > Decimal('1e-10') or not 0 <= value <= n:
        raise ValueError(f'Cannot recover integer count from {rate} * {n}')
    return int(value)


def csv_rows(filename, setting, lockname):
    with (ROOT / filename).open(encoding='utf-8-sig', newline='') as handle:
        saved = list(csv.DictReader(handle))
    if len(saved) != 2:
        raise ValueError(f'{filename}: expected original and new rows')
    lock = load(lockname)
    if lock['status'] != 'locked':
        raise ValueError('Protocol is not locked')
    result = []
    for version, record in zip(('original', 'new'), saved):
        n = int(record['n_prompts'])
        if n <= 0 or record['stage'] != 'test':
            raise ValueError('Invalid sample count or split')
        choice = lock['baseline' if version == 'original' else 'selected']
        if record['design'] != choice['design']:
            raise ValueError('Design differs from locked selection')
        equal(record['threshold'], choice['detector']['threshold'], setting + ' locked threshold')
        if version == 'new':
            equal(record['parameter'], choice['parameter'], setting + ' locked parameter')
        fp, tp = count(record['fpr'], n), count(record['tpr'], n)
        for name, calculated in (('specificity', (n-fp)/n), ('precision', tp/(tp+fp)),
                                 ('f1', 2*tp/(2*tp+fp+n-tp))):
            if name in record:
                equal(record[name], calculated, setting + ' ' + name)
        result.append(dict(setting=setting, version=version, threshold=float(record['threshold']),
            auroc=float(record['auroc']), fpr=fp/n, tpr=tp/n, fp=fp, n_m=n, tp=tp, n_w=n,
            design=record['design'], parameter=float(record['parameter']),
            count_source='integer reconstruction from saved rates and n_prompts'))
    return result


def expedit_rows():
    saved = load('inputs/expedit_c4_detection.json')
    lock = load('inputs/expedit_c4_calibration_thresholds.json')
    if lock['status'] != 'locked':
        raise ValueError('ExpEdit/C4 thresholds are not locked')
    result = []
    for version, key, design, parameter in (('original','old','baseline',12), ('new','new','adaptive_mass_090',0.9)):
        record = saved[key]
        if record['status'] != 'ok':
            raise ValueError('ExpEdit/C4 saved detection not ok')
        n, fp, tp = (int(record[name]) for name in ('valid_prompts_per_class','false_positives','true_positives'))
        if not (n > 0 and 0 <= fp <= n and 0 <= tp <= n and record['false_negatives'] == n-tp):
            raise ValueError('Invalid ExpEdit/C4 direct counts')
        equal(record['threshold'], lock['thresholds'][key], 'ExpEdit/C4 locked threshold')
        equal(record['fpr'], fp/n, 'ExpEdit/C4 FPR')
        equal(record['tpr'], tp/n, 'ExpEdit/C4 TPR')
        result.append(dict(setting='ExpEdit/C4', version=version, threshold=record['threshold'],
            auroc=record['auroc'], fpr=fp/n, tpr=tp/n, fp=fp, n_m=n, tp=tp, n_w=n,
            design=design, parameter=parameter, count_source='direct saved false_positives/true_positives fields'))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path, help='New directory outside this component; never overwritten')
    args = parser.parse_args()
    output = args.output.resolve()
    if output == ROOT or ROOT in output.parents or output in ROOT.parents:
        parser.error('Output must be outside and must not contain this component')
    if output.exists():
        parser.error('Output already exists; choose a new directory')
    before = snapshot()
    provenance = load('INPUTS_PROVENANCE.json')
    for item in provenance['files']:
        if sha(ROOT / item['component_file']) != item['sha256']:
            raise ValueError('Input hash mismatch: ' + item['component_file'])
    rows = csv_rows('inputs/expedit_hqa_detection_summary.csv','ExpEdit/HQA','inputs/expedit_hqa_lock.json')
    rows += csv_rows('inputs/pf_hqa_detection_summary.csv','PF/HQA','inputs/pf_hqa_lock.json')
    rows += expedit_rows()
    rows += csv_rows('inputs/pf_c4_detection_summary.csv','PF/C4','inputs/pf_c4_lock.json')
    expected = load('inputs/S21_VERIFIED_SOURCE_ROWS.json')['rows']
    if len(rows) != 8 or len(expected) != 8:
        raise ValueError('Expected exactly eight rows')
    errors = []
    for row, reference in zip(rows, expected):
        for name in ('setting','version','design','fp','n_m','tp','n_w'):
            if row[name] != reference[name]:
                raise ValueError(f'{row["setting"]}/{row["version"]}: {name} differs')
        for name in ('threshold','auroc','fpr','tpr','parameter'):
            equal(row[name], reference[name], row['setting'] + '/' + name)
            errors.append(abs(row[name] - reference[name]))
    after = snapshot()
    if before != after:
        raise RuntimeError('Component source changed during replay')
    output.mkdir(parents=True)
    fields = ['setting','version','threshold','auroc','fpr','fp','n_m','tpr','tp','n_w','design','parameter']
    with (output / 'S21.csv').open('w',encoding='utf-8',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in rows)
    lines = ['Table S21. Saved detection summary reassembly','',
        '| Setting | Version | Threshold | AUROC | FPR (FP / n M) | TPR (TP / n W) |',
        '| --- | --- | ---: | ---: | --- | --- |']
    for row in rows:
        lines.append(f'| {row["setting"]} | {row["version"]} | {row["threshold"]:.5f} | {row["auroc"]:.5f} | {row["fpr"]:.5f} ({row["fp"]}/{row["n_m"]}) | {row["tpr"]:.5f} ({row["tp"]}/{row["n_w"]}) |')
    lines += ['',SCOPE,'Rates use prompt-level class counts and each version’s own M negatives. Calibration AUROC is distinct from saved test AUROC; only frozen thresholds/choices are checked against calibration locks. Display values use five decimal places; comparisons use full precision.','']
    (output / 'S21.md').write_text('\n'.join(lines),encoding='utf-8')
    audit = dict(status='PASS', rows_checked=len(rows), maximum_absolute_error=max(errors), tolerance=TOLERANCE,
        scope=SCOPE, recorded_utc=datetime.now(timezone.utc).isoformat(), new_score_classification=False,
        confidence_intervals_computed=False, source_before=before, source_after=after,
        source_before_after_identical=before==after, input_files_verified=len(provenance['files']),
        rows=rows, full_precision_lock_records_checked=4)
    (output / 'AUDIT.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({key:audit[key] for key in ('status','rows_checked','maximum_absolute_error','source_before_after_identical')},ensure_ascii=False))


if __name__ == '__main__':
    main()

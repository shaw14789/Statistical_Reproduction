import argparse
import hashlib
import importlib
import sys
import time

import numpy as np
import torch
from scipy import stats

from common import ROOT, load, now, save, sha256
from detector import Detector, key_matrix

sys.path.insert(0, str(ROOT / 'code/vendor'))
from adaptive_core import adaptive_mass_exponential, categorical_from_uniform, fixed_topk_exponential


def main():
    torch.set_num_threads(1)
    started = time.monotonic()
    generator = torch.Generator().manual_seed(20261109)
    result = {'created_utc': now(), 'selector_checks': [], 'temporary_outputs': 5,
              'temporary_max_new_tokens': 32, 'temporary_in_formal_budget': False}
    for vocabulary, states in [(257, 4096), (32000, 128)]:
        probabilities = torch.softmax(torch.randn(states, vocabulary, generator=generator), -1)
        uniforms = torch.rand(states, vocabulary, generator=generator)
        for design in ('old', 'new'):
            function = fixed_topk_exponential if design == 'old' else adaptive_mass_exponential
            parameter = 12 if design == 'old' else 0.90
            selected_w, audit_w = function(probabilities, uniforms, parameter)
            selected_m, audit_m = function(probabilities.clone(), uniforms.clone(), parameter)
            assert torch.equal(selected_w, selected_m)
            assert all(torch.equal(audit_w[field], audit_m[field]) for field in audit_w)
            ranked, indices = torch.sort(probabilities, descending=True)
            if design == 'old':
                support = torch.arange(vocabulary)[None, :] < min(12, vocabulary)
                assert torch.all(audit_w['support_size'] == min(12, vocabulary))
            else:
                support = ranked.cumsum(-1) - ranked < 0.90
                assert torch.equal(support.sum(-1), audit_w['support_size'])
                widths = support.sum(-1)
                cumulative = ranked.cumsum(-1)
                at_boundary = cumulative.gather(1, (widths - 1)[:, None]).squeeze(1)
                before_boundary = at_boundary - ranked.gather(1, (widths - 1)[:, None]).squeeze(1)
                assert torch.all(at_boundary >= 0.90 - 2e-6)
                assert torch.all(before_boundary < 0.90 + 2e-6)
            chosen_rank = (indices == selected_w).nonzero()[:, 1]
            assert torch.all(chosen_rank < audit_w['support_size'])
            result['selector_checks'].append({'design': design, 'vocabulary': vocabulary,
                'states': states, 'token_mismatches': 0, 'support_mismatches': 0,
                'outside_support': 0, 'implementation': function.__name__})
    probability = torch.tensor([[0.1, 0.2, 0.7]])
    assert categorical_from_uniform(probability, torch.tensor([[0.05]])).item() == 0
    assert categorical_from_uniform(probability, torch.tensor([[0.2]])).item() == 1
    assert categorical_from_uniform(probability, torch.tensor([[0.95]])).item() == 2
    matched_rng = torch.Generator().manual_seed(20365838)
    draws = torch.rand(64, 32000, generator=matched_rng).numpy()
    assert len(set(hashlib.sha256(row.tobytes()).hexdigest() for row in draws)) == 64
    flat = draws.reshape(-1)
    result['matched_random_diagnostic'] = {'count': len(flat), 'mean': float(flat.mean()),
        'variance': float(flat.var()), 'expected_mean': 0.5, 'expected_variance': 1 / 12,
        'ks_uniform_statistic': float(stats.kstest(flat, 'uniform').statistic),
        'unique_vectors_of_64_calls': 64,
        'lag_one_correlation': float(np.corrcoef(flat[:-1], flat[1:])[0, 1]),
        'interpretation': 'Diagnostic, not proof of independence; fresh non-key generator call per step, explicit stream consumption in generate.py; old/new M share only the current vector.'}
    assert abs(float(flat.mean()) - 0.5) < 0.002
    assert abs(float(flat.var()) - 1 / 12) < 0.002
    matrix = key_matrix()
    detector = Detector(matrix)
    import pyximport
    pyximport.install(setup_args={'include_dirs': np.get_include()},
                      build_dir=str(ROOT / 'audits/cython_build'), language_level=3)
    native = importlib.import_module('levenshtein')
    comparisons = []
    numpy_rng = np.random.default_rng(20261109)
    for length in [1, 2, 7, 16, 32, 64, 128, 256]:
        tokens = numpy_rng.integers(0, 32000, length, dtype=np.int64)
        positions = np.arange(length)
        reference = np.asarray([native.levenshtein(tokens, matrix[(shift + positions) % 256], 0.0)
                                for shift in range(256)], dtype=np.float32)
        accelerated = detector.distances(tokens)
        assert np.array_equal(reference, accelerated), (length, float(np.max(np.abs(reference-accelerated))))
        comparisons.append({'length': length, 'all_shifts': 256, 'bitwise_equal_float32': True})
    from transformers import AutoTokenizer
    from common import MODEL
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, use_fast=False)
    temporary = sorted((ROOT / 'generation/preflight').glob('p*.json'))
    assert len(temporary) == 5
    elapsed = load(ROOT / 'generation/preflight/worker_0.done.json')['elapsed_seconds']
    for path in temporary:
        row = load(path)
        tokens = np.asarray(tokenizer.encode(row['text'], add_special_tokens=False), dtype=np.int64)
        if not len(tokens):
            continue
        positions = np.arange(len(tokens))
        reference = np.asarray([native.levenshtein(tokens, matrix[(shift+positions) % 256], 0.0)
                                for shift in range(256)], dtype=np.float32)
        assert np.array_equal(reference, detector.distances(tokens))
        comparisons.append({'condition': row['condition'], 'length': len(tokens),
                            'all_shifts': 256, 'bitwise_equal_float32': True})
    result['native_detector_equivalence'] = comparisons
    result['key_matrix_sha256'] = hashlib.sha256(matrix.tobytes()).hexdigest()
    result['native_definition'] = 'Mersenne key 42, period 256, float32 matrix; gamma=0 native min edit distance over all cyclic shifts; decode then retokenize without specials; evidence=-minimum; evidence>=threshold.'
    result['estimated_runtime'] = {'preflight_group_5_outputs_32_tokens_seconds': elapsed,
        '600_groups_256_tokens_projected_single_gpu_seconds_excluding_load_scoring': elapsed * 8 * 600,
        'note': 'Rough token-linear projection only; actual EOS, batch attention and GPU availability differ. GPU availability is rechecked before formal workers.'}
    result['resource_note'] = 'GPU availability changed after initial empty check. Preflight executed while other tasks were present; discovered immediately afterward, no formal run started. All formal stages wait for idle GPU; other processes never terminated.'
    result['passed'] = True
    result['elapsed_seconds'] = time.monotonic() - started
    save(ROOT / 'audits/implementation.json', result)
    print({'passed': True, 'native_exact_comparisons': len(comparisons), 'elapsed_seconds': result['elapsed_seconds']}, flush=True)


if __name__ == '__main__':
    main()

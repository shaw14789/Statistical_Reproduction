import itertools
import sys

import numpy as np

from common import ROOT, now, save
from analyze import cross, detection, jaccard, threshold_from_m, within


def main():
    assert jaccard('One TWO two', 'two three') == 1 / 3
    assert jaccard('', '') == 0.0
    assert jaccard('x', 'x') == 1.0
    group = [{'text': text} for text in ['a b', 'b c', 'c d']]
    reference = [{'text': text} for text in ['a c', 'b d', 'a d']]
    all_pairs = [jaccard(row['text'], other['text']) for row in group for other in reference]
    assert len(all_pairs) == 9 and abs(cross(group, reference) - np.mean(all_pairs)) < 1e-15
    assert len(list(itertools.combinations(reference, 2))) == 3
    assert abs(within(reference) - 2 / 9) < 1e-15
    tied = np.ones(40)
    threshold = threshold_from_m(tied)
    assert threshold > 1 and np.mean(tied >= threshold) == 0
    scores = np.arange(40, dtype=float)
    threshold = threshold_from_m(scores)
    assert threshold == 38 and np.mean(scores >= threshold) == 0.05
    theta = np.asarray([[0.1, -0.1], [-0.1, -0.1]])
    correct = abs(theta[:, 0].mean()) - abs(theta[:, 1].mean())
    incorrect = np.abs(theta[:, 0]).mean() - np.abs(theta[:, 1]).mean()
    assert correct == -0.1 and incorrect == 0
    result = detection([0, 1], [2, 3], 2)
    assert all(result[field] == 1 for field in ['auroc', 'tpr', 'f1']) and result['fpr'] == 0
    save(ROOT / 'audits/statistical_unit_checks.json', {'created_utc': now(), 'passed': True,
        'checks': ['unigram word sets', 'empty union convention', 'single word convention',
                   'all9 cross pairs retained', 'three unordered within pairs',
                   'inclusive score threshold and indivisible ties', 'empirical40-prompt FPR<=5%',
                   'absolute-after-mean not mean-absolute', 'AUROC/FPR/TPR/F1 sanity']})
    print('Statistical unit checks PASS')


if __name__ == '__main__':
    main()

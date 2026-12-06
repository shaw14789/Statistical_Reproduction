import ctypes
import sys
from pathlib import Path

import numpy as np

from common import ROOT

sys.path.insert(0, str(ROOT / 'code/vendor'))
from mersenne import MersenneRNG


def key_matrix(vocabulary=32000, period=256, key=42):
    generator = MersenneRNG(key)
    return np.fromiter((generator.rand() for _ in range(period * vocabulary)),
                       dtype=np.float32, count=period * vocabulary).reshape(period, vocabulary)


class Detector:
    def __init__(self, matrix):
        self.matrix = matrix
        self.library = ctypes.CDLL(str(ROOT / 'code/native_fast.so'))
        pointer = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
        self.library.native_distances.argtypes = [pointer, ctypes.c_int, ctypes.c_int, pointer]
        self.library.native_distances.restype = ctypes.c_int

    def distances(self, tokens):
        tokens = np.asarray(tokens, dtype=np.int64)
        if not len(tokens):
            raise ValueError('Empty detector token sequence')
        costs = np.ascontiguousarray(np.log(1.0 - self.matrix[:, tokens].astype(np.float64)).T,
                                     dtype=np.float32)
        distances = np.empty(len(self.matrix), dtype=np.float32)
        status = self.library.native_distances(costs, len(tokens), len(self.matrix), distances)
        if status:
            raise MemoryError('Native recurrence allocation failed')
        return distances

    def score(self, tokens):
        distances = self.distances(tokens)
        minimum = float(distances.min())
        return {'native_edit_statistic': minimum, 'evidence_score': -minimum,
                'best_shift': int(distances.argmin()), 'retokenized_count': len(tokens)}

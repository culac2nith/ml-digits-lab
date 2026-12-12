"""Run with python -m unittest -v. No network or private data required."""
import csv
import unittest
from collections import Counter

import numpy as np
from sklearn.datasets import load_digits
from threadpoolctl import threadpool_limits

from digits import ROOT, audit, classify
from sensitivity import compare


def read(name):
    with (ROOT / 'results' / name).open(encoding='utf8') as file:
        return list(csv.DictReader(file))


class TestDigits(unittest.TestCase):
    def test_false_eights_exclude_correct_eights(self):
        result = audit(np.array([7, 3, 8, 8]), np.array([8, 8, 8, 5]))
        self.assertEqual(result['errors'], 3)
        self.assertEqual(result['false_eights'], 2)
        self.assertEqual(result['seven_as_eight'], 1)

    def test_reproduce_fixed_split(self):
        with threadpool_limits(limits=1):
            scores, matrices = classify(*load_digits(return_X_y=True))
        self.assertEqual(len(scores), 6)
        self.assertEqual(len(matrices), 60)
        test = [r for r in scores if r['split'] == 'test']
        self.assertEqual([r['correct'] for r in test], [871, 828, 627])
        self.assertEqual(test[-1]['false_eights'], 265)
        for r in scores:
            self.assertEqual(r['n'], 898 if r['split'] == 'train_oof' else 899)
            self.assertEqual(r['correct'] + r['errors'], r['n'])

    def test_reproduce_seed_zero(self):
        with threadpool_limits(limits=1):
            a, b = compare(*load_digits(return_X_y=True), splits=1)
        self.assertEqual(a['seed'], b['seed'])
        self.assertEqual((a['correct'], b['correct']), (888, 696))

    def test_published_pairs(self):
        rows = read('sensitivity.csv')
        self.assertEqual(len(rows), 40)
        counts = Counter()
        for seed in range(20):
            pair = {r['gamma']: r for r in rows if int(r['seed']) == seed}
            self.assertEqual(set(pair), {'0.001', '0.01'})
            self.assertGreater(int(pair['0.001']['correct']), int(pair['0.01']['correct']))
            counts[pair['0.01']['most_frequent_wrong_prediction']] += 1
        self.assertEqual(counts, {'5': 12, '8': 7, '3': 1})

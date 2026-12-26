import unittest
from itertools import permutations

import numpy as np
import pandas as pd

from audit import ROOT, evaluate, features, normalize, null_band


class AuditTest(unittest.TestCase):
    def test_ties(self):
        credits, ties = evaluate(np.array([4,4,1,2,1,1,1]),np.array([3,2,2]),np.array([0,0,1]))
        np.testing.assert_allclose(credits,[.5,1,.5])
        np.testing.assert_equal(ties,[2,1,2])
        np.testing.assert_allclose(null_band(np.array([3]),np.array([3]),9),[1/3,1/3])

    def test_order(self):
        opts = ['A.', 'two', 'why?', 'four']
        for order in permutations(range(4)):
            x = features([[opts[i] for i in order]])['joint']
            np.testing.assert_allclose(x, features([opts])['joint'][list(order)],atol=1e-12)
            s,_ = evaluate(x[:,0],np.array([4]),np.array([order.index(2)]))
            self.assertEqual(s[0],.5)

    def test_normalization(self):
        self.assertEqual(normalize('  a\u0301\t   b  '),'á b')

    def test_totals(self):
        s = pd.read_csv(ROOT/'scores.csv').set_index('dataset')
        c = pd.read_csv(ROOT/'counts.csv').set_index('dataset')
        self.assertEqual(s.n.sum(),65463)
        self.assertEqual(len(s),32)
        self.assertTrue((s.n==c.loc[s.index,'retained']).all())
        self.assertTrue((c.raw==c.drop(columns='raw').sum(axis=1)).all())
        self.assertTrue(s.drop(columns='n').apply(lambda v:v.between(0,1)).all().all())
        bands = pd.read_csv(ROOT/'controls.csv')
        self.assertEqual(len(bands),5*len(s))
        for row in bands.itertuples():
            self.assertAlmostEqual(s.loc[row.dataset,row.method],row.observed)
            self.assertLessEqual(row.null_lo,s.loc[row.dataset,'chance']+1e-8)
            self.assertGreaterEqual(row.null_hi,s.loc[row.dataset,'chance']-1e-8)

    def test_median(self):
        f = pd.read_csv(ROOT/'qasc.csv').set_index('split')
        self.assertAlmostEqual(f.loc['QASC','longest'],pd.read_csv(ROOT/'scores.csv').set_index('dataset').loc['QASC','longest'])
        self.assertEqual(f.loc['QASCtrain','n'],7175)
        self.assertEqual(f.loc['QASC','n'],865)
        self.assertTrue((f.lo > f.chance).all())


if __name__ == '__main__':
    unittest.main()

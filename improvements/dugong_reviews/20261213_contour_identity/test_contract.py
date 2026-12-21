"""Fast regression and leakage tests. Run with python -B -m unittest test_contract."""
import unittest
import numpy as np

from common import INV, ROLES, SPEC
from features import context
from fit import accept, either, fold, order, threshold, transfer, types
from metrics import solve, traversal
import table


class Ranking(unittest.TestCase):
    def test_union_and_ties(self):
        rng = np.random.default_rng(1234)
        for n in (1, 4, 47):
            a = rng.integers(0, 9, size=n)
            for b in (a, -a, rng.integers(0, 9, size=n)):
                for k in range(n+2):
                    m,x,y = either(a,b,k)
                    self.assertLessEqual(int((accept(a,x) | accept(b,y)).sum()), k)
                    if m < n:
                        q = (a>=np.sort(a)[-m-1]) | (b>=np.sort(b)[-m-1])
                        self.assertGreater(int(q.sum()), k)
                    if np.array_equal(a,b):
                        np.testing.assert_array_equal(accept(a,x), accept(a,threshold(a,k)))

    def test_invariant_unseen_labels(self):
        # End-to-end fold (including both PU passes and the actual classifiers).
        rng = np.random.default_rng(713)
        group = np.repeat(list("ABCD"), 180)
        rec = np.array([next(k for k in INV if INV[k]["group"]==h) for h in group])
        x = rng.normal(size=(len(group), 42)).astype(np.float32)
        w = np.where(x[:,0]+x[:,1]>.9, np.where(x[:,2]>0,"chirp","trill"),"")
        poison = w.copy()
        flip = np.isin(group,["A","B"])
        # Reverse every mark while retaining both subtypes for *other* rotations
        # in which A+B form the training set.
        poison[flip] = np.where(w[flip]=="", np.where(x[flip,3]>0, "trill", "chirp"), "")
        def fit(word):
            cal, test = {}, {}
            for arm, z in (("S",x[:,:32]), ("C",x)):
                _, info, result = fold(z,word,rec,group,"A",True)
                assert set(group[result["train"]]) == {"C","D"}
                ix = result["test"]
                cal[arm] = result["score"][group[ix]=="B"]
                test[arm] = result["score"][group[ix]=="A"]
            rank, use, cuts = transfer(cal, test, 4.)
            names = types(x[:,:32],word,group)[group=="A"]
            ranks = {k:order(k,test,rank,np.arange(len(names))) for k in rank}
            return cuts, dict(**ranks, **use, names=names, S_value=test["S"], C_value=test["C"])
        c0,v0 = fit(w)
        c1,v1 = fit(poison)
        self.assertEqual(c0,c1)
        for key in v0:
            np.testing.assert_array_equal(v0[key],v1[key])

    def test_sibling_and_displaced_self_exclusion(self):
        x = np.random.default_rng(704).normal(size=(4,32)).astype(np.float32)
        t = np.array([20.,21.,30.,34.])
        boxes = np.c_[t,t+.3]
        legacy = table.setting([dict(start=a,end=b) for a,b in boxes], x)
        np.testing.assert_array_equal(legacy, context(boxes,x,np.arange(4),100.))
        ids = np.array([0,0,1,2])
        for shift in (0.,.37):
            actual = context(boxes,x,ids,100.,shift)
            self.assertEqual(actual[0,0], 0.)
            self.assertAlmostEqual(actual[0,3], np.log(3), places=5)
            self.assertAlmostEqual(actual[2,3], np.log(4), places=5)
            self.assertEqual(context(boxes[:1],x[:1],ids[:1],100.,shift)[0,3],0.)

    def test_cardinality_and_no_fake_support(self):
        i,j = solve([0,0,1], [0,1,0], np.array([.99,.3,.3]))
        self.assertEqual(set(zip(i,j)), {(0,1),(1,0)})
        e = {"frame":np.arange(10,15), "freq":np.full(5,3000.)}
        self.assertEqual(traversal(e,[0.,.05,2000.,4000.]),(0,0))
        self.assertEqual(traversal(None,[.056,.074,2000.,4000.]),(0,0))

    def test_mask_and_empty_recording(self):
        from detect import masked
        # Exclude a partial parent at each edge. Recalculate context on the one
        # surviving row so neither the removed neighbors nor their density leaks.
        t = dict(ev=[dict(start=a,end=a+.5) for a in (0.,1.,2.)],
                 x=np.ones((3,32),np.float32),near=np.ones((3,10),np.float32))
        kept = masked(t, [[.25,2.25]], 3.)
        self.assertEqual(len(kept["ev"]),1)
        self.assertEqual(kept["near"][0,3],0.)
        self.assertEqual(len(masked(t, [],3.)["ev"]),0)
        with self.assertRaises(ValueError):
            masked(t,[[0,2],[1,3]],3.)

    def test_sampling_redistribution(self):
        from sampling import allocate,quota
        q = quota(dict(new=range(48),lost=range(48),shared=range(1185)))
        self.assertEqual(q,{"new":48,"lost":48,"shared":104})
        for n in range(4,103):
            a=allocate([1,2,9,90],n)
            self.assertEqual(a.sum(),n)
            self.assertTrue((a>0).all() and (a<=[1,2,9,90]).all())


if __name__ == "__main__":
    unittest.main()

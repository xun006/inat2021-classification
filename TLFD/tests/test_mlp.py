"""Optional torch-only MLP checks (does not require sklearn/timm)."""
import importlib.util
import unittest
import numpy as np
from TLFD.detectors import fit_detector,predict_detector


@unittest.skipUnless(importlib.util.find_spec('torch') is not None,'torch unavailable in this interpreter')
class MLPTest(unittest.TestCase):
    def test_weighted_training_and_numpy_inference(self):
        rng=np.random.default_rng(55)
        x=rng.normal(size=(64,9)).astype(np.float32);y=(x[:,0]+x[:,1]>0).astype(np.int64)
        vx=rng.normal(size=(32,9)).astype(np.float32);vy=(vx[:,0]+vx[:,1]>0).astype(np.int64)
        settings={'epochs':3,'patience':2,'batch_size':16,'lr':.01,'device':'cpu'}
        model=fit_detector('mlp',x,y,vx,vy,settings,0)
        score=predict_detector(model,vx)
        self.assertEqual(score.shape,(32,));self.assertTrue(np.isfinite(score).all())
        self.assertTrue(np.all((score>0)&(score<1)))
        self.assertEqual(model['trainable_parameters'],865)
        self.assertAlmostEqual(model['pos_weight'],float((len(y)-y.sum())/y.sum()))
        other=fit_detector('mlp',x,y,vx,vy,settings,0)
        np.testing.assert_array_equal(score,predict_detector(other,vx))


if __name__=='__main__':unittest.main()

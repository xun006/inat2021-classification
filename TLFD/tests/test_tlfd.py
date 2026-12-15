from __future__ import annotations
import csv
import itertools
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from TLFD.common import ROOT,output_path,read_json,write_json
from TLFD.taxonomy import Taxonomy
from TLFD.features import FeaturePipeline,VARIANTS,select_columns
from TLFD.metrics import failure_metrics,risk_coverage
from TLFD.detectors import fit_detector,predict_detector,Standardizer
from TLFD.synthetic import run_smoke,synthetic_cache
from TLFD.workflow import fit,evaluate,load_cache
from TLFD.data import audit


class FeaturesTest(unittest.TestCase):
    def setUp(self):
        self.tax=Taxonomy.from_mapping({
            '0_P_K_C_O_F_G_a':0,'1_P_K_C_O_F_G_b':1,'2_P_K_C_O_F_H_c':2})
        self.proto=np.array([[1.,0.],[0.,1.],[-1.,0.]])

    def test_exact_nine_features(self):
        z=np.log([[.6,.3,.1]])
        x=FeaturePipeline(self.tax,prototypes=self.proto).transform(z,[[1.,0.]])[0]
        centered=z-z.mean(axis=1,keepdims=True)
        expected=[np.log(2),-sum(v*np.log(v) for v in [.6,.3,.1]),.46,
                  centered.max()/np.linalg.norm(centered),1.,.3,.4,1.,1.]
        np.testing.assert_allclose(x,expected,rtol=1e-6,atol=1e-7)

    def test_uniform_logits_and_stable_ties(self):
        x=FeaturePipeline(self.tax,prototypes=self.proto).transform(np.zeros((1,3)),[[1.,0.]])[0]
        self.assertAlmostEqual(x[0],0);self.assertAlmostEqual(x[3],0)
        self.assertEqual(x[4],1) # first class and second class share genus
        self.assertTrue(np.isfinite(x).all())

    def test_singleton_genus_and_invalid_embedding(self):
        pipe=FeaturePipeline(self.tax,prototypes=self.proto)
        x=pipe.transform([[0.,1.,3.]],[[-1.,0.]])[0]
        self.assertEqual(x[8],0.);self.assertEqual(x[5],0.)
        with self.assertRaises(ValueError):pipe.transform([[0.,1.,3.]],[[0.,0.]])

    def test_group_switches(self):
        full=FeaturePipeline(self.tax,prototypes=self.proto)
        z=np.array([[4.,1.,2.],[1.,3.,2.]])
        h=np.array([[1.,.5],[.3,1.]])
        all_x=full.transform(z,h)
        for v,g in VARIANTS.items():
            cols,names=select_columns(full.names,v)
            pipe=FeaturePipeline(self.tax,g,self.proto)
            np.testing.assert_array_equal(all_x[:,cols],pipe.transform(z,h))
            self.assertEqual(names,pipe.names)

    def test_shift_invariance_and_extreme_logits(self):
        pipe=FeaturePipeline(self.tax,('global','taxonomy'))
        z=np.array([[1000.,0.,-1000.],[2.,1.,-1.]])
        np.testing.assert_allclose(pipe.transform(z),pipe.transform(z+10000),atol=1e-6)
        with self.assertRaises(ValueError):pipe.transform([[1.,float('nan'),0.]])
        with self.assertRaises(ValueError):pipe.transform([[1.,2.]])

    def test_lineage_and_invalid_map(self):
        tax=Taxonomy.from_mapping({'0_P_K_C_O_F_G_a':0,'1_P_K_C_O_X_G_b':1})
        self.assertNotEqual(tax.genus[0],tax.genus[1])
        with self.assertRaises(ValueError):Taxonomy.from_mapping({'bad':0,'worse':1})


class MetricsTest(unittest.TestCase):
    def test_perfect_reversed_and_x100(self):
        m=failure_metrics([0,0,1,1],[.1,.2,.8,.9])
        self.assertEqual(m['auroc'],1.);self.assertEqual(m['error_auprc'],1.)
        self.assertEqual(m['fpr_at_95_tpr'],0.)
        self.assertAlmostEqual(m['aurc'],(0+0+1/3+2/4)/4)
        rev=failure_metrics([0,0,1,1],[.9,.8,.2,.1])
        self.assertEqual(rev['auroc'],0.)

    def test_all_ties_and_permutation(self):
        e=np.array([0,1,0,1]);s=np.ones(4)
        m=failure_metrics(e,s)
        self.assertEqual(m['auroc'],.5);self.assertEqual(m['error_auprc'],.5)
        self.assertAlmostEqual(m['aurc'],.5);self.assertAlmostEqual(m['fpr_at_95_tpr'],.95)
        for p in itertools.permutations(range(4)):
            self.assertEqual(failure_metrics(e[list(p)],s)['aurc'],m['aurc'])

    def test_tie_aurc_matches_exhaustive_expected_risk(self):
        errors=np.array([0,1,0,1,1]);scores=np.array([0,1,1,1,2])
        exact=[]
        for perm in itertools.permutations([1,2,3]):
            order=[0,*perm,4];e=errors[order]
            exact.append(np.mean(np.cumsum(e)/np.arange(1,6)))
        self.assertAlmostEqual(failure_metrics(errors,scores)['aurc'],np.mean(exact))

    def test_reject_single_class(self):
        with self.assertRaises(ValueError):failure_metrics([0,0],[.2,.8])


class WorkflowTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT)
        self.root=Path(self.tmp.name)

    def tearDown(self):self.tmp.cleanup()

    def test_logistic_end_to_end_and_schema(self):
        run_smoke(self.root/'smoke')
        m=read_json(self.root/'smoke/fit/model.json')
        self.assertFalse(m['official_val_used']);self.assertEqual(m['trainable_parameters'],10)
        metrics=read_json(self.root/'smoke/evaluation/metrics.json')
        for raw,col in zip(['auroc','fpr_at_95_tpr','error_auprc','aurc'],metrics['table_x100']):
            self.assertAlmostEqual(metrics['raw_0_1'][raw]*100,metrics['table_x100'][col])
        with self.assertRaises(ValueError):evaluate(self.root/'smoke/test',self.root/'smoke/fit/model.json',self.root/'bad')

    def test_no_train_test_leak_and_tamper(self):
        train=synthetic_cache(self.root/'a','detector_train',80,3)
        val=synthetic_cache(self.root/'b','detector_calibration',60,4)
        model_dir=fit(train,val,self.root/'model',variant='global',settings={'c_grid':[1.]})
        m=read_json(model_dir/'model.json')
        x=np.load(train/'features.npy')[:,m['columns']]
        np.testing.assert_allclose(m['scaler']['mean'],x.mean(axis=0,dtype=np.float64))
        with self.assertRaises(ValueError):fit(val,train,self.root/'wrong')
        with (train/'samples.csv').open('a',encoding='utf-8') as f:f.write('tampered')
        with self.assertRaises(ValueError):load_cache(train)

    def test_all_ablation_widths(self):
        train=synthetic_cache(self.root/'a','detector_train',120,1)
        val=synthetic_cache(self.root/'b','detector_calibration',80,2)
        for name,width in [('global',4),('global_taxonomy',7),('global_prototype',6),('full',9)]:
            out=fit(train,val,self.root/name,name,settings={'c_grid':[1.]})
            self.assertEqual(len(read_json(out/'model.json')['feature_names']),width)

    def test_outside_write_block_and_existing_directory(self):
        with self.assertRaises(ValueError):output_path(ROOT.parent/'outside.json')
        from TLFD.common import new_directory
        with self.assertRaises(FileExistsError):new_directory(self.root)

    def test_mismatched_cache(self):
        train=synthetic_cache(self.root/'a','detector_train',80,3)
        val=synthetic_cache(self.root/'b','detector_calibration',60,4)
        path=val/'manifest.json';m=read_json(path);m['schema']['pnorm']=3;write_json(path,m)
        with self.assertRaises(ValueError):fit(train,val,self.root/'invalid')

    def test_data_audit_overlap(self):
        data=self.root/'data';mapping={'0_P_K_C_O_F_G_a':0,'1_P_K_C_O_F_G_b':1}
        classmap=self.root/'mapping.json';write_json(classmap,mapping)
        from TLFD.data import SPLITS
        for split in SPLITS:
            for name in mapping:
                folder=data/split/name;folder.mkdir(parents=True)
                (folder/(split+'.jpg')).write_bytes(b'synthetic metadata-only image')
        cfg={'class_map':str(classmap),'data_root':str(data)}
        audit(cfg,self.root/'audit')
        source=data/'classifier_train'/next(iter(mapping))/'classifier_train.jpg'
        (data/'official_val'/next(iter(mapping))/'classifier_train.jpg').write_bytes(source.read_bytes())
        with self.assertRaises(ValueError):audit(cfg,self.root/'bad_audit')


if __name__=='__main__':unittest.main()

"""Synthetic C/D integration tests. No plant images or saved detectors required."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from TLFD import q3_ablation, workflow
from TLFD.common import ROOT, config, read_json, sha256, write_json
from TLFD.teacher import load_spec, teacher_group


class GroupDTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = dict(group='D', classifier_seed=42, prototype_encoder='pretrained',
                        checkpoint=self.root/'best.pt', classifier_config=self.root/'config.json',
                        class_map=self.root/'map.json', pretrained=self.root/'mae.pth')
        self.spec = dict(model='vit_large_patch16', global_pool=True)
        self.run = dict(self.spec, group='D', seed=42, initialization='plantclef',
                        loss='l2', native_confidence='max_sigmoid', tuning_mode='lora_head',
                        num_classes=3, image_size=224, rank=8, alpha=16, lora_dropout=0.)
        self.mapping = {'0_P_K_C_O_F_G_a':0, '1_P_K_C_O_F_G_b':1, '2_P_K_C_O_F_H_c':2}
        self.cfg['checkpoint'].write_bytes(b'D adapter')
        self.cfg['pretrained'].write_bytes(b'original MAE')
        write_json(self.cfg['classifier_config'],self.run)
        write_json(self.cfg['class_map'],self.mapping)
        self.saved = dict(config=self.run.copy(),mapping=self.mapping,kind='best',
                          pretrained_sha256=sha256(self.cfg['pretrained']))
        self.audit = self.root/'audit.json'
        write_json(self.audit,{'dataset':'synthetic'})
        self.proto = self.root/'proto'
        self.proto.mkdir()
        np.savez(self.proto/'prototypes.npz',prototypes=np.eye(3),counts=np.ones(3,dtype=int))
        self.legacy = self.root/'c_run.json'
        write_json(self.legacy,dict(self.run,group='C',loss='ce',native_confidence='max_softmax'))
        self.source = self.load()
        c_source = dict(self.source, group='C',checkpoint_sha256='C',
                        classifier_config_sha256=sha256(self.legacy))
        for key in ('model','global_pool','loss','native_confidence','feature_probabilities'):
            del c_source[key]
        self.manifest = dict(kind='tlfd_prototypes',source_split='classifier_train',
                             provenance=c_source,encoder_spec=self.spec,classes=3,samples=3,
                             dimension=3,aggregation='normalize(mean(raw_embedding))',
                             audit_sha256=sha256(self.audit),
                             files={'prototypes.npz':sha256(self.proto/'prototypes.npz')})
        write_json(self.proto/'manifest.json',self.manifest)

    def load(self):
        fake = SimpleNamespace(load=lambda path:self.saved)
        with patch.dict(sys.modules,{'Classifier.checkpoint':fake}):
            return load_spec(self.cfg)[2]

    def test_d_identity(self):
        c,d = (config(ROOT/f'config_{g}.json') for g in 'cd')
        self.assertEqual((teacher_group(c),teacher_group(d)),('C','D'))
        self.assertNotEqual(c['output_root'],d['output_root'])
        for key in ('detectors','pnorm','expected_counts','pretrained','class_map','data_root'):
            self.assertEqual(c[key],d[key])
        self.assertEqual(self.source['feature_probabilities'],'softmax(logits)')
        for key,value in [('group','C'),('loss','ce'),('native_confidence','max_softmax'),
                          ('tuning_mode','head_only'),('seed',43)]:
            with self.subTest(key=key), patch.dict(self.saved['config'],{key:value}):
                with self.assertRaises(ValueError):
                    self.load()
        with self.assertRaises(ValueError):
            teacher_group(dict(d,prototype_encoder='classifier_c'))
        self.saved['config'].pop('group')
        with self.assertRaises(ValueError):
            self.load()
        self.saved['model_state'] = dict.fromkeys(
            ['head.weight','blocks.0.attn.qkv.a.weight','blocks.0.attn.qkv.b.weight'])
        self.assertIn('checkpoint.group',self.load()['metadata_backfilled'])

    def test_prototype_spaces_and_legacy_fingerprint(self):
        def load(source, spec, legacy=None):
            return workflow.load_prototypes(self.proto,source,self.audit,spec,legacy)[0]
        np.testing.assert_array_equal(load(self.source,self.spec),np.eye(3))
        for changes in [dict(pretrained_sha256='other'),dict(prototype_encoder='classifier_d'),
                        dict(preprocessing='other'),dict(mapping={}),dict(image_size=256)]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                load(dict(self.source,**changes),self.spec)
        with self.assertRaises(ValueError):
            load(self.source,dict(self.spec,global_pool=False))
        del self.manifest['encoder_spec']
        write_json(self.proto/'manifest.json',self.manifest)
        np.testing.assert_array_equal(load(self.source,self.spec,self.legacy),np.eye(3))
        for legacy in (None,self.cfg['classifier_config']):
            with self.assertRaises(ValueError):
                load(self.source,self.spec,legacy)
        write_json(self.audit,{'dataset':'changed'})
        with self.assertRaises(ValueError):
            load(self.source,self.spec,self.legacy)

    def export(self,split,lock=None):
        n=120
        rng=np.random.default_rng(len(split))
        z=rng.normal(size=(n,3))
        z[0]=np.log([.6,.3,.1])
        z[1]=[100.,101.,0.]  # sigmoid saturates, argmax(logits) still predicts 1
        pred=z.argmax(axis=1)
        truth=np.where(np.arange(n)%3==0,(pred+1)%3,pred)
        rows=[dict(target=int(y),sample_key=f'{split}/{i}') for i,y in enumerate(truth)]
        teacher=SimpleNamespace(provenance=self.source,size=224,encoder_spec=self.spec,
                                forward=lambda images:(z,np.eye(3)[truth]))
        batches=[(None,SimpleNamespace(numpy=lambda:np.arange(n)))]
        with patch('TLFD.teacher.Teacher',return_value=teacher), \
             patch('TLFD.data.checked_records',return_value=rows), \
             patch('TLFD.data.loader',return_value=batches):
            return workflow.export_features(self.cfg,split,self.audit,self.root/split,self.proto,
                                            model_path=lock,allow_official=lock is not None)

    def test_d_training_and_locked_suite(self):
        train=self.export('detector_train')
        cal=self.export('detector_calibration')
        meta,x,y,rows=workflow.load_cache(train)
        self.assertEqual(rows[1]['prediction'],1)
        self.assertEqual(y[0],1)
        np.testing.assert_allclose(x[0,[1,2,5,6]],[-sum(p*np.log(p) for p in (.6,.3,.1)),
                                                   .46,.3,.4],rtol=1e-6)
        self.assertEqual(meta['schema']['temperature'],1.)
        with self.assertRaises(ValueError):
            workflow.fit(train,cal,self.root/'wrong',cfg={'group':'C'})
        with self.assertRaises(ValueError):
            workflow.validate_source(dict(meta,provenance=dict(self.source,feature_probabilities='sigmoid')))
        with self.assertRaises(ValueError):
            workflow.validate_source(dict(meta,schema=dict(meta['schema'],temperature=2.)))
        with self.assertRaises(ValueError):
            self.export('official_val')
        fitted=workflow.fit(train,cal,self.root/'full',cfg=self.cfg)
        model=workflow.require_model(fitted/'model.json')
        self.assertEqual(model['group'],'D')
        self.assertEqual(model['pos_weight'],2.)
        np.testing.assert_allclose(model['scaler']['mean'],x.mean(axis=0,dtype=float))
        write_json(self.root/'wrong.json',dict(model,group='C'))
        with self.assertRaises(ValueError):
            workflow.require_model(self.root/'wrong.json')
        c_identity=dict(model['cache_identity'],provenance=self.manifest['provenance'])
        write_json(self.root/'c.json',dict(model,group='C',cache_identity=c_identity))
        with self.assertRaisesRegex(ValueError,'identity differs'):
            self.export('official_val',self.root/'c.json')
        pairs=self.root/'pairs.csv'
        pairs.write_text('class_a_index,class_b_index\n0,1\n',encoding='utf-8')
        suite=self.root/'suite'
        cfg_file=self.root/'config_d.json'
        write_json(cfg_file,dict({k:str(v) if isinstance(v,Path) else v for k,v in self.cfg.items()},
                                 data_root='data',output_root='outputs'))
        q3_ablation.fit(SimpleNamespace(train=train,cal=cal,out=suite,seed=42,
                                        budget=.1,confidence=None,pairs=pairs,config=cfg_file))
        lock=suite/'model.json'
        official=self.export('official_val',lock)
        with self.assertRaises(ValueError):
            workflow.evaluate(official,fitted/'model.json',self.root/'wrong_lock',True)
        q3_ablation.test(SimpleNamespace(official=official,model=lock,out=self.root/'final'))
        with (self.root/'final/metrics_x100.csv').open(encoding='utf-8-sig') as f:
            table=list(csv.reader(f))[1:]
        self.assertEqual([r[1] for r in table],list(q3_ablation.VARIANTS))
        with (self.root/'final/summary.csv').open(encoding='utf-8-sig') as f:
            for row,scaled in zip(csv.DictReader(f),table):
                self.assertIn('high_same_genus_recall',row)
                self.assertEqual(row['group'],'D')
                self.assertAlmostEqual(float(row['auroc'])*100,float(scaled[2]))
                self.assertAlmostEqual(float(row['error_rate']),1/3)

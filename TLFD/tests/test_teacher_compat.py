"""Legacy metadata tests require neither torch nor real model weights."""
import copy
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from TLFD.common import ROOT, sha256, write_json
from TLFD.teacher import Teacher, verified_configs, load_spec, verify_best_selection


class LegacyConfigTest(unittest.TestCase):
    digest = 'a' * 64

    def checkpoint(self):
        return {'config': {'group': 'C'}, 'pretrained_sha256': self.digest}

    def test_both_missing_and_inputs_unchanged(self):
        saved, run = self.checkpoint(), {'group': 'C'}
        before = copy.deepcopy(saved)
        sc, normalized, changes = verified_configs(saved, run, self.digest)
        self.assertEqual(sc['initialization'], 'plantclef')
        self.assertEqual(normalized['initialization'], 'plantclef')
        self.assertEqual(changes, ['checkpoint.initialization', 'run_config.initialization'])
        self.assertEqual(saved, before)
        self.assertNotIn('initialization', run)

    def test_only_checkpoint_missing(self):
        _, _, changes = verified_configs(self.checkpoint(), {'initialization': 'plantclef'}, self.digest)
        self.assertEqual(changes, ['checkpoint.initialization'])

    def test_modern_config_unchanged(self):
        saved = self.checkpoint()
        saved['config']['initialization'] = 'plantclef'
        saved['initialization_id'] = 'plantclef_sha256:' + self.digest
        _, _, changes = verified_configs(saved, {'initialization': 'plantclef'}, self.digest)
        self.assertEqual(changes, [])

    def test_initialization_id_without_legacy_hash(self):
        saved = {'config': {}, 'initialization_id': 'plantclef_sha256:' + self.digest}
        self.assertEqual(verified_configs(saved, {}, self.digest)[0]['initialization'], 'plantclef')

    def test_missing_or_wrong_hash_is_rejected(self):
        for saved in ({'config': {}}, self.checkpoint(),
                      {'config': {}, 'initialization_id': 'plantclef_sha256:unknown'}):
            with self.subTest(saved=saved), self.assertRaises(ValueError):
                verified_configs(saved, {}, 'b' * 64)

    def test_explicit_conflicts_are_not_overwritten(self):
        for value in ('imagenet', 'random', None):
            saved = self.checkpoint()
            saved['config']['initialization'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                verified_configs(saved, {}, self.digest)
            with self.assertRaises(ValueError):
                verified_configs(self.checkpoint(), {'initialization': value}, self.digest)

    def test_conflicting_hash_records_and_nonplantclef_identity_rejected(self):
        for value in ('plantclef_sha256:'+'b'*64, 'imagenet_sha256:'+self.digest):
            saved = self.checkpoint()
            saved['initialization_id'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                verified_configs(saved, {}, self.digest)

    def test_load_spec_keeps_group_checks_and_source_files(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            folder = Path(folder)
            checkpoint, backbone = folder/'best.pt', folder/'backbone.pth'
            checkpoint.write_bytes(b'mocked checkpoint')
            backbone.write_bytes(b'mocked original MAE')
            run = {'group': 'C', 'loss': 'ce', 'tuning_mode': 'lora_head',
                   'native_confidence': 'max_softmax', 'model': 'vit_large_patch16',
                   'global_pool': True, 'image_size': 224, 'num_classes': 2,
                   'rank': 8, 'alpha': 16, 'lora_dropout': 0., 'seed': 42}
            mapping = {'a': 0, 'b': 1}
            write_json(folder/'config.json', run)
            write_json(folder/'mapping.json', mapping)
            saved = {'kind': 'best', 'config': copy.deepcopy(run), 'mapping': mapping,
                     'pretrained_sha256': sha256(backbone)}
            fake = types.ModuleType('Classifier.checkpoint')
            fake.load = lambda path: saved
            cfg = {'checkpoint': str(checkpoint), 'pretrained': str(backbone),
                   'classifier_config': str(folder/'config.json'),
                   'class_map': str(folder/'mapping.json')}
            hashes = {p: sha256(p) for p in folder.iterdir()}
            with patch.dict(sys.modules, {'Classifier.checkpoint': fake}):
                sc, _, provenance = load_spec(cfg)
                self.assertEqual(sc['initialization'], 'plantclef')
                self.assertEqual(len(provenance['metadata_backfilled']), 2)
                saved['config']['group'] = 'D'
                with self.assertRaisesRegex(ValueError, 'group=C'):
                    load_spec(cfg)
            self.assertNotIn('initialization', saved['config'])
            self.assertEqual(hashes, {p: sha256(p) for p in folder.iterdir()})


class SelectionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(tmp.cleanup)
        self.ckpt = Path(tmp.name)/'best.pt'
        self.history = self.ckpt.with_name('history.jsonl')
        self.legacy = dict(format_version=1, kind='last', optimizer={}, adapter={},
                           epoch=1, best=.9)

    def test_only_legacy_optimizer_can_use_history(self):
        with self.assertRaisesRegex(ValueError,'history.jsonl'):
            verify_best_selection(self.ckpt,self.legacy)
        self.history.write_text('{"epoch":0,"val":{"top1":0.8}}\n'
                                '{"epoch":1,"val":{"top1":0.9}}\n'
                                '{"epoch":2,"val":{"top1":0.9}}\n',encoding='utf-8')
        self.assertTrue(verify_best_selection(self.ckpt,self.legacy))
        self.assertEqual(self.legacy['kind'],'last')
        for changes in (dict(format_version=2),dict(kind=None),dict(epoch=2),
                        dict(epoch=0),dict(best=.8),dict(best=float('nan'))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                verify_best_selection(self.ckpt,dict(self.legacy,**changes))
        for key in ('optimizer','adapter'):
            with self.assertRaises(ValueError):
                verify_best_selection(self.ckpt,{k:v for k,v in self.legacy.items() if k!=key})

    def test_invalid_history_cannot_authorize_legacy_checkpoint(self):
        row = '{"epoch":1,"val":{"top1":0.9}}\n'
        for text in ('', 'not json', '{}', row+row, row.replace('0.9','NaN')):
            self.history.write_text(text,encoding='utf-8')
            with self.subTest(text=text), self.assertRaisesRegex(ValueError,'history.jsonl'):
                verify_best_selection(self.ckpt,self.legacy)


@unittest.skipUnless(importlib.util.find_spec('torch'), 'torch unavailable in this interpreter')
class FrozenTeacherTest(unittest.TestCase):
    def test_d_checkpoint_and_embedding_space(self):
        import torch
        from Classifier.checkpoint import save

        class Tiny(torch.nn.Module):
            def __init__(self, tuned):
                super().__init__()
                self.adapter = torch.nn.Parameter(torch.eye(2), requires_grad=tuned)
                self.head = torch.nn.Linear(2,2,bias=False)

            def forward_features(self,x):
                return x @ self.adapter

            def forward_head(self,h,pre_logits):
                return h if pre_logits else self.head(h)

        def build(cfg):
            return Tiny(cfg['tuning_mode']=='lora_head'), {}

        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            root=Path(tmp)
            cfg=dict(group='D',checkpoint=root/'best.pt',classifier_config=root/'config.json',
                     pretrained=root/'original.pth',class_map=root/'mapping.json')
            run=dict(group='D',initialization='plantclef',loss='l2',tuning_mode='lora_head',
                     native_confidence='max_sigmoid',model='tiny',global_pool=True,image_size=224,
                     num_classes=2,rank=8,alpha=16,lora_dropout=0.,seed=42)
            mapping={'a':0,'b':1}
            write_json(cfg['classifier_config'],run)
            write_json(cfg['class_map'],mapping)
            cfg['pretrained'].write_bytes(b'tiny base encoder')
            model=Tiny(True)
            with torch.no_grad():
                model.adapter.mul_(2)
                model.head.weight.copy_(torch.tensor([[0.,1.],[1.,0.]]))
            save(cfg['checkpoint'],'best',model,run,1,.8,mapping,{},
                 'plantclef_sha256:'+sha256(cfg['pretrained']))
            with patch.dict(sys.modules,{'Classifier.model':types.SimpleNamespace(build_model=build)}):
                for mode, expected in [('pretrained',[[1.,2.]]),('classifier_d',[[2.,4.]])]:
                    teacher=Teacher(dict(cfg,prototype_encoder=mode),device='cpu')
                    for module in (teacher.model,teacher.encoder):
                        self.assertFalse(module.training)
                        self.assertFalse(any(p.requires_grad for p in module.parameters()))
                    z,h=teacher.forward(torch.tensor([[1.,2.]]))
                    self.assertEqual(z.tolist(),[[4.,2.]])
                    self.assertEqual(h.tolist(),expected)

            # Reproduce the original D writer and use the real repository loader.
            from Classifier.checkpoint import trainable_state
            legacy = {k:v for k,v in run.items() if k not in
                      ('group','tuning_mode','native_confidence','initialization')}
            write_json(cfg['classifier_config'],legacy)
            adapter = trainable_state(model)
            adapter.update({'blocks.0.attn.qkv.a.weight':torch.eye(2),
                            'blocks.0.attn.qkv.b.weight':torch.eye(2)})
            torch.save(dict(config=legacy,adapter=adapter,optimizer={},epoch=1,best=.8,
                            mapping=mapping,pretrained_sha256=sha256(cfg['pretrained'])),
                       cfg['checkpoint'])
            (root/'history.jsonl').write_text('{"epoch":0,"val":{"top1":0.7}}\n'
                                             '{"epoch":1,"val":{"top1":0.8}}\n',encoding='utf-8')
            before = sha256(cfg['checkpoint'])
            sc,saved,provenance = load_spec(cfg)
            self.assertEqual((sc['group'],saved['format_version'],saved['kind']),('D',1,'last'))
            self.assertTrue(provenance['classifier_val_selection_verified'])
            self.assertEqual(sha256(cfg['checkpoint']),before)


if __name__ == '__main__':
    unittest.main()

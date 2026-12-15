"""Legacy metadata tests require neither torch nor real model weights."""
import copy
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from TLFD.common import ROOT, sha256, write_json
from TLFD.teacher import verified_configs, load_spec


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
            saved = {'config': copy.deepcopy(run), 'mapping': mapping,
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


if __name__ == '__main__':
    unittest.main()

"""Registered-model lookup (explicit / workflow YAML / <root>/registered_<arm>) and stale models."""
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from analysis.models import registry
from analysis.models.registry import FoldModels, resolve_model
from analysis.features.hww import FEATURES

WORKFLOW = 'hww_legacy_slim_ab'
OLD_A = (Path(__file__).resolve().parents[1] /
         'analysis/data/models/bhive_prod_20261112_sol/A/registered_20261113/meta.yaml')
CLASSES = ['hplusc', 'higgsbkg', 'tt', 'st', 'diboson', 'vjets']


class Lookup(unittest.TestCase):
    def test_campaign_root_wins_over_yaml_and_never_falls_back(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            (t / 'registered_A').mkdir()
            (t / 'registered_A' / 'meta.yaml').write_text('x: 1\n')
            yaml_model = t / 'yaml_model.yaml'
            block = {'models': {'B': {'path': str(yaml_model), 'stale': 'old'}}}
            with patch.object(registry, '_raw_inference_block', return_value=block):
                # A: not in the YAML -> the registered_A of the output root
                self.assertEqual(resolve_model(WORKFLOW, 'A', root=t), ((t / 'registered_A' / 'meta.yaml').resolve(), None))
                # A new campaign cannot silently score with the stale YAML model.
                with self.assertRaisesRegex(ValueError, 'register.sh'):
                    resolve_model(WORKFLOW, 'B', root=t)
                self.assertEqual(resolve_model(WORKFLOW, 'B'), (yaml_model.resolve(), 'old'))
                (t / 'registered_B').mkdir()
                fresh = t / 'registered_B' / 'meta.yaml'
                fresh.write_text('fresh: true\n')
                self.assertEqual(resolve_model(WORKFLOW, 'B', root=t), (fresh.resolve(), None))
                yaml_model.write_text('old: true\n')
                fresh.unlink(); fresh.symlink_to(yaml_model)
                with self.assertRaisesRegex(ValueError, 'stale model'):
                    resolve_model(WORKFLOW, 'B', root=t)
                # explicit manifest wins, and keeps the stale flag of the same file in the YAML
                self.assertEqual(resolve_model(WORKFLOW, 'A', manifest=str(yaml_model), root=t), (yaml_model.resolve(), 'old'))
                other = t / 'other.yaml'
                self.assertEqual(resolve_model(WORKFLOW, 'B', manifest=str(other)), (other.resolve(), None))
            with patch.object(registry, '_raw_inference_block', return_value={}):
                with self.assertRaisesRegex(ValueError, 'register.sh'):
                    resolve_model(WORKFLOW, 'B', root=t / 'new_campaign')

    def test_workflow_yaml_marks_the_old_models_stale(self):
        for arm in 'AB':
            path, stale = resolve_model(WORKFLOW, arm)
            self.assertTrue(path.name == 'meta.yaml' and 'bhive_prod_20261112_sol' in str(path))
            self.assertIn('retrain', stale)


@unittest.skipUnless(OLD_A.is_file(), 'old registered model not readable here')
class StaleModel(unittest.TestCase):
    def test_old_model_refused_unless_stale_and_scores_by_heldout_fold(self):
        with self.assertRaises(ValueError):
            FoldModels(OLD_A, 'current-features-hash', 'current-selection-hash', CLASSES, 5, year='2022postEE', slim_arm='A')
        m = FoldModels(OLD_A, 'current-features-hash', 'current-selection-hash', CLASSES, 5,
                       year='2022postEE', slim_arm='A', stale='trained on the old selection')
        self.assertEqual(m.stale, 'trained on the old selection')
        X = np.zeros((10, len(FEATURES)), dtype=np.float32)
        scores = m.score(X, np.arange(10))
        self.assertEqual(scores.shape, (10, 6))
        np.testing.assert_allclose(scores.sum(1), 1, atol=1e-4)

    def test_both_bundled_arms_resolve_and_score(self):
        for arm in 'AB':
            path, stale = resolve_model(WORKFLOW, arm)
            self.assertTrue(path.is_file())
            self.assertIn('retrain', stale)
            model = FoldModels(path, 'current-features', 'current-selection', CLASSES,
                               year='2022postEE', slim_arm=arm, stale=stale)
            scores = model.score(np.zeros((10, len(FEATURES)), dtype=np.float32), np.arange(10))
            self.assertEqual(scores.shape, (10, 6))
            np.testing.assert_allclose(scores.sum(axis=1), 1, atol=1e-4)

    def test_stale_still_enforces_inputs_classes_and_checksums(self):
        meta = yaml.safe_load(OLD_A.read_text())
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            for rec in meta['models']:
                shutil.copy(OLD_A.parent / rec['path'], t / rec['path'])
            for change, error in ((lambda m: m.update(features=m['features'][::-1]), 'feature list'),
                                  (lambda m: m.update(classes=m['classes'][::-1]), 'class order'),
                                  (lambda m: m['models'][0].update(sha256='0' * 64), 'checksum')):
                bad = yaml.safe_load(OLD_A.read_text())
                change(bad)
                (t / 'meta.yaml').write_text(yaml.safe_dump(bad))
                with self.assertRaisesRegex(ValueError, error):
                    FoldModels(t / 'meta.yaml', 'f', 's', CLASSES, 5, slim_arm='A', stale='old')


if __name__ == '__main__':
    unittest.main()

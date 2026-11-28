"""Adopt negrw during slim writing, with an explicit already-corrected contract."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from analysis.sinks.slim_weights import apply_negrw
from analysis.sinks.hww import make_templates, channel_layout
from tests import test_legacy_slim as slim_support


class AppliedSlimNegrw(unittest.TestCase):
    def test_signed_inputs_variations_and_double_application_guard(self):
        raw = {'weight_nominal': np.array([2., -3., 4.]),
               'weight_testUp': np.array([4., -6., 8.])}
        g, std = np.array([.5, -.2, 0.]), np.array([.1, .3, 2.])
        result = apply_negrw(raw, g, std, 'CMS_negrw_vjets')
        np.testing.assert_allclose(result['weight_nominal'], [1., -.6, 0.])
        np.testing.assert_allclose(result['weight_testUp'], [2., -1.2, 0.])
        np.testing.assert_array_equal(result['signed_weight_nominal'], raw['weight_nominal'])
        np.testing.assert_allclose(result['weight_CMS_negrw_vjetsDown'], [.8, -1.5, -4.])
        np.testing.assert_allclose(result['weight_CMS_negrw_vjetsUp'], [1.2, .3, 4.])
        with self.assertRaisesRegex(ValueError, 'already applied'):
            apply_negrw(result, g, std)
        for bad in [np.array([np.nan, 0., 0.]), np.array([2., 0., 0.]), np.zeros(2)]:
            with self.assertRaises(ValueError):apply_negrw(raw, bad, std)

    def test_configured_v2_asset_on_synthetic_features(self):
        from analysis.workflows.config import WorkflowConfigBuilder
        cfg = WorkflowConfigBuilder('hww_legacy_slim_ab').build_workflow_config()
        model = Path(cfg.negrw['model'])
        if not model.is_file():
            self.skipTest('configured v2 model asset not readable')
        self.assertEqual(model.name, 'negrw_models_v2_20261112.joblib')
        sha = hashlib.sha256(model.read_bytes()).hexdigest()
        self.assertEqual(sha, 'af53567ccfeddeef94c1fa62b3a6ed3c1285937919ced3f7705c565b819155cb')
        bundle = joblib.load(model)
        values = {name: np.linspace(1, 2, 6, dtype=np.float32) for name in bundle['features']}
        x = np.column_stack([values[name] for name in bundle['features']])
        probabilities = np.stack([m.predict_proba(x)[:, 1] for m in bundle['models']])
        expected = 2 * probabilities.mean(axis=0) - 1
        with tempfile.TemporaryDirectory() as tmp:
            _, tab, _, weights, _ = slim_support.SlimRoundtrip().sink(
                Path(tmp), sample='DYto2L_2Jets_50', extra_values=values)
            np.testing.assert_allclose(tab['negrw_score'].to_numpy(), expected)
            np.testing.assert_allclose(tab['weight_nominal'].to_numpy(), np.abs(weights.weight()) * expected)
            self.assertEqual(tab.schema.metadata[b'negrw_model_sha256'].decode(), sha)

    def test_nominal_and_object_shift_parquet_and_template_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            models = [DummyClassifier(strategy='prior').fit(np.zeros((10, 1)),
                       [1] * n + [0] * (10-n)) for n in (7, 9)]
            model = tmp / 'v2.joblib'
            joblib.dump({'models': models, 'features': ['met_pt']}, model)
            sha = hashlib.sha256(model.read_bytes()).hexdigest()
            for shift in (None, 'CMS_scale_jUp'):
                with self.subTest(shift=shift):
                    p, tab, values, weights, _ = slim_support.SlimRoundtrip().sink(
                        tmp / (shift or 'nominal'), shift=shift,
                        sample='DYto2L_2Jets_50', negrw_model=model)
                    md = tab.schema.metadata
                    self.assertEqual(md[b'legacy_slim_schema_version'], b'3')
                    self.assertEqual(md[b'negrw_policy'], b'applied_to_weights')
                    self.assertEqual(md[b'negrw_applied'], b'true')
                    self.assertEqual(md[b'negrw_model_sha256'].decode(), sha)
                    self.assertNotIn('weight_negrw', tab.column_names)
                    np.testing.assert_allclose(tab['negrw_score'].to_numpy(), .6)
                    np.testing.assert_allclose(tab['negrw_std'].to_numpy(), .2)
                    np.testing.assert_array_equal(tab['signed_weight_nominal'].to_numpy(), weights.weight())
                    np.testing.assert_allclose(tab['weight_nominal'].to_numpy(), np.abs(weights.weight()) * .6)
                    self.assertIn('lhe_vpt', tab.column_names)
                    if shift is None:
                        self.assertIn('weight_CMS_negrw_vjetsUp', tab.column_names)
                        self.assertIn('CMS_negrw_vjetsUp', json.loads(md[b'weight_variations']))
                        self.assertIn('CMS_negrw_vjetsDown', json.loads(md[b'weight_variations']))
                        np.testing.assert_allclose(tab['weight_CMS_negrw_vjetsUp'].to_numpy(), np.abs(weights.weight()) * .8)
                        np.testing.assert_allclose(tab['weight_testUp'].to_numpy(), np.abs(weights.weight('testUp')) * .6)
                    else:
                        self.assertNotIn('weight_CMS_negrw_vjetsUp', tab.column_names)
                        self.assertNotIn('weight_testUp', tab.column_names)
                    scores = np.eye(6) * .7 + .05
                    comb = p.workflow_config.combine
                    args = (scores, comb['classes'], comb['channels'], comb['binning']['edges'])
                    direct = make_templates(*args, {'nominal': weights.weight()},
                        negrw=np.full(6, .6), nominal_weight=weights.weight(), layout=channel_layout(comb))
                    stored = make_templates(*args, {'nominal': tab['weight_nominal'].to_numpy()},
                        nominal_weight=tab['weight_nominal'].to_numpy(), layout=channel_layout(comb))
                    for channel in comb['channels']:
                        np.testing.assert_allclose(direct['nominal']['counts'][channel], stored['nominal']['counts'][channel])
                        np.testing.assert_allclose(direct['nominal']['sumw2'][channel], stored['nominal']['sumw2'][channel])
                    # The consumed model bytes stay frozen within this processor.
                    self.assertEqual(p._negrw_model_identity(), sha)


if __name__ == '__main__':unittest.main()

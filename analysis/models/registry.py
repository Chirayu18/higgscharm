"""Strict ONNX k-fold registry; no fallback to an old/in-sample model."""
from pathlib import Path
import hashlib
import yaml
import numpy as np
from analysis.features.hww import FEATURES, event_folds


# training_data.source_mode of models trained from train-mode (formerly legacy_slim) trees
SLIM_SOURCE_MODES = ('train', 'legacy_slim')


class FoldModels:
    """A registered k-fold model checked against the workflow it scores.

    stale: a reason string for a model knowingly trained on an older selection
    (set in the workflow YAML, see resolve_model). It skips the features/selection
    hash, era, training-provenance and arm checks, but never the input layout
    (feature list and order), class order, fold scheme or file checksums.
    """
    def __init__(self, manifest, features_hash, selection_hash, classes, folds=5,
                 allow_diagnostic=False, year=None, slim_arm=None, stale=None):
        self.path = Path(manifest).resolve()
        self.meta = yaml.safe_load(self.path.read_text())
        self.stale = stale or None
        m = self.meta
        if m.get('schema_version') != 1:
            raise ValueError('Unsupported model manifest schema')
        if m.get('features') != FEATURES:
            raise ValueError('Frozen model feature list/order differs from this workflow')
        if m.get('classes') != list(classes) or m.get('folds') != folds:
            raise ValueError('Frozen model class order/fold scheme mismatch')
        if m.get('fold_field') != 'event':
            raise ValueError('Only event modulo k fold assignment is supported')
        if m.get('diagnostic_only', False) and not allow_diagnostic:
            raise ValueError('Diagnostic model is forbidden for production; use --allow_diagnostic_model for a local test')
        if self.stale:
            import logging
            import sys
            msg = (f'STALE MODEL {self.path}: {self.stale}. Its features/selection hashes and training '
                   'provenance are NOT checked; outputs are labelled STALE and must be redone after retraining.')
            logging.warning(msg)
            print('WARNING: ' + msg, file=sys.stderr)
        else:
            if m.get('features_hash') != features_hash:
                raise ValueError('Frozen model features hash differs from this workflow')
            if m.get('selection_hash') != selection_hash:
                raise ValueError('Frozen model selection/corrections differ from this workflow')
            if not m.get('diagnostic_only', False):
                provenance = m.get('training_data', {})
                if any(not provenance.get(k) for k in ('workflow', 'eras', 'git_commit', 'filelist_sha256')):
                    raise ValueError('Production model needs a training-data manifest')
                # Neither hash contains the era: refuse to score an era the model never saw.
                if year is not None and year not in provenance['eras']:
                    raise ValueError(f'Model trained on eras {provenance["eras"]}; refusing to score {year}')
            # A model trained from train-mode A/B trees scores only its own signal arm,
            # and an arm is only scored by such a model.
            td = m.get('training_data', {})
            trained_slim = td.get('source_mode') in SLIM_SOURCE_MODES
            if trained_slim != (slim_arm is not None):
                raise ValueError('An A/B arm needs a model trained from train-mode trees for that arm '
                                 '(or one marked stale in the workflow YAML), and such a model needs --arm')
            if trained_slim and td.get('signal_arm') != slim_arm:
                raise ValueError(f'Model signal arm {td.get("signal_arm")} differs from {slim_arm}')
        records = m.get('models', [])
        if len(records) != folds or {x['fold'] for x in records} != set(range(folds)):
            raise ValueError('Exactly one model for each held-out fold is required')
        self.files = {}
        for rec in records:
            fold = rec['fold']
            if rec.get('excluded_fold') != fold:
                raise ValueError(f'Model {fold} must declare its excluded training fold')
            path = (self.path.parent / rec['path']).resolve()
            if hashlib.sha256(path.read_bytes()).hexdigest() != rec.get('sha256'):
                raise ValueError(f'Model file checksum mismatch: {path}')
            self.files[fold] = path
        self.folds, self.classes, self.sessions = folds, list(classes), {}
        self.manifest_hash = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def __getstate__(self):
        state = self.__dict__.copy()
        state['sessions'] = {}  # ORT sessions cannot be sent to coffea worker processes
        return state

    def score(self, X, event):
        import onnxruntime as ort
        assignment = event_folds(event, self.folds)
        if len(X) != len(assignment):
            raise ValueError('Model inputs and event IDs have different lengths')
        result = np.empty((len(X), len(self.classes)), dtype=np.float32)
        for fold in np.unique(assignment):
            fold = int(fold)
            mask = assignment == fold
            if fold not in self.sessions:
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = opts.inter_op_num_threads = 1
                self.sessions[fold] = ort.InferenceSession(str(self.files[fold]), opts,
                                                        providers=['CPUExecutionProvider'])
            sess = self.sessions[fold]
            scores = np.asarray(sess.run(None, {sess.get_inputs()[0].name: X[mask]})[0])
            if scores.shape != (int(mask.sum()), len(self.classes)):
                raise ValueError(f'Unexpected model score shape {scores.shape}')
            if (not np.all(np.isfinite(scores)) or np.any(scores < -1e-6)
                    or np.any(scores > 1 + 1e-6) or not np.allclose(scores.sum(1), 1., atol=1e-4)):
                raise ValueError('ONNX output must be finite class probabilities summing to one')
            result[mask] = scores
        return result


def _raw_inference_block(workflow):
    import importlib.resources
    with importlib.resources.open_text('analysis.workflows', f'{workflow}.yaml') as fh:
        return (yaml.safe_load(fh) or {}).get('inference') or {}


def resolve_model(workflow, arm=None, manifest=None, root=None):
    """(meta.yaml path, stale reason or None) for scoring `workflow` with signal `arm`.

    Order: explicit manifest; <root>/registered_<arm>/meta.yaml; workflow YAML.
    A campaign root requires its own registration and never falls back to an old
    YAML model. A stale flag also applies to the same file given explicitly.
    """
    entries = (_raw_inference_block(workflow).get('models') or {})
    def entry(value):
        if isinstance(value, str):
            return Path(value), None
        if not isinstance(value, dict) or not value.get('path'):
            raise ValueError(f'{workflow}: inference.models entries are a path or {{path, stale}}')
        return Path(value['path']), value.get('stale')
    known = {}
    for key, value in entries.items():
        path, stale = entry(value)
        known[str(path.resolve())] = stale
    if manifest:
        path = Path(manifest)
        return path.resolve(), known.get(str(path.resolve()))
    key = arm or 'nominal'
    if root and arm:
        path = Path(root) / f'registered_{arm}' / 'meta.yaml'
        if not path.is_file():
            raise ValueError(f'No campaign registration at {path}: train and run register.sh first')
        stale = known.get(str(path.resolve()))
        if stale:
            raise ValueError(f'Campaign registration {path} points to a stale model; retrain first')
        return path.resolve(), None
    if key in entries:
        path, stale = entry(entries[key])
        return path.resolve(), stale
    where = f' or {Path(root) / f"registered_{arm}" / "meta.yaml"}' if root and arm else ''
    raise ValueError(f'No registered model for {workflow} arm {arm}: give --model_manifest, set '
                     f'inference.models.{key} in the workflow YAML{where}. Train and run register.sh first.')

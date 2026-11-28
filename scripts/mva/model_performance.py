#!/usr/bin/env python3
"""Held-out performance of one completed k-fold b-hive training (arm A or B).

Generalizes the hard-coded 2026-11-13/16 A/B performance scripts to any
split_slim.py output + bhive_slim_training_jobs.py bhive_runs.json. Read-only:
never trains, exports, scores templates or touches models.

Checks before any number is computed (each failure aborts):
  * every fold has a completed training_provenance.json and finite metrics npz
    with exactly --epochs entries;
  * prediction.npy/truth.npy rows == split_manifest models[i].rows.test;
  * per fold and class, truth counts == label counts read from the fold's own
    test.txt parquet shards (row identity by class; the b-hive row order is not
    asserted, so no per-row weights are attached: weighted ROC is NOT produced);
  * class balance rule (Meta know-how heldout-same-balance-as-train): the
    held-out class fractions must equal the training-list fractions within
    --balance_sigma binomial standard errors; never a rebalanced test set;
  * fold coverage: folds 0..k-1 each exactly once.
Outputs (new directory): performance.json (numbers), roc.png, confusion.png,
learning_curves.png, manifest.json (sha256 of outputs + inputs). All numbers are
UNWEIGHTED held-out MC events, one class vs rest: not luminosity-weighted
sensitivity, not a fit result.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'plots'))
import numpy as np

from slim_common import new_dir, output_manifest, sha256, write_json, cernbox


def fold_paths(data_path, run, epochs):
    cfg, model = run['config'], run['model_name']
    ds, ts, tv = run['dataset_version'], run['test_dataset_version'], run['training_version']
    tail = Path(model) / f'epochs_{epochs}' / 'nominal'
    training = Path(data_path) / 'TrainingTask' / cfg / ds / tv / tail
    inference = Path(data_path) / 'InferenceTask' / cfg / ds / ts / tv / tail / 'test_attack_nominal'
    return training, inference


def to_probabilities(pred):
    """b-hive saves logits (2026-11-13 A note). Already-normalized rows are kept as is."""
    pred = np.asarray(pred, dtype=np.float64)
    if np.all(pred >= 0) and np.all(pred <= 1) and np.allclose(pred.sum(axis=1), 1., atol=1e-5):
        return pred, 'none (rows already probabilities)'
    p = np.exp(pred - pred.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    return p, 'row-wise softmax of saved logits'


def label_counts(list_file, nclass):
    import pyarrow.parquet as pq
    counts = np.zeros(nclass, dtype=np.int64)
    for path in Path(list_file).read_text().split():
        lab = pq.read_table(path, columns=['label'])['label'].to_numpy()
        if np.any((lab < 0) | (lab >= nclass)):
            raise ValueError(f'{path}: label outside class range')
        counts += np.bincount(lab, minlength=nclass)
    return counts


def roc(truth_pos, score):
    """Unweighted ROC without sklearn ties issues: thresholds at unique scores, descending."""
    order = np.argsort(-score, kind='mergesort')
    s, t = score[order], truth_pos[order]
    distinct = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    tp = np.cumsum(t)[distinct]
    fp = (distinct + 1) - tp
    P, N = t.sum(), len(t) - t.sum()
    if P == 0 or N == 0:
        raise ValueError('ROC needs both classes')
    tpr, fpr = np.r_[0, tp / P], np.r_[0, fp / N]
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    return fpr, tpr, float(trapezoid(tpr, fpr))


def compute(split_dir, runs, data_path, epochs, classes, balance_sigma=5.):
    split_dir = Path(split_dir)
    manifest = json.loads((split_dir / 'split_manifest.json').read_text())
    k = manifest['folds']
    if sorted(int(f) for f in runs) != list(range(k)):
        raise ValueError(f'bhive runs cover folds {sorted(runs)}, split has {k}')
    nclass = len(classes)
    probs, truths, folds, curves, balance = [], [], [], [], []
    transform = set()
    for fold in range(k):
        run = runs[str(fold)] if str(fold) in runs else runs[fold]
        m = manifest['models'][str(fold)]
        training, inference = fold_paths(data_path, run, epochs)
        prov = json.loads((training / 'training_provenance.json').read_text())
        if prov.get('status') != 'completed':
            raise ValueError(f'fold {fold}: training status {prov.get("status")}')
        pred, truth = np.load(inference / 'prediction.npy'), np.load(inference / 'truth.npy')
        if pred.shape != (m['rows']['test'], nclass) or truth.shape != (len(pred),):
            raise ValueError(f'fold {fold}: prediction {pred.shape}/truth {truth.shape} != split test rows '
                             f'{m["rows"]["test"]} x {nclass}')
        if not np.all(np.isfinite(pred)) or not np.isin(truth, np.arange(nclass)).all():
            raise ValueError(f'fold {fold}: nonfinite prediction or truth outside class range')
        test_counts = label_counts(split_dir / m['test_list'], nclass)
        got = np.bincount(truth.astype(np.int64), minlength=nclass)
        if not np.array_equal(test_counts, got):
            raise ValueError(f'fold {fold}: truth class counts {got.tolist()} != test-list labels {test_counts.tolist()}')
        train_counts = label_counts(split_dir / m['train_list'], nclass)
        if train_counts.sum() != m['rows']['train']:
            raise ValueError(f'fold {fold}: train-list rows {train_counts.sum()} != manifest {m["rows"]["train"]}')
        ft, fh = train_counts / train_counts.sum(), got / got.sum()
        se = np.sqrt(np.maximum(ft * (1 - ft), 1e-300) / got.sum())
        z = (fh - ft) / se
        balance.append(dict(fold=fold, train_counts=train_counts, test_counts=got, train_fraction=ft,
                            test_fraction=fh, z=z, max_abs_z=float(np.abs(z).max())))
        if np.abs(z).max() > balance_sigma:
            raise ValueError(f'fold {fold}: held-out class balance differs from training (max |z| '
                             f'{np.abs(z).max():.2f} > {balance_sigma}); never evaluate a rebalanced set')
        p, how = to_probabilities(pred)
        transform.add(how)
        probs.append(p)
        truths.append(truth.astype(np.int64))
        trace = dict(fold=fold)
        for role in ('training', 'validation'):
            with np.load(training / f'{role}_metrics.npz') as z_:
                trace[role] = {key: z_[key].tolist() for key in ('loss', 'acc') if key in z_}
            if any(len(v) != epochs or not np.all(np.isfinite(v)) for v in trace[role].values()) or not trace[role]:
                raise ValueError(f'fold {fold}: {role} metrics incomplete for {epochs} epochs')
        curves.append(trace)
        folds.append(dict(fold=fold, rows=len(truth), prediction=str(inference / 'prediction.npy'),
                          prediction_sha256=sha256(inference / 'prediction.npy'),
                          truth_sha256=sha256(inference / 'truth.npy'),
                          training_provenance=str(training / 'training_provenance.json'),
                          training_provenance_sha256=sha256(training / 'training_provenance.json'),
                          auc_one_vs_rest={c: roc(truth == i, p[:, i])[2] for i, c in enumerate(classes)
                                           if 0 < (truth == i).sum() < len(truth)}))
    if len(transform) != 1:
        raise ValueError(f'Folds disagree on prediction transform: {transform}')
    p, truth = np.concatenate(probs), np.concatenate(truths)
    rows = sum(manifest['models'][str(f)]['rows']['test'] for f in range(k))
    if len(truth) != rows:
        raise ValueError('Held-out rows differ from the split manifest total')
    grid = np.r_[0., np.geomspace(1e-6, 1., 512)]
    ovr = {}
    for i, c in enumerate(classes):
        fpr, tpr, a = roc(truth == i, p[:, i])
        ovr[c] = dict(auc=a, n_positive=int((truth == i).sum()), fpr=grid, tpr=np.interp(grid, fpr, tpr))
    pred = p.argmax(axis=1)
    cm = np.zeros((nclass, nclass), dtype=np.int64)
    np.add.at(cm, (truth, pred), 1)
    return dict(rows=int(len(truth)), classes=list(classes), folds=folds, fold_coverage=list(range(k)),
                weighting='UNWEIGHTED held-out MC events, one class vs rest; not luminosity-weighted, '
                          'not negrw-weighted, not a fit/sensitivity result',
                prediction_transform=transform.pop(), class_balance=balance,
                one_vs_rest=ovr, confusion_counts=cm, accuracy=float(np.trace(cm) / cm.sum()),
                training_curves=curves,
                curves_note='b-hive reports training metrics averaged over batches and validation over events')


def render(report, outdir, label):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tag = f'{label} | agent-made, unweighted held-out MC, NOT validated'
    fig, ax = plt.subplots(figsize=(6, 5))
    for c, r in report['one_vs_rest'].items():
        ax.plot(r['fpr'], r['tpr'], label=f'{c} (AUC {r["auc"]:.3f})')
    ax.set_xscale('log'); ax.set_xlim(1e-4, 1); ax.set_xlabel('false positive rate (rest)')
    ax.set_ylabel('true positive rate'); ax.legend(fontsize=7); ax.set_title(tag, fontsize=7, loc='left')
    fig.tight_layout(); fig.savefig(outdir / 'roc.png', dpi=120); plt.close(fig)
    cm = np.asarray(report['confusion_counts'], dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(norm, vmin=0, vmax=1, cmap='Blues')
    cls = report['classes']
    ax.set_xticks(range(len(cls)), cls, rotation=45, fontsize=7); ax.set_yticks(range(len(cls)), cls, fontsize=7)
    for i in range(len(cls)):
        for j in range(len(cls)):
            ax.text(j, i, f'{norm[i, j]:.2f}', ha='center', va='center', fontsize=6)
    ax.set_xlabel('predicted (argmax)'); ax.set_ylabel('true (row-normalized)')
    fig.colorbar(im); ax.set_title(tag, fontsize=7, loc='left')
    fig.tight_layout(); fig.savefig(outdir / 'confusion.png', dpi=120); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for t in report['training_curves']:
        for ax, key in zip(axes, ('loss', 'acc')):
            for role, ls in (('training', '-'), ('validation', '--')):
                if key in t[role]:
                    ax.plot(np.arange(1, len(t[role][key]) + 1), t[role][key], ls, label=f'f{t["fold"]} {role}')
    for ax, key in zip(axes, ('loss', 'accuracy')):
        ax.set_xlabel('epoch'); ax.set_ylabel(key + ' (reported b-hive metric)')
    axes[0].legend(fontsize=6, ncol=2); axes[0].set_title(tag, fontsize=7, loc='left')
    fig.tight_layout(); fig.savefig(outdir / 'learning_curves.png', dpi=120); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--split', required=True, help='split_slim.py output directory')
    p.add_argument('--bhive_runs', required=True, help='bhive_runs.json from bhive_slim_training_jobs.py')
    p.add_argument('--bhive_output', required=True, help='b-hive DATA_PATH of that training')
    p.add_argument('--bhive_config', required=True, help='b-hive config YAML (class order from truths)')
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--label', required=True, help='e.g. "noctag A 2022-2023"')
    p.add_argument('--balance_sigma', type=float, default=5.)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    if Path(a.output).exists():
        p.error(f'Refusing to overwrite {a.output}')
    import yaml
    classes = [x.removeprefix('is_') for x in yaml.safe_load(Path(a.bhive_config).read_text())['truths']]
    split = json.loads((Path(a.split) / 'split_manifest.json').read_text())
    if split.get('classes') and list(split['classes']) != classes:
        raise ValueError(f'b-hive truths {classes} != split classes {split["classes"]}')
    runs = json.loads(Path(a.bhive_runs).read_text())
    report = compute(a.split, runs, a.bhive_output, a.epochs, classes, a.balance_sigma)
    report.update(label=a.label, signal_arm=split.get('signal_arm'), eras=split.get('eras'),
                  synthetic_smoke=bool(split.get('synthetic_smoke')))
    out = new_dir(a.output)
    write_json(out / 'performance.json', report)
    render(json.loads((out / 'performance.json').read_text()), out, a.label)
    output_manifest(out, dict(split_manifest=dict(path=str(Path(a.split, 'split_manifest.json').resolve()),
                                                  sha256=sha256(Path(a.split, 'split_manifest.json'))),
                              bhive_runs=dict(path=a.bhive_runs, sha256=sha256(a.bhive_runs)),
                              bhive_config=dict(path=a.bhive_config, sha256=sha256(a.bhive_config))),
                    dict(tool='scripts/mva/model_performance.py', tool_sha256=sha256(__file__), cernbox=cernbox(out)))
    print(out / 'manifest.json')


if __name__ == '__main__':
    main()

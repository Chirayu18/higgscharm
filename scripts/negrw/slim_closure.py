#!/usr/bin/env python3
"""negrw closure diagnostic on schema-3 slim trees (G3-style; DIAGNOSTIC ONLY).

For every negrw-applied MC sample, compares per bin the raw signed nominal yield
N_b = sum w (signed_weight_nominal) with the corrected yield after the approved
per-(era, sample) renormalization k*A_b, A_b = sum |w| g (g = stored negrw_score,
k = sum w / sum |w| g, i.e. the selected-yield renormalization the cards apply).
The residual covariance is the approved one: negrw_stats.shape_cov (fitted-k,
shared-event covariance, summed over independent era groups; chi2 on the
non-null eigenspace) and chi2_with_nuis adds the CMS_negrw_vjets direction
(g_up = clip(g + negrw_std, -1, 1)) exactly as negrw_v2_corrected_report.py.
The inclusive ratio uses negrw_stats.ratio_and_err (delta method).

Binnings:
  --binning fitbins --model_manifest MM : the card fit bins (argmax channel x
      discriminant bin) of the registered slim fold models of the arm; the event
      -> bin map is cross-checked per tree against analysis.sinks.hww.make_templates
      (nominal weights) and the run aborts on any difference;
  --binning <column>:e0,e1,...  (or <column>:nbins:lo:hi): kinematic bins with
      under/overflow bins included, no model needed.
Never a physics validation or model acceptance; the shape test of a fixed model
on the same rows it renormalizes; no new negrw training or rescoring. Outputs
closure.json, closure_<sample>.png, manifest.json in a new directory.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'plots'))
import numpy as np

from negrw_stats import shape_cov, ratio_and_err
from slim_common import new_dir, output_manifest, sha256, write_json, cernbox


class FitBins:
    """Event -> card fit-bin index, same rule as make_templates (single SR + CRs, no splits)."""

    def __init__(self, cfg, models):
        from analysis.sinks.hww import channel_layout
        c = cfg.combine
        if c.get('channel_splits'):
            raise ValueError('channel splits are not supported')
        self.cfg, self.models = cfg, models
        self.classes, self.layout = list(c['classes']), channel_layout(c)
        self.channels = list(self.layout)
        self.edges = np.asarray(c['binning']['edges'], dtype=float)
        self.nb = len(self.edges) - 1
        self.size = len(self.channels) * self.nb
        self.labels = [f'{ch}[{i}]' for ch in self.channels for i in range(self.nb)]

    def index(self, table):
        from analysis.features.hww import FEATURES, matrix
        from analysis.sinks.hww import make_templates
        scores = np.asarray(self.models.score(matrix({k: table[k].to_numpy() for k in FEATURES}),
                                              table['event'].to_numpy()))
        winner = np.argmax(scores, axis=1)
        d = np.clip(np.max(scores, axis=1), self.edges[0], np.nextafter(self.edges[-1], self.edges[0]))
        b = np.clip(np.digitize(d, self.edges) - 1, 0, self.nb - 1)
        ch_of_class = {cls: i for i, (ch, (cls, *_)) in enumerate(self.layout.items())}
        chan = np.array([ch_of_class[self.classes[w]] for w in winner], dtype=np.int64)
        idx = chan * self.nb + b
        w = table['weight_nominal'].to_numpy()
        ref = make_templates(scores, self.classes, self.cfg.combine['channels'], self.edges, {'nominal': w},
                             layout=self.layout)['nominal']['counts']
        mine = np.bincount(idx, weights=w, minlength=self.size).reshape(len(self.channels), self.nb)
        for i, ch in enumerate(self.channels):
            if not np.allclose(mine[i], np.asarray(ref[ch]), rtol=1e-10, atol=1e-12):
                raise ValueError(f'fit-bin map differs from make_templates in {ch}')
        return idx


class VarBins:
    def __init__(self, column, edges):
        self.column, self.edges = column, np.asarray(edges, dtype=float)
        if len(self.edges) < 2 or not np.all(np.diff(self.edges) > 0):
            raise ValueError('edges must be strictly increasing')
        self.size = len(self.edges) + 1
        self.labels = ['underflow'] + [f'[{a:g},{b:g})' for a, b in zip(self.edges[:-1], self.edges[1:])] + ['overflow']

    def index(self, table):
        x = table[self.column].to_numpy().astype(float)
        if not np.all(np.isfinite(x)):
            raise ValueError(f'nonfinite {self.column}')
        return np.digitize(x, self.edges)


def collect(sources, routeb, arm, binning):
    """Rows of every negrw-applied MC sample (nominal trees only)."""
    rows = {}
    for source in sources:
        for table, md, applied in source.tables(routeb, arm, nominal_only=True):
            if not applied or not len(table):
                continue
            w = table['signed_weight_nominal'].to_numpy().astype(float)
            g = table['negrw_score'].to_numpy().astype(float)
            sd = table['negrw_std'].to_numpy().astype(float)
            if not np.allclose(np.abs(w) * g, table['weight_nominal'].to_numpy(), rtol=1e-12, atol=1e-12):
                raise ValueError(f'{md["path"]}: weight_nominal != |signed| * negrw_score')
            r = rows.setdefault(md['sample'], {'idx': [], 'w': [], 'g': [], 'sd': [], 'era': []})
            r['idx'].append(binning.index(table)); r['w'].append(w); r['g'].append(g); r['sd'].append(sd)
            r['era'].append(np.full(len(w), source.year))
    return {s: {k: np.concatenate(v) for k, v in r.items()} for s, r in rows.items()}


def closure(rows, binning, min_events=50):
    res = {}
    for sample, r in sorted(rows.items()):
        eras = sorted(set(r['era'].tolist()))
        groups = [r['era'] == e for e in eras]
        g_up = np.clip(r['g'] + r['sd'], -1, 1)
        S = shape_cov(r['idx'], binning.size, r['w'], r['g'], groups, g_up=g_up, min_events=min_events)
        ratio, err = ratio_and_err(r['w'], r['g'])
        entry = dict(eras=eras, n=int(len(r['w'])), inclusive_ratio=ratio, inclusive_ratio_staterr_delta=err,
                     per_era={e: dict(zip(('ratio', 'staterr_delta'), ratio_and_err(r['w'][m], r['g'][m])))
                              for e, m in zip(eras, groups)})
        if S is None:
            entry['shape'] = f'skipped: fewer than 2 populated bins or no era group with >= {min_events} events'
        else:
            N, RW, C, ok = S['N'], S['RW'], S['C'], S['ok']
            with np.errstate(divide='ignore', invalid='ignore'):
                pull = np.where(ok, S['r'] / np.sqrt(np.where(ok, np.diag(C), 1)), 0.)
                rel = np.where(N != 0, S['r'] / N, np.nan)
                nu = np.where(RW != 0, S['Delta'] / RW, np.nan)
            entry['shape'] = dict(nb_populated=S['nb'], rank=S['rank'], chi2=S['chi2'],
                                  chi2_with_nuis=S['chi2_with_nuis'], n_used=S['n'],
                                  bins=binning.labels, raw_signed_N=N, renormalized_corrected_kA=RW,
                                  residual_kA_minus_N=S['r'], covariance=C, populated=ok,
                                  marginal_pull=pull, rel_resid=rel, rel_nuis_up=nu,
                                  max_abs_marginal_pull=float(np.abs(pull).max()))
        res[sample] = entry
    return res


def render(res, outdir, tag):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for sample, e in res.items():
        if not isinstance(e['shape'], dict):
            continue
        s = e['shape']
        x = np.arange(len(s['bins']))
        fig, (a, b) = plt.subplots(2, 1, figsize=(max(6, .25 * len(x)), 5), sharex=True,
                                   gridspec_kw={'height_ratios': [2, 1]})
        a.step(x, s['raw_signed_N'], where='mid', label='raw signed N')
        a.step(x, s['renormalized_corrected_kA'], where='mid', label='corrected, renormalized kA')
        a.set_yscale('symlog'); a.legend(fontsize=7)
        a.set_title(f'{tag} | {sample} | chi2/rank {s["chi2"]:.1f}/{s["rank"]} (with negrw nuis '
                    f'{s["chi2_with_nuis"]:.1f}) | DIAGNOSTIC ONLY', fontsize=7, loc='left')
        b.bar(x, s['marginal_pull'], color='gray'); b.axhline(0, color='k', lw=.6)
        b.set_ylabel('(kA-N)/sigma', fontsize=7)
        b.set_xticks(x, s['bins'], rotation=90, fontsize=5)
        fig.tight_layout(); fig.savefig(outdir / f'closure_{sample}.png', dpi=110); plt.close(fig)


def run(sources, routeb, arm, binning, outdir, inputs, tag, binning_desc, min_events=50):
    out = new_dir(outdir)
    rows = collect(sources, routeb, arm, binning)
    if not rows:
        raise ValueError('No negrw-applied rows in these inputs')
    res = closure(rows, binning, min_events)
    write_json(out / 'closure.json', dict(
        status='DIAGNOSTIC negrw closure on slim trees; agent-made; no physics validation or model acceptance',
        method='negrw_stats.shape_cov (fitted-k shared-event covariance over era groups) + ratio_and_err; '
               'as negrw_v2_corrected_report.py F1/F2', arm=arm, binning=binning_desc,
        eras=sorted(s.year for s in sources), min_events_per_group=min_events, samples=res))
    render(res, out, tag)
    return output_manifest(out, inputs, dict(tool='scripts/negrw/slim_closure.py', tool_sha256=sha256(__file__),
                                             negrw_stats_sha256=sha256(Path(__file__).resolve().parent / 'negrw_stats.py'),
                                             cernbox=cernbox(out)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('-w', '--workflow', required=True)
    p.add_argument('--input_manifest', required=True)
    p.add_argument('--eras', nargs='+', required=True)
    p.add_argument('--arm', choices=['A', 'B'], required=True)
    p.add_argument('--binning', required=True, help='fitbins | <column>:e0,e1,... | <column>:nbins:lo:hi')
    p.add_argument('--model_manifest', help='required for fitbins')
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--min_events', type=int, default=50)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    if Path(a.output).exists():
        p.error(f'Refusing to overwrite {a.output}')
    from analysis.features.hww import signature, selection_signature
    from analysis.filesets.utils import get_dataset_config
    from analysis.processors.base import _routeb_provenance
    from analysis.sinks.slim_inputs import SlimInputs
    from analysis.stitching.hplusc_routeb import RouteBConfig
    from analysis.workflows.config import WorkflowConfigBuilder
    from scripts.combine.build_cards_from_templates import negrw_identity
    cfg = WorkflowConfigBuilder(a.workflow).build_workflow_config()
    routeb = RouteBConfig.from_workflow(a.workflow)
    raw = Path(a.input_manifest).read_bytes()
    sources = [SlimInputs(json.loads(raw), a.workflow, e, cfg, get_dataset_config(e), signature(cfg),
                          selection_signature(cfg), negrw_identity(cfg), _routeb_provenance(a.workflow), a.folds)
               for e in a.eras]
    if a.binning == 'fitbins':
        if not a.model_manifest:
            p.error('fitbins needs --model_manifest')
        from analysis.models.registry import FoldModels
        from scripts.combine.slim_templates import arm_config, check_model_binding
        c2 = arm_config(cfg, a.arm)
        models = [FoldModels(a.model_manifest, signature(c2), selection_signature(c2), c2.combine['classes'],
                             a.folds, False, year=e, slim_arm=a.arm) for e in a.eras][0]
        for source in sources:
            check_model_binding(models, a.arm, source, input_manifest_sha256=hashlib.sha256(raw).hexdigest())
        binning = FitBins(c2, models)
    else:
        col, spec = a.binning.split(':', 1)
        parts = spec.split(':')
        edges = (np.linspace(float(parts[1]), float(parts[2]), int(parts[0]) + 1) if len(parts) == 3
                 else np.array([float(x) for x in spec.split(',')]))
        binning = VarBins(col, edges)
    inputs = dict(input_manifest=dict(path=str(Path(a.input_manifest).resolve()), sha256=hashlib.sha256(raw).hexdigest()),
                  model_manifest=dict(path=a.model_manifest, sha256=sha256(a.model_manifest)) if a.model_manifest else None,
                  workflow=a.workflow)
    run(sources, routeb, a.arm, binning, a.output, inputs, f'{"+".join(a.eras)} arm {a.arm}', a.binning, a.min_events)
    print(Path(a.output) / 'manifest.json')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Render pulls/constraints, prefit vs postfit shapes and impact rankings.

Used by run_impacts.py; also standalone (uproot + matplotlib, no ROOT needed
for plotting):

  python3 render_fit_diagnostics.py --fitdiag fitDiagnostics_X.root \
      --fit_summary fit_summary.json --output NEWDIR [--impacts impacts_ranked.json] --label TEXT

Outputs (NEW directory): pulls_fit_b/fit_s.{png,pdf}, prepostfit_<channel>.{png,pdf},
impacts_top.{png,pdf} and plots.json (sha256 of every file plus the plotted numbers).
The dataset in these fits is an Asimov dataset; it is labelled as such, never as data.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference_common import new_dir, sha256  # noqa: E402

MCSTAT_PREFIX = 'prop_bin'


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def _save(fig, out, stem, files):
    for ext in ('png', 'pdf'):
        f = out / f'{stem}.{ext}'
        fig.savefig(f, dpi=150)
        files[f.name] = sha256(f)


def render_pulls(fit_summary, out, label, files, top=40):
    plt = _plt()
    numbers = {}
    for fit in ('fit_b', 'fit_s'):
        pars = {n: e for n, e in fit_summary[fit]['params'].items()
                if 'pull' in e and not n.startswith(MCSTAT_PREFIX)}
        if not pars:
            continue
        names = sorted(pars, key=lambda n: (-abs(pars[n]['pull']), pars[n]['constraint']))[:top]
        y = np.arange(len(names))[::-1]
        fig, ax = plt.subplots(figsize=(7.5, 1.4 + 0.26 * len(names)))
        ax.axvspan(-2, 2, color='#ffcc00', alpha=0.35, lw=0)
        ax.axvspan(-1, 1, color='#00cc00', alpha=0.35, lw=0)
        ax.axvline(0, color='black', lw=0.8)
        ax.errorbar([pars[n]['pull'] for n in names], y, xerr=[pars[n]['constraint'] for n in names],
                    fmt='o', ms=4, color='black', lw=1, capsize=0)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=7)
        ax.set_xlim(-3, 3)
        ax.set_xlabel(r'pull $(\hat\theta-\theta_0)/\sigma_0$, bar = $\sigma_{post}/\sigma_0$')
        ax.set_title(f'{fit}: pulls and constraints ({label}; prop_bin* not shown)', fontsize=9, loc='left')
        fig.tight_layout()
        _save(fig, out, f'pulls_{fit}', files)
        plt.close(fig)
        numbers[fit] = {n: dict(pull=pars[n]['pull'], constraint=pars[n]['constraint']) for n in names}
    return numbers


def _hist(obj):
    vals = np.asarray(obj.values(), dtype=float)
    errs = np.asarray(obj.errors(), dtype=float)
    edges = np.asarray(obj.axis().edges(), dtype=float)
    return vals, errs, edges


def render_prepost(fitdiag, out, label, files):
    import uproot
    plt = _plt()
    numbers = {}
    with uproot.open(fitdiag) as f:
        if 'shapes_prefit' not in f or 'shapes_fit_b' not in f:
            raise RuntimeError('fitDiagnostics file lacks shapes (run with --saveShapes)')
        pre, post = f['shapes_prefit'], f['shapes_fit_b']
        channels = sorted({k.split('/')[0] for k in pre.keys(cycle=False) if '/' in k})
        for ch in channels:
            keys = {k for k in pre[ch].keys(cycle=False) if '/' not in k}   # uproot: relative to the subdirectory
            procs = sorted(k for k in keys if not k.startswith('total') and k != 'data')
            if 'total_background' not in keys:
                continue
            tb, tbe, edges = _hist(pre[ch]['total_background'])
            pb, pbe, _ = _hist(post[ch]['total_background'])
            centers = 0.5 * (edges[1:] + edges[:-1])
            fig, (ax, rx) = plt.subplots(2, 1, figsize=(7, 6), sharex=True,
                                         gridspec_kw=dict(height_ratios=[3, 1], hspace=0.05))
            bottom = np.zeros_like(tb)
            cmap = plt.get_cmap('tab10')
            for i, pr in enumerate(procs):
                v, _, _ = _hist(pre[ch][pr])
                ax.bar(edges[:-1], v, width=np.diff(edges), bottom=bottom, align='edge',
                       color=cmap(i % 10), alpha=0.75, lw=0, label=f'{pr} (prefit)')
                bottom = bottom + v
            ax.stairs(tb + tbe, edges, baseline=tb - tbe, fill=True, color='grey', alpha=0.3,
                      label='prefit bkg unc.')
            ax.stairs(pb, edges, color='black', lw=1.5, label='postfit bkg (fit_b)')
            if 'data' in keys:
                g = pre[ch]['data']
                x, yv = g.values()
                ax.plot(x, yv, 'ko', ms=3, label='Asimov pseudo-data')
            ax.set_ylabel('events / bin')
            ax.legend(fontsize=7, ncol=2, frameon=False)
            ax.set_title(f'{ch}  ({label})', fontsize=9, loc='left')
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = np.where(tb > 0, pb / tb, np.nan)
                rel = np.where(tb > 0, tbe / tb, np.nan)
            rx.fill_between(centers, 1 - rel, 1 + rel, step='mid', color='grey', alpha=0.3)
            rx.plot(centers, ratio, 'k_', ms=10)
            rx.axhline(1, color='black', lw=0.7)
            rx.set_ylabel('post/pre')
            rx.set_xlabel('discriminant bin')
            fig.align_ylabels()
            _save(fig, out, f'prepostfit_{ch}', files)
            plt.close(fig)
            numbers[ch] = dict(prefit_total_background=tb.tolist(), postfit_total_background=pb.tolist(),
                               prefit_unc=tbe.tolist(), postfit_unc=pbe.tolist())
    return numbers


def render_impacts(ranked_json, out, label, top=30, files=None, standalone=True):
    plt = _plt()
    out = new_dir(out) if standalone else Path(out)
    files = {} if files is None else files
    data = json.loads(Path(ranked_json).read_text())
    best = data['POIs'][0]['fit'][1]
    rows = [(p['name'], p['r'][2] - best, p['r'][0] - best, p['impact_r']) for p in data['params']]
    rows.sort(key=lambda r: -abs(r[3]))
    rows = rows[:top]
    if rows:
        y = np.arange(len(rows))[::-1]
        fig, ax = plt.subplots(figsize=(7.5, 1.4 + 0.26 * len(rows)))
        ax.barh(y, [r[1] for r in rows], color='#3a78d6', height=0.7, label=r'$+1\sigma$ ($\theta$ up)')
        ax.barh(y, [r[2] for r in rows], color='#e36c5d', height=0.7, label=r'$-1\sigma$ ($\theta$ down)')
        ax.axvline(0, color='black', lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels([r[0] for r in rows], fontsize=7)
        ax.set_xlabel(r'$\Delta\hat r$ (postfit impact, combineTool -M Impacts)')
        ax.set_title(f'Top {len(rows)} impacts ({label}; prop_bin* excluded)', fontsize=9, loc='left')
        ax.legend(fontsize=8, frameon=False, loc='lower right')
        fig.tight_layout()
        _save(fig, out, 'impacts_top', files)
        plt.close(fig)
    numbers = [dict(name=r[0], d_up=r[1], d_down=r[2], impact=r[3]) for r in rows]
    if standalone:
        (out / 'impacts_numbers.json').write_text(json.dumps(dict(rows=numbers, files=files), indent=1))
    return dict(dir=str(out), files=files, top=numbers)


def render_all(fitdiag, fit_summary_json, out, label):
    out = new_dir(out)
    files = {}
    fs = json.loads(Path(fit_summary_json).read_text())
    numbers = dict(pulls=render_pulls(fs, out, label, files),
                   prepostfit=render_prepost(fitdiag, out, label, files),
                   fitdiag_sha256=sha256(fitdiag), label=label)
    numbers['files'] = files
    (out / 'plots.json').write_text(json.dumps(numbers, indent=1))
    return dict(dir=str(out), files=files)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--fitdiag')
    p.add_argument('--fit_summary')
    p.add_argument('--impacts')
    p.add_argument('--output', required=True)
    p.add_argument('--label', required=True)
    a = p.parse_args(argv)
    if bool(a.fitdiag) != bool(a.fit_summary):
        p.error('--fitdiag and --fit_summary go together')
    if not (a.fitdiag or a.impacts):
        p.error('nothing to render')
    out = new_dir(a.output)
    if a.fitdiag:
        print(render_all(a.fitdiag, a.fit_summary, out / 'fit', a.label))
    if a.impacts:
        print(render_impacts(a.impacts, out / 'impacts', a.label))
    return 0


if __name__ == '__main__':
    sys.exit(main())

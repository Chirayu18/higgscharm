#!/usr/bin/env python3
"""Render blind expected limits from run_expected_limits.py summary.json files.

  python3 render_limits.py --summary A/summary.json --summary B/summary.json \
      --output /eos/.../limits_plot_v1 [--groups 2022preEE,...,all] [--modes full,stat_only] [--logx]

Writes into a NEW directory: expected_limits.png, expected_limits.pdf and
numbers.json (every plotted quantile, with the sha256 of the summary it came
from). Refuses summaries that are not validated=True, that are missing a
quantile, or that are nonfinite. Rows are arm x mode x group; the band is the
standard 68 %/95 % expected band around the median. Synthetic-toy inputs are
stamped on the figure.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference_common import EXPECTED_QUANTILES, InferenceError, new_dir, sha256, write_json  # noqa: E402


def load_rows(summaries, groups=None, modes=None):
    rows, sources, kinds = [], {}, set()
    for s in summaries:
        d = json.loads(Path(s).read_text())
        if d.get('validated') is not True:
            raise InferenceError(f'{s}: summary is not validated; refusing to render')
        kinds.add(d['input_kind'])
        sources[str(Path(s).absolute())] = sha256(s)
        for mode in d['modes']:
            if modes and mode not in modes:
                continue
            for g, r in d['results'][mode].items():
                if groups and g not in groups:
                    continue
                q = [r['quantiles'].get(str(k)) for k in EXPECTED_QUANTILES]
                if any(v is None or not math.isfinite(v) or v <= 0 for v in q):
                    raise InferenceError(f'{s}: bad quantiles for {mode}/{g}: {q}')
                if any(b < a for a, b in zip(q, q[1:])):
                    raise InferenceError(f'{s}: unordered quantiles for {mode}/{g}')
                rows.append(dict(arm=d['arm'], mode=mode, group=g, quantiles=q, source=str(Path(s).absolute()),
                                 input_kind=d['input_kind'], mass=d['mass']))
    if not rows:
        raise InferenceError('nothing to render (check --groups/--modes)')
    if groups:
        order = {g: i for i, g in enumerate(groups)}
        rows.sort(key=lambda r: (r['arm'], r['mode'], order[r['group']]))
    return rows, sources, kinds


def render(rows, kinds, out, logx=False, title=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = len(rows)
    fig, ax = plt.subplots(figsize=(8.5, 1.2 + 0.42 * n))
    y = list(range(n))[::-1]
    for yi, r in zip(y, rows):
        q2, q16, q50, q84, q975 = r['quantiles']
        ax.fill_betweenx([yi - 0.32, yi + 0.32], q2, q975, color='#ffcc00', lw=0, zorder=1)
        ax.fill_betweenx([yi - 0.32, yi + 0.32], q16, q84, color='#00cc00', lw=0, zorder=2)
        ax.plot([q50, q50], [yi - 0.32, yi + 0.32], color='black', ls='--', lw=1.5, zorder=3)
        ax.text(1.01, yi, f'{q50:.4g}', transform=ax.get_yaxis_transform(), va='center', fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([f'{r["arm"]}  {r["mode"]}  {r["group"]}' for r in rows], fontsize=8)
    if logx:
        ax.set_xscale('log')
    ax.set_xlabel('95% CL upper limit on r (expected, background-only Asimov)')
    ax.grid(axis='x', alpha=0.25, lw=0.6)
    ax.spines[['top', 'right']].set_visible(False)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color='black', ls='--', label='median expected'),
                       Patch(color='#00cc00', label='68% expected'),
                       Patch(color='#ffcc00', label='95% expected')],
              loc='lower right', fontsize=8, frameon=False)
    stamp = 'blind, agent-reported'
    if 'synthetic_toy' in kinds:
        stamp = 'SYNTHETIC TOY CARDS - software check, not a physics result'
    ax.set_title((title or 'Expected limits') + f'  (mH label {rows[0]["mass"]:g})', loc='left', fontsize=10)
    fig.text(0.01, 0.005, stamp, fontsize=8, color='#b00000' if 'synthetic_toy' in kinds else '#444444')
    fig.tight_layout(rect=(0, 0.03, 0.95, 1))
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'expected_limits.{ext}', dpi=160)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--summary', action='append', required=True)
    p.add_argument('--output', required=True, help='NEW directory')
    p.add_argument('--groups', help='comma list and order of groups to show')
    p.add_argument('--modes', help='comma list of modes to show')
    p.add_argument('--logx', action='store_true')
    p.add_argument('--title')
    a = p.parse_args(argv)
    groups = [g for g in a.groups.split(',') if g] if a.groups else None
    modes = [m for m in a.modes.split(',') if m] if a.modes else None
    try:
        rows, sources, kinds = load_rows(a.summary, groups, modes)
    except (InferenceError, KeyError, FileNotFoundError) as e:
        print(f'render_limits: refused: {e}', file=sys.stderr)
        return 2
    out = new_dir(a.output)
    render(rows, kinds, out, a.logx, a.title)
    write_json(out / 'numbers.json', dict(
        quantile_order=list(EXPECTED_QUANTILES), rows=rows, summaries=sources, input_kinds=sorted(kinds),
        files={f: sha256(out / f) for f in ('expected_limits.png', 'expected_limits.pdf')}))
    print(out / 'expected_limits.png')
    return 0


if __name__ == '__main__':
    sys.exit(main())

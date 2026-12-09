#!/usr/bin/env python3
"""Compare the two OFFLINE signal arms (A all-4FS, B 4FS GEN0 + 3FS GEN>=1) of one era.

Inputs are two make_combine_inputs.py card directories (scored.coffea, scoring_policy.json,
cards/templates.root, cards/template_policy.json). Read-only. Produces:
  * per-process, per-channel nominal yields and MC-stat errors read from each
    arm's written templates.root (the card inputs, after the approved floor and
    shape-only policy) -> yields.json and yields.png;
  * normalized nominal shape overlays A vs B with B/A ratio per channel and
    process -> shapes_<channel>.png;
  * signal composition by SOURCE DATASET (central 4FS vs 3FS samples, each with
    the rows its arm keeps: A all 4FS; B 4FS GEN0 / 3FS GEN>=1 by the stored
    stitching mask). Per-sample yields use the per-sample RUN records of
    scored.coffea with the cards' own scale (lumi*xsec/full sumw for A; Route-B
    sink_scale_factors for B) and normalize_record. Nothing is decomposed from
    the summed templates. The per-sample sum is cross-checked against the
    written signal template (differences can only come from the non-positive
    bin floor) -> composition.json;
  * the full-generated scale factors / stitching normalization recorded by each
    arm's template_policy.json.
A and B are alternatives; no cross section, correlation or preference between them
is introduced here. Signal-strength-like comparisons are not made.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'plots'))
import numpy as np

from slim_common import new_dir, output_manifest, sha256, write_json, cernbox


def read_arm(directory, arm, era):
    directory = Path(directory)
    policy = json.loads((directory / 'scoring_policy.json').read_text())
    if policy.get('signal_arm') != arm or policy.get('source_mode') not in ('train', 'legacy_slim'):
        raise ValueError(f'{directory}: scoring_policy signal_arm {policy.get("signal_arm")} != {arm}')
    from coffea.util import load
    scored = load(str(directory / 'scored.coffea'))
    prov = scored['provenance']
    if prov.get('signal_arm') != {arm} or prov.get('year') != {era}:
        raise ValueError(f'{directory}: scored provenance arm/era {prov.get("signal_arm")}/{prov.get("year")}')
    cards = directory / 'cards'
    tpol = json.loads((cards / 'template_policy.json').read_text()) if (cards / 'template_policy.json').exists() else None
    return dict(dir=directory, policy=policy, scored=scored, cards=cards, template_policy=tpol,
                diagnostic=bool(policy.get('diagnostic_model')))


def card_yields(root, channels, classes):
    import uproot
    out, edges = {}, None
    with uproot.open(root) as f:
        for ch in channels:
            for p in classes:
                h = f[f'{ch}_{p}']
                e = h.axis().edges()
                if edges is None:
                    edges = e
                elif not np.array_equal(edges, e):
                    raise ValueError('Binning differs between templates')
                out[ch, p] = (h.values().astype(float), h.variances().astype(float))
    return out, edges


def composition(arm_data, cfg, arm, era, routeb, datasets, lumi):
    """Per signal-sample nominal yield per channel, same scale rules as make_process_hists."""
    from scripts.combine.build_cards_from_templates import normalize_record
    output, combine = arm_data['scored'], cfg.combine
    category = next(iter(cfg.event_selection['categories']))
    signal_procs = combine['process_map'][combine['signal']]
    samples = {s: e for s, e in output['samples'].items()
               if s in datasets and datasets[s]['process'].strip() in signal_procs}
    scale = {}
    if arm == 'B':
        from analysis.stitching.routeb_io import sink_scale_factors
        from analysis.processing_checks import sample_kind
        mc = {s: e for s, e in output['samples'].items() if sample_kind(s, datasets[s]) == 'mc'}
        stitched, _ = sink_scale_factors(routeb, mc, lumi, {s: float(datasets[s]['xsec']) for s in mc},
                                         era_samples=datasets)
        scale.update({s: v['scale'] for s, v in stitched.items()})
    out = {}
    for s, e in samples.items():
        sc = scale.get(s, lumi * float(datasets[s]['xsec']) / float(e['sumw']))
        rec = e.get('templates', {}).get(category, {}).get('nominal')
        yields = {ch: (np.asarray(c), np.asarray(v)) for ch, (c, v) in normalize_record(rec, sc).items()} if rec else {}
        out[s] = dict(scheme=routeb.scheme_of(s), scale=sc, selected_events=e.get('selected_events'),
                      per_channel={ch: dict(yield_bins=c, total=float(c.sum()), sumw2_total=float(v.sum()))
                                   for ch, (c, v) in yields.items()})
    return out


def compare(a, b, cfg, era, routeb, datasets, lumi):
    from analysis.sinks.hww import final_channels
    combine = cfg.combine
    channels, classes = final_channels(combine), list(combine['classes'])
    if a['diagnostic'] != b['diagnostic']:
        raise ValueError('Refusing to compare a diagnostic-model arm with a production-model arm')
    if a['policy'].get('input_manifest_sha256') != b['policy'].get('input_manifest_sha256'):
        raise ValueError('A and B were scored from different slim input manifests')
    ya, ea = card_yields(a['cards'] / 'templates.root', channels, classes)
    yb, eb = card_yields(b['cards'] / 'templates.root', channels, classes)
    if not np.array_equal(ea, eb):
        raise ValueError('A and B template binning differs')
    yields = {}
    for ch in channels:
        for p in classes:
            yields[f'{ch}|{p}'] = dict(A=float(ya[ch, p][0].sum()), A_stat=float(np.sqrt(ya[ch, p][1].sum())),
                                      B=float(yb[ch, p][0].sum()), B_stat=float(np.sqrt(yb[ch, p][1].sum())))
    comp = {}
    for arm, d in (('A', a), ('B', b)):
        c = composition(d, cfg, arm, era, routeb, datasets, lumi)
        y = ya if arm == 'A' else yb
        check = {}
        for ch in channels:
            per = sum((s['per_channel'].get(ch, {}).get('yield_bins', 0) for s in c.values()),
                      np.zeros(len(ea) - 1))
            card = y[ch, combine['signal']][0]
            pos = per > 0
            check[ch] = dict(sum_samples=float(np.sum(per)), card_template=float(card.sum()),
                             max_abs_bin_diff=float(np.max(np.abs(per - card))),
                             nonpositive_bins_floored_in_card=int((~pos).sum()),
                             max_abs_bin_diff_positive_bins=float(np.max(np.abs(per - card)[pos])) if pos.any() else 0.)
        by_scheme = {}
        for s in c.values():
            for ch, v in s['per_channel'].items():
                by_scheme.setdefault(str(s['scheme']), {}).setdefault(ch, 0.)
                by_scheme[str(s['scheme'])][ch] += v['total']
        comp[arm] = dict(samples=c, by_source_scheme=by_scheme, check_vs_card=check,
                         stitching=(d['template_policy'] or {}).get('routeb_stitching'))
    shapes = {}
    for ch in channels:
        for p in classes:
            na, nb = ya[ch, p][0], yb[ch, p][0]
            sa, sb = na.sum(), nb.sum()
            shapes[f'{ch}|{p}'] = dict(A=(na / sa).tolist() if sa > 0 else None,
                                       B=(nb / sb).tolist() if sb > 0 else None)
    return dict(channels=channels, classes=classes, edges=ea, yields=yields, composition=comp, shapes=shapes)


def render(res, outdir, label):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tag = f'{label} | A vs B offline alternatives | agent-made, NOT validated'
    chs, cls, edges = res['channels'], res['classes'], np.asarray(res['edges'])
    fig, axes = plt.subplots(1, len(chs), figsize=(3 * len(chs), 3.5), sharey=False)
    for ax, ch in zip(np.atleast_1d(axes), chs):
        x = np.arange(len(cls))
        for off, arm in ((-.2, 'A'), (.2, 'B')):
            ax.bar(x + off, [res['yields'][f'{ch}|{p}'][arm] for p in cls], .4,
                   yerr=[res['yields'][f'{ch}|{p}'][arm + '_stat'] for p in cls], label=arm)
        ax.set_xticks(x, cls, rotation=60, fontsize=6); ax.set_yscale('log'); ax.set_title(ch, fontsize=7)
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.suptitle(tag, fontsize=7); fig.tight_layout(); fig.savefig(outdir / 'yields.png', dpi=110); plt.close(fig)
    for ch in chs:
        fig, axes = plt.subplots(2, len(cls), figsize=(2.6 * len(cls), 4), sharex=True,
                                 gridspec_kw={'height_ratios': [3, 1]})
        for j, p in enumerate(cls):
            s = res['shapes'][f'{ch}|{p}']
            for arm in ('A', 'B'):
                if s[arm] is not None:
                    axes[0, j].stairs(s[arm], edges, label=arm)
            if s['A'] is not None and s['B'] is not None:
                a_, b_ = np.asarray(s['A']), np.asarray(s['B'])
                with np.errstate(divide='ignore', invalid='ignore'):
                    axes[1, j].stairs(np.where(a_ > 0, b_ / a_, np.nan), edges)
            axes[1, j].axhline(1, color='k', lw=.6); axes[1, j].set_ylim(.5, 1.5)
            axes[0, j].set_title(p, fontsize=7)
        axes[0, 0].legend(fontsize=6); axes[1, 0].set_ylabel('B/A', fontsize=7)
        fig.suptitle(f'{tag} | {ch} normalized shapes', fontsize=7); fig.tight_layout()
        fig.savefig(outdir / f'shapes_{ch}.png', dpi=110); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('-w', '--workflow', required=True)
    p.add_argument('--era', required=True)
    p.add_argument('--scored_A', required=True)
    p.add_argument('--scored_B', required=True)
    p.add_argument('--card_policy', help='same card policy both arms were built with')
    p.add_argument('--label', default='')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    if Path(a.output).exists():
        p.error(f'Refusing to overwrite {a.output}')
    from analysis.filesets.utils import get_dataset_config
    from analysis.stitching.hplusc_routeb import RouteBConfig
    from analysis.workflows.config import WorkflowConfigBuilder
    from scripts.combine.build_cards_from_templates import load_lumi
    from scripts.combine.template_prescriptions import load_card_policy
    cfg = load_card_policy(WorkflowConfigBuilder(a.workflow).build_workflow_config(), a.card_policy)
    routeb = RouteBConfig.from_workflow(a.workflow)
    A, B = read_arm(a.scored_A, 'A', a.era), read_arm(a.scored_B, 'B', a.era)
    res = compare(A, B, cfg, a.era, routeb, get_dataset_config(a.era), load_lumi(a.era))
    res['diagnostic_model'] = A['diagnostic']
    inputs = {}
    for arm, d in (('A', a.scored_A), ('B', a.scored_B)):
        for f in ('scored.coffea', 'scoring_policy.json', 'cards/templates.root'):
            inputs[f'{arm}:{f}'] = dict(path=str(Path(d, f).resolve()), sha256=sha256(Path(d, f)))
    run_and_write(res, a.output, a.label or a.era, inputs)


def run_and_write(res, output, label, inputs):
    out = new_dir(output)
    res['status'] = 'DIAGNOSTIC comparison of two offline signal arms; agent-made; not a physics validation'
    if res.get('diagnostic_model'):
        res['status'] += '; DIAGNOSTIC MODELS (software check only)'
    write_json(out / 'compare_arms.json', res)
    render(res, out, label)
    return output_manifest(out, inputs, dict(tool='scripts/combine/compare_arms.py', tool_sha256=sha256(__file__),
                                             cernbox=cernbox(out)))


if __name__ == '__main__':
    main()

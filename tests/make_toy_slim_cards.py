#!/usr/bin/env python3
"""Write SYNTHETIC per-era toy cards in the exact slim card format.

Uses the repository's own writer (scripts/combine/make_combine_inputs.py:
write_root, write_data_obs, write_datacard) so the toy cards exercise the same
datacard/ROOT layout that slim_templates.write_cards produces: SR_hplusc plus five
CRs, six processes, free tt rateParam, no theory/lumi on tt, top_pt, autoMCStats,
CMS_*_<year> names, a vjets negrw row, a tt_hdamp alternative row and, for arm A,
xsec_hplusc_3FS_4FS varying the signal only. Numbers are invented and
deterministic (seeded); they are NOT analysis templates. Toy v2: distinct
nuisance shapes (v1 gave pileup/JES/muon-ID the same shift: degenerate).

  python3 tests/make_toy_slim_cards.py --arm A --output /tmp/.../toy_A [--eras ...] [--seed 7]
Run from the repository root (needs the coffea container for its imports).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts' / 'combine'))

CLASSES = ['hplusc', 'higgsbkg', 'tt', 'st', 'diboson', 'vjets']
CHANNELS = {'SR_hplusc': 'hplusc', 'CR_higgsbkg': 'higgsbkg', 'CR_tt': 'tt', 'CR_st': 'st',
            'CR_diboson': 'diboson', 'CR_vjets': 'vjets'}
ERAS = ['2022preEE', '2022postEE', '2023preBPix', '2023postBPix']
NBINS = 6
SCALE = 100.0     # background events per process in its own CR
FS_SHAPE = 'xsec_hplusc_3FS_4FS'


def combine_block(year, arm):
    yy = year[:4]
    shapes = [f'CMS_pileup_{yy}', 'ps_isr', 'scalevar_muR', 'top_pt', f'CMS_eff_m_id_{yy}']
    if arm == 'A':
        shapes.append(FS_SHAPE)
    return dict(
        signal='hplusc', classes=CLASSES, channels=dict(CHANNELS), shape_systematics=shapes,
        no_scalevar=[], no_theory=['tt'], rate_params=['tt'], autoMCStats=10,
        lnN={'lumi_13p6TeV': {p: 1.014 for p in CLASSES if p != 'tt'},
             'xsec_st': {'st': '0.9873/1.0167'}, 'xsec_vjets': {'vjets': 1.027},
             'BR_HtoWW': {'hplusc': 1.01, 'higgsbkg': 1.01}},
        negrw_uncertainty=True, negrw_shape_name='CMS_negrw_vjets',
        alternative_samples={'tt_hdamp': {'process': 'tt', 'nominal_samples': ['TTto2L2Nu'],
                                          'samples': {'Up': ['TTto2L2Nu_Hdamp418'],
                                                      'Down': ['TTto2L2Nu_Hdamp158']}}},
    )


def make_hists(combine, rng, era_index):
    edges = np.linspace(0.0, 1.0, NBINS + 1)
    x = 0.5 * (edges[1:] + edges[:-1])
    obj = [f'CMS_scale_j_{combine["shape_systematics"][0][-4:]}']
    variations = ['nominal'] + [s + d for s in combine['shape_systematics'] + ['CMS_negrw_vjets', 'tt_hdamp'] + obj
                                for d in ('Up', 'Down')]
    hists = {}
    for ch, own in CHANNELS.items():
        hists[ch] = {}
        for p in CLASSES:
            if p == 'hplusc':
                base = (8.0 if own == 'hplusc' else 0.4) * (0.5 + x)
            else:
                base = SCALE * (1.0 if own == p else 0.08) * (1.5 - x)
            base = base * (1 + 0.05 * era_index) * rng.uniform(0.9, 1.1, NBINS)
            w2 = base * 0.02          # sumw2 of weighted MC, n_eff ~ 50 per bin
            rec = {'nominal': (base, w2)}
            for v in variations[1:]:
                name, side = (v[:-2], +1) if v.endswith('Up') else (v[:-4], -1)
                shift = 0.0
                # distinct, non-degenerate shapes per nuisance (identical shapes made the
                # likelihood ill-conditioned in an earlier toy version)
                k = CLASSES.index(p)
                if name.startswith('CMS_pileup'):
                    shift = 0.02 * side * (x - 0.3)
                elif name.startswith('CMS_eff'):
                    shift = 0.015 * side * (1.0 + 0.2 * k)
                elif name.startswith('CMS_scale_j'):
                    shift = 0.03 * side * ((x - 0.5) ** 2 - 0.08) * (1 + 0.3 * (k % 3))
                elif name in ('ps_isr', 'scalevar_muR') and p != 'tt':
                    shift = 0.04 * side * (x - 0.5)   # shape-only around the mean bin
                elif name == 'top_pt' and p == 'tt':
                    shift = 0.03 * side * (x - 0.2)
                elif name == FS_SHAPE and p == 'hplusc':
                    shift = 0.10 * side * (x - 0.4)
                elif name == 'CMS_negrw_vjets' and p == 'vjets':
                    shift = 0.01 * side
                elif name == 'tt_hdamp' and p == 'tt':
                    shift = 0.03 * side * (0.6 - x)
                vals = base * (1 + shift)
                if name in ('ps_isr', 'scalevar_muR') and p in ('higgsbkg', 'st', 'diboson', 'vjets'):
                    vals = vals * base.sum() / vals.sum()   # shape-only per the card policy
                rec[v] = (vals, w2 * (1 + shift) ** 2)
            hists[ch][p] = rec
    return hists, variations, obj, edges


def write_era(dest, era, arm, era_index, seed):
    from make_combine_inputs import write_root, write_data_obs, write_datacard
    rng = np.random.default_rng(seed + era_index)
    combine = combine_block(era, arm)
    hists, variations, obj, edges = make_hists(combine, rng, era_index)
    dest.mkdir(parents=True)
    root, card = dest / 'templates.root', dest / 'datacard.txt'
    write_root(root, hists, list(CHANNELS), CLASSES, [(v, '') for v in variations], edges)
    write_data_obs(root, hists, list(CHANNELS), [p for p in CLASSES if p != 'hplusc'], edges)
    write_datacard(card, root.name, combine, hists, edges, obj)
    (dest / 'template_policy.json').write_text(json.dumps(dict(
        signal_arm=arm, diagnostic_model=True, source_mode='synthetic_toy',
        note='SYNTHETIC toy templates for software tests; not analysis inputs', seed=seed), indent=2) + '\n')
    return card


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--arm', choices=['A', 'B'], required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--eras', default=','.join(ERAS))
    p.add_argument('--seed', type=int, default=7)
    a = p.parse_args(argv)
    out = Path(a.output)
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite {out}')
    for i, era in enumerate(a.eras.split(',')):
        print(write_era(out / era, era, a.arm, i, a.seed))
    return 0


if __name__ == '__main__':
    sys.exit(main())

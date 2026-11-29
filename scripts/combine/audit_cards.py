#!/usr/bin/env python3
"""Audit slim datacards and their ROOT templates before any fit.

  python3 audit_cards.py --arm B --card 2022preEE=.../cards/datacard.txt [--card ...] \
      [--policy scripts/combine/prescriptions/legacy_slim_nocjet_v1.yaml] \
      [--compare 2022preEE=<other card of the same era>] [--plots] --output NEWDIR

Every check is reported as pass / fail / warn / not_checked with its detail in
audit.json (NEW directory); exit code 1 if any check fails. Checks per card:
  structure      datacard parses; one signal process; columns consistent
  nominal        every (bin, process) nominal template exists, finite, >= 0;
                 card rate == template integral (nominal parity card <-> ROOT)
  sumw2          variances finite, >= 0, and > 0 wherever the value is > 0; n_eff
  data_obs       present per bin and equal to the sum of background nominals
                 (background-only Asimov, blind)
  shapes         for every applied shape row: Up/Down exist, finite, >= 0;
                 Up/Down/nominal integral ratios; dead (Up==Down==nominal) rows;
                 unapplied cells whose Up/Down differ from nominal
  policy         free unconstrained tt rateParam on every tt column; no scalevar/ps
                 on tt; no lumi on tt; top_pt shape on tt; arm A has
                 xsec_hplusc_3FS_4FS on hplusc only, arm B none; with --policy:
                 shape_only_systematics are rate-neutral for their listed processes
                 and the hDamp alternative row applies only to its process
  autoMCStats    a line for every bin
  year_names     nuisance names carrying a year (20NN) match the card's era year
  migrations     net per-channel yield change of object-shift Up/Down templates
                 (template level). Event-level migrations are NOT checked here:
                 they need per-event shifted scores (reported as not_checked)
  compare        with --compare: nominal values, variances and rates identical
                 between the two cards for the same era (variant parity)
  cross_era      nuisance sets consistent across the given eras (warn)
  root_readability  every ROOT key opened with PyROOT, as Combine does (cmsenv);
                 not_checked without PyROOT unless --root_check require
With --plots: per shape nuisance, Up/nominal and Down/nominal ratio panels.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference_common import (  # noqa: E402
    InferenceError, SHAPE_TYPES, check_free_rate_param, check_label, new_dir, parse_datacard,
    sha256, write_json,
)

FS_SHAPE = 'xsec_hplusc_3FS_4FS'
THEORY_PREFIX = ('scalevar', 'ps_')
RTOL = 1e-5
RATE_ABS_TOL = 5.0001e-5   # card rates are written with 4 decimals


class Report:
    def __init__(self):
        self.checks = []

    def add(self, cid, status, detail=None, era=None):
        assert status in ('pass', 'fail', 'warn', 'not_checked')
        self.checks.append(dict(id=cid, status=status, era=era, detail=detail))

    def ok(self):
        return not any(c['status'] == 'fail' for c in self.checks)

    def counts(self):
        out = {}
        for c in self.checks:
            out[c['status']] = out.get(c['status'], 0) + 1
        return out


def era_year(era):
    m = re.match(r'^y?(20\d\d)', era)
    return m.group(1) if m else None


def _expand(pattern, b, p, s=None):
    out = pattern.replace('$CHANNEL', b).replace('$PROCESS', p)
    if s is not None:
        out = out.replace('$SYSTEMATIC', s)
    return out


class Templates:
    """uproot access to a card's shapes, keyed by (bin, process[, syst])."""

    def __init__(self, dc):
        import uproot
        self.dc = dc
        self.rules = {}
        for b, p, f, nom, syst in dc.shape_files():
            self.rules[(b, p)] = (f, nom, syst)
        self.files = {}
        self.uproot = uproot

    def _rule(self, b, p):
        for key in ((b, p), (b, '*'), ('*', p), ('*', '*')):
            if key in self.rules:
                return self.rules[key]
        raise KeyError(f'no shapes rule for {b}/{p}')

    def _file(self, path):
        if path not in self.files:
            self.files[path] = self.uproot.open(path)
        return self.files[path]

    def get(self, b, p, syst=None):
        f, nom, sp = self._rule(b, p)
        name = _expand(nom, b, p) if syst is None else _expand(sp, b, p, syst)
        fh = self._file(f)
        if name not in fh:
            return None
        h = fh[name]
        return np.asarray(h.values(), dtype=float), np.asarray(h.variances(), dtype=float)

    def close(self):
        for fh in self.files.values():
            fh.close()


def audit_card(era, dc, arm, policy, rep, plots_dir=None):
    cols = list(zip(dc.col_bins, dc.col_procs, dc.rates))
    sig = dc.signal_processes
    rep.add('structure', 'pass' if len(sig) == 1 else 'fail',
            dict(bins=dc.bins, processes=dc.processes, signal=sig, n_systematics=len(dc.systs)), era)
    T = Templates(dc)
    numbers = dict(columns={}, shapes={}, migrations={}, effective={})
    try:
        # nominal + sumw2
        nom = {}
        bad_nom, bad_rate, bad_w2, zero_cols = [], [], [], []
        max_rate_rel = 0.0
        for b, p, rate in cols:
            h = T.get(b, p)
            if h is None:
                bad_nom.append(f'{b}/{p}: missing')
                continue
            v, w2 = h
            nom[(b, p)] = h
            if not (np.all(np.isfinite(v)) and np.all(np.isfinite(w2))):
                bad_nom.append(f'{b}/{p}: nonfinite')
                continue
            if np.any(v < 0):
                bad_nom.append(f'{b}/{p}: negative bins {np.flatnonzero(v < 0).tolist()}')
            s = float(v.sum())
            # the writer prints rates with '%.4f'; Combine rescales templates to the card rate
            if not math.isclose(s, rate, rel_tol=1e-6, abs_tol=RATE_ABS_TOL):
                bad_rate.append(f'{b}/{p}: card {rate} vs ROOT {s}')
            elif s > 0:
                max_rate_rel = max(max_rate_rel, abs(rate - s) / s)
            if np.any(w2 < 0) or np.any((v > 0) & (w2 <= 0)):
                bad_w2.append(f'{b}/{p}')
            if s <= 0:
                zero_cols.append(f'{b}/{p}')
            neff = s * s / w2.sum() if w2.sum() > 0 else 0.0
            numbers['columns'][f'{b}/{p}'] = dict(rate=s, n_eff=neff, nbins=len(v),
                                                  empty_bins=int(np.sum(v <= 0)))
        rep.add('nominal_templates', 'fail' if bad_nom else 'pass', bad_nom or None, era)
        rep.add('nominal_parity_card_root', 'fail' if bad_rate else 'pass',
                bad_rate or dict(max_relative_rounding=max_rate_rel, abs_tol=RATE_ABS_TOL), era)
        rep.add('sumw2', 'fail' if bad_w2 else 'pass', bad_w2 or 'variances present wherever value > 0', era)
        rep.add('zero_yield_columns', 'warn' if zero_cols else 'pass', zero_cols or None, era)
        # data_obs = background Asimov
        bad_obs = []
        for b in dc.bins:
            h = T.get(b, 'data_obs')
            if h is None:
                bad_obs.append(f'{b}: data_obs missing')
                continue
            bkg = sum(nom[(bb, p)][0] for bb, p, _ in cols if bb == b and p not in sig and (bb, p) in nom)
            if not np.allclose(h[0], bkg, rtol=1e-6, atol=1e-9):
                bad_obs.append(f'{b}: data_obs != sum of backgrounds (max diff {float(np.max(np.abs(h[0]-bkg)))})')
        rep.add('data_obs_is_background_asimov', 'fail' if bad_obs else 'pass', bad_obs or None, era)
        bad_line = []
        for b, o in zip(dc.obs_bins, dc.observation):
            h = T.get(b, 'data_obs')
            if float(o) != -1 and (h is None or not math.isclose(float(o), float(h[0].sum()), rel_tol=1e-6)):
                bad_line.append(f'{b}: observation {o} vs data_obs integral')
        rep.add('observation_line', 'fail' if bad_line else 'pass',
                bad_line or dict(observation=dc.observation), era)
        # shapes
        bad_shape, dead, leaked = [], [], []
        for name, (typ, cells, _) in dc.systs.items():
            if typ not in SHAPE_TYPES:
                continue
            ratios = {}
            for (b, p, _), c in zip(cols, cells):
                if (b, p) not in nom:
                    continue
                up, dn = T.get(b, p, name + 'Up'), T.get(b, p, name + 'Down')
                applied = c not in ('-', '0', '0.0')
                if not applied:
                    if up is not None and dn is not None and (
                            not np.array_equal(up[0], nom[(b, p)][0]) or not np.array_equal(dn[0], nom[(b, p)][0])):
                        leaked.append(f'{name} {b}/{p}')
                    continue
                if up is None or dn is None:
                    bad_shape.append(f'{name} {b}/{p}: Up/Down missing')
                    continue
                for side, h in (('Up', up), ('Down', dn)):
                    if not (np.all(np.isfinite(h[0])) and np.all(np.isfinite(h[1]))):
                        bad_shape.append(f'{name}{side} {b}/{p}: nonfinite')
                    elif np.any(h[0] < 0):
                        bad_shape.append(f'{name}{side} {b}/{p}: negative bins')
                n0 = nom[(b, p)][0]
                s0 = n0.sum()
                if np.array_equal(up[0], n0) and np.array_equal(dn[0], n0):
                    dead.append(f'{name} {b}/{p}')
                else:
                    numbers['effective'].setdefault(name, []).append([b, p])
                with np.errstate(divide='ignore', invalid='ignore'):
                    rb_u = np.where(n0 > 0, up[0] / n0, np.nan)
                    rb_d = np.where(n0 > 0, dn[0] / n0, np.nan)
                ratios[f'{b}/{p}'] = dict(
                    up_over_nom=float(up[0].sum() / s0) if s0 > 0 else None,
                    down_over_nom=float(dn[0].sum() / s0) if s0 > 0 else None,
                    max_abs_bin_dev=float(np.nanmax(np.abs(np.concatenate([rb_u, rb_d]) - 1)))
                    if np.any(n0 > 0) else None)
            numbers['shapes'][name] = ratios
            if plots_dir is not None and ratios:
                plot_ratios(plots_dir, era, name, cols, cells, T, nom)
        rep.add('shape_templates', 'fail' if bad_shape else 'pass', bad_shape or None, era)
        rep.add('dead_shape_cells', 'warn' if dead else 'pass', dead or None, era)
        rep.add('unapplied_cells_with_variation', 'warn' if leaked else 'pass', leaked or None, era)
        policy_checks(era, dc, arm, policy, numbers, rep)
        # autoMCStats
        missing = [b for b in dc.bins if b not in dc.automc and '*' not in dc.automc]
        rep.add('autoMCStats', 'fail' if missing else 'pass',
                dict(missing=missing, lines={b: v[0] for b, v in dc.automc.items()}), era)
        # year names
        y = era_year(era)
        if y is None:
            rep.add('year_names', 'not_checked', f'era label {era!r} carries no year', era)
        else:
            wrong = sorted(n for n in dc.systs if re.search(r'20\d\d', n) and y not in re.findall(r'20\d\d', n))
            rep.add('year_names', 'fail' if wrong else 'pass', wrong or f'all year-tagged names use {y}', era)
        # migrations (template level)
        obj = [n for n, (t, c, _) in dc.systs.items() if t in SHAPE_TYPES and all(x not in ('-',) for x in c)]
        for name in obj:
            mig = {}
            for p in dc.processes:
                tot0 = sum(nom[(b, p)][0].sum() for b in dc.bins if (b, p) in nom)
                per = {}
                for b in dc.bins:
                    if (b, p) not in nom:
                        continue
                    up, dn = T.get(b, p, name + 'Up'), T.get(b, p, name + 'Down')
                    if up is None or dn is None:
                        continue
                    per[b] = dict(nominal=float(nom[(b, p)][0].sum()), up=float(up[0].sum()),
                                  down=float(dn[0].sum()))
                mig[p] = dict(total_nominal=float(tot0), channels=per)
            numbers['migrations'][name] = mig
        rep.add('migrations_template_level', 'pass' if obj else 'not_checked',
                f'net channel yields for {len(obj)} all-process shape rows in audit numbers' if obj
                else 'no all-process shape rows', era)
        rep.add('migrations_event_level', 'not_checked',
                'requires per-event shifted scores from scored.coffea; not read by this tool', era)
    finally:
        T.close()
    return numbers


def policy_checks(era, dc, arm, policy, numbers, rep):
    cols = list(zip(dc.col_bins, dc.col_procs))
    try:
        rp = check_free_rate_param(dc, 'tt')
        rng = [r[4] for r in dc.rate_params if r[2] == 'tt']
        rep.add('tt_free_rateParam', 'pass', dict(names=rp, ranges=rng), era)
    except InferenceError as e:
        rep.add('tt_free_rateParam', 'fail', str(e), era)
    theory_tt = [n for n, (t, c, _) in dc.systs.items() if n.startswith(THEORY_PREFIX)
                 and any(p == 'tt' and x not in ('-', '0') for (b, p), x in zip(cols, c))]
    rep.add('tt_no_theory', 'fail' if theory_tt else 'pass', theory_tt or None, era)
    lumi_tt = [n for n, (t, c, _) in dc.systs.items() if n.lower().startswith('lumi')
               and any(p == 'tt' and x not in ('-', '0') for (b, p), x in zip(cols, c))]
    rep.add('tt_no_lumi', 'fail' if lumi_tt else 'pass', lumi_tt or None, era)
    eff = {n: {p for _, p in v} for n, v in numbers['effective'].items()}
    if 'top_pt' in dc.systs:
        rep.add('top_pt_on_tt', 'pass' if 'tt' in eff.get('top_pt', set()) else 'fail',
                dict(varied_processes=sorted(eff.get('top_pt', set()))), era)
    else:
        rep.add('top_pt_on_tt', 'fail', 'top_pt row missing', era)
    if arm == 'A':
        if FS_SHAPE not in dc.systs:
            rep.add('arm_fs_shape', 'fail', f'arm A lacks {FS_SHAPE}', era)
        else:
            procs = eff.get(FS_SHAPE, set())
            rep.add('arm_fs_shape', 'pass' if procs and procs <= set(dc.signal_processes) else 'fail',
                    dict(varied_processes=sorted(procs), rule='varies the signal only'), era)
    else:
        rep.add('arm_fs_shape', 'fail' if FS_SHAPE in dc.systs else 'pass',
                f'arm B must not carry {FS_SHAPE}', era)
    if policy is None:
        rep.add('policy_shape_only', 'not_checked', 'no --policy given', era)
        rep.add('policy_alternatives', 'not_checked', 'no --policy given', era)
        return
    bad, info = [], {}
    for name, procs in (policy.get('shape_only_systematics') or {}).items():
        if name not in dc.systs:
            bad.append(f'{name}: row missing')
            continue
        for key, r in numbers['shapes'].get(name, {}).items():
            p = key.split('/', 1)[1]
            if r['up_over_nom'] is None:
                continue
            if p in procs:
                if not (math.isclose(r['up_over_nom'], 1, rel_tol=1e-4) and
                        math.isclose(r['down_over_nom'], 1, rel_tol=1e-4)):
                    bad.append(f'{name} {key}: shape-only but rate ratio {r["up_over_nom"]:.5f}/{r["down_over_nom"]:.5f}')
            else:
                info[f'{name} {key}'] = [r['up_over_nom'], r['down_over_nom']]
    rep.add('policy_shape_only', 'fail' if bad else 'pass',
            dict(violations=bad or None, rate_and_shape_cells=info), era)
    bad = []
    for name, spec in (policy.get('alternative_samples') or {}).items():
        if name not in dc.systs:
            bad.append(f'{name}: row missing')
            continue
        procs = {p for _, p in dc.applies(name)} | eff.get(name, set())
        if procs != {spec['process']}:
            bad.append(f'{name}: applies to {sorted(procs)}, expected {spec["process"]}')
    rep.add('policy_alternatives', 'fail' if bad else 'pass', bad or None, era)


def plot_ratios(plots_dir, era, name, cols, cells, T, nom):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    applied = [(b, p) for (b, p, _), c in zip(cols, cells) if c not in ('-', '0') and (b, p) in nom]
    n = len(applied)
    ncol = min(6, n)
    nrow = int(math.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.0 * nrow), squeeze=False, sharey=True)
    for ax, (b, p) in zip(axes.flat, applied):
        n0 = nom[(b, p)][0]
        up, dn = T.get(b, p, name + 'Up')[0], T.get(b, p, name + 'Down')[0]
        x = np.arange(len(n0) + 1)
        with np.errstate(divide='ignore', invalid='ignore'):
            ax.stairs(np.where(n0 > 0, up / n0, np.nan), x, color='#3a78d6', lw=1.2, label='Up/nom')
            ax.stairs(np.where(n0 > 0, dn / n0, np.nan), x, color='#e36c5d', lw=1.2, label='Down/nom')
        ax.axhline(1, color='black', lw=0.6)
        ax.set_title(f'{b}/{p}', fontsize=7)
        ax.tick_params(labelsize=6)
    for ax in list(axes.flat)[n:]:
        ax.axis('off')
    axes.flat[0].legend(fontsize=6, frameon=False)
    fig.suptitle(f'{era}: {name}', fontsize=9)
    fig.tight_layout()
    d = plots_dir / era
    d.mkdir(exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(d / f'{name}.{ext}', dpi=120)
    plt.close(fig)


def root_readability(paths):
    """Open every key with PyROOT (what Combine uses). None if PyROOT is unavailable.

    Needed because uproot can read objects that ROOT fails to decompress
    (seen on toy files written by uproot 4.3.7: 'R__unzip_header: error in header')."""
    try:
        import ROOT  # noqa
    except ImportError:
        return None
    ROOT.gErrorIgnoreLevel = ROOT.kFatal
    bad = {}
    for path in sorted(set(paths)):
        f = ROOT.TFile.Open(str(path))
        if not f or f.IsZombie():
            bad[str(path)] = ['<file unreadable>']
            continue
        names = [k.GetName() for k in f.GetListOfKeys() if not k.ReadObj()]
        if names:
            bad[str(path)] = names
        f.Close()
    return bad


def compare_cards(era, a, b, rep):
    diffs = []
    if (a.col_bins, a.col_procs) != (b.col_bins, b.col_procs):
        rep.add('compare_nominal_parity', 'fail', 'different columns', era)
        return
    for (bn, p, r1), r2 in zip(zip(a.col_bins, a.col_procs, a.rates), b.rates):
        if not math.isclose(r1, r2, rel_tol=1e-6, abs_tol=RATE_ABS_TOL):
            diffs.append(f'rate {bn}/{p}: {r1} vs {r2}')
    Ta, Tb = Templates(a), Templates(b)
    try:
        for bn, p in zip(a.col_bins, a.col_procs):
            ha, hb = Ta.get(bn, p), Tb.get(bn, p)
            if ha is None or hb is None:
                diffs.append(f'{bn}/{p}: missing in one card')
                continue
            if not np.allclose(ha[0], hb[0], rtol=RTOL, atol=0):
                diffs.append(f'{bn}/{p}: nominal values differ')
            if not np.allclose(ha[1], hb[1], rtol=RTOL, atol=0):
                diffs.append(f'{bn}/{p}: nominal sumw2 differ')
    finally:
        Ta.close()
        Tb.close()
    only_a = sorted(set(a.systs) - set(b.systs))
    only_b = sorted(set(b.systs) - set(a.systs))
    rep.add('compare_nominal_parity', 'fail' if diffs else 'pass', diffs or None, era)
    rep.add('compare_systematics_sets', 'pass' if not (only_a or only_b) else 'warn',
            dict(only_in_card=only_a, only_in_compare=only_b), era)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--card', action='append', required=True, metavar='ERA=DATACARD')
    p.add_argument('--arm', choices=['A', 'B'], required=True)
    p.add_argument('--policy', help='card policy yaml (shape_only_systematics, alternative_samples)')
    p.add_argument('--compare', action='append', metavar='ERA=DATACARD')
    p.add_argument('--plots', action='store_true')
    p.add_argument('--root_check', choices=['auto', 'require', 'off'], default='auto',
                   help='read every template key with PyROOT (auto: if importable; require: fail without ROOT)')
    p.add_argument('--output', required=True, help='NEW directory')
    a = p.parse_args(argv)

    def pairs(vals):
        out = {}
        for v in vals or []:
            k, _, path = v.partition('=')
            check_label(k, 'era')
            if not path or k in out:
                p.error(f'bad or duplicate {v!r}')
            out[k] = Path(path).absolute()
        return out

    cards, comps = pairs(a.card), pairs(a.compare)
    if set(comps) - set(cards):
        p.error('--compare eras must also be given with --card')
    policy = None
    if a.policy:
        import yaml
        policy = yaml.safe_load(Path(a.policy).read_text())
    out = new_dir(a.output)
    plots = (out / 'plots') if a.plots else None
    if plots:
        plots.mkdir()
    rep = Report()
    numbers, parsed, inputs = {}, {}, {}
    for era, path in cards.items():
        try:
            dc = parse_datacard(path)
        except (ValueError, OSError) as e:
            rep.add('structure', 'fail', f'{type(e).__name__}: {e}', era)
            continue
        parsed[era] = dc
        inputs[era] = dict(card=str(path), card_sha256=sha256(path),
                           shapes={f: sha256(f) if Path(f).is_file() else None for _, _, f, _, _ in dc.shape_files()})
        if any(v is None for v in inputs[era]['shapes'].values()):
            rep.add('shape_files', 'fail', inputs[era]['shapes'], era)
            continue
        if a.root_check != 'off':
            bad = root_readability(inputs[era]['shapes'])
            if bad is None:
                rep.add('root_readability', 'fail' if a.root_check == 'require' else 'not_checked',
                        'PyROOT not importable (run in cmsenv for this check)', era)
            else:
                rep.add('root_readability', 'fail' if bad else 'pass',
                        bad or 'every key read by PyROOT', era)
        numbers[era] = audit_card(era, dc, a.arm, policy, rep, plots)
        if era in comps:
            other = parse_datacard(comps[era])
            inputs[era]['compare'] = dict(card=str(comps[era]), card_sha256=sha256(comps[era]))
            compare_cards(era, dc, other, rep)
    if len(parsed) > 1:
        sets = {e: set(d.systs) for e, d in parsed.items()}
        allnames = set().union(*sets.values())
        norm = {e: {re.sub(r'20\d\d', 'YYYY', n) for n in s} for e, s in sets.items()}
        common = set.intersection(*norm.values())
        odd = {e: sorted(s - common) for e, s in norm.items() if s - common}
        rep.add('cross_era_nuisances', 'warn' if odd else 'pass',
                dict(n_names=len(allnames), era_specific_after_year_normalization=odd or None))
    else:
        rep.add('cross_era_nuisances', 'not_checked', 'only one era given')
    if a.compare is None:
        rep.add('compare_nominal_parity', 'not_checked', 'no --compare given')
    write_json(out / 'audit.json', dict(ok=rep.ok(), counts=rep.counts(), arm=a.arm,
                                        policy=dict(path=str(Path(a.policy).absolute()), sha256=sha256(a.policy))
                                        if a.policy else None,
                                        inputs=inputs, checks=rep.checks,
                                        tools={Path(__file__).name: sha256(__file__)}))
    (out / 'audit_numbers.json').write_text(json.dumps(numbers, indent=1, sort_keys=True))
    for c in rep.checks:
        if c['status'] != 'pass':
            print(f'{c["status"]:11s} {c["era"] or "-":12s} {c["id"]}: {json.dumps(c["detail"])[:200]}')
    print(f'audit: {"OK" if rep.ok() else "FAILED"} {rep.counts()} -> {out/"audit.json"}')
    return 0 if rep.ok() else 1


if __name__ == '__main__':
    sys.exit(main())

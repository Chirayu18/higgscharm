#!/usr/bin/env python3
"""Blind expected limits for per-era slim cards (A or B arm), parameterized.

Run inside the Combine CMSSW environment (cmsenv). For every requested mode
(full, rate_only, stat_only) it derives a card variant per era with ABSOLUTE
shape paths, combines eras per group with combineCards.py, builds the workspace
and runs

  combine -M AsymptoticLimits WS -t -1 --run blind --expectSignal 0 -m MASS --rMin A --rMax B

i.e. expected limits from the background-only Asimov dataset; no observed
limit is ever computed. Modes (see inference_common.MODE_DOC):
  full       card unchanged
  rate_only  shape rows removed, lnN + autoMCStats + rateParams kept
  stat_only  all lnN/shape rows removed, autoMCStats + rateParams kept
The tt rateParam (free, unconstrained) is required in every card and is kept in
every mode. Nothing else is added, removed or correlated.

Outputs in the NEW --output directory: inputs.json (hashes), cards/<mode>/<era>/,
fits/<mode>/<group>/, commands.json (every argv, cwd, return code, log + sha256),
exit_codes.json, logs/, and summary.json ONLY if every check passed. On any
failure (nonzero return code, failure line in a log, missing/nonfinite/unordered
quantile, observed entry, limit at rMax, a limit that changes by more than
--stability_tol when rerun at rMax = 20 x q97.5, relative or missing shape path) it
writes failure.json, prints the reason and exits 2; no summary is written.

Usual use: every era's cards of one arm found under the output root, all three modes,
per era, per year (2022, 2023) and all eras combined:
  python3 scripts/combine/run_expected_limits.py -w hww_legacy_slim_ab --arm A --input_root $ROOT [--from_run]
  -> $ROOT/results_<arm>/ (results_run_<arm> with --from_run; _STALE if the cards are stale)
Explicit cards instead: --card ERA=DATACARD (repeat) --output NEW_DIR [--group NAME=ERA,ERA].
The Combine mass (-m) is only a label here (the cards have no mass dependence); it is 125.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference_common import (  # noqa: E402
    MODES, MODE_DOC, InferenceError, Receipts, check_absolute_shapes, check_free_rate_param,
    check_label, derive_card, environment_record, mass_token, new_dir, parse_datacard,
    read_limit_tree, require_combine_env, sha256, tool_hashes, validate_expected_limits, write_json,
)

FS_SHAPE = 'xsec_hplusc_3FS_4FS'


def parse_pairs(values, what):
    out = {}
    for v in values or []:
        if '=' not in v:
            raise ValueError(f'--{what} expects NAME=VALUE, got {v!r}')
        k, val = v.split('=', 1)
        check_label(k, what)
        if k in out:
            raise ValueError(f'Duplicate --{what} {k}')
        out[k] = val
    return out


def era_label(era):
    # combineCards bin prefixes must not start with a digit
    return era if era[0].isalpha() else 'y' + era


def check_input_card(era, path, arm, input_kind, free_rate, allow_stale=False):
    path = Path(path).absolute()
    if not path.is_file():
        raise InferenceError(f'{era}: card missing {path}')
    dc = parse_datacard(path)
    check_free_rate_param(dc, free_rate)
    if not dc.automc:
        raise InferenceError(f'{era}: no autoMCStats line')
    has_fs = FS_SHAPE in dc.systs
    if arm == 'A' and not has_fs:
        raise InferenceError(f'{era}: arm A card lacks the required {FS_SHAPE} shape row')
    if arm == 'B' and has_fs:
        raise InferenceError(f'{era}: arm B card carries {FS_SHAPE}')
    rec = dict(card=str(path), card_sha256=sha256(path), shapes={})
    for _, _, f, _, _ in dc.shape_files():
        if not Path(f).is_file():
            raise InferenceError(f'{era}: shape file missing {f}')
        rec['shapes'][f] = sha256(f)
    tp = path.parent / 'template_policy.json'
    sp = path.parent.parent / 'scoring_policy.json'
    for name, p in (('template_policy', tp), ('scoring_policy', sp)):
        if p.is_file():
            pol = json.loads(p.read_text())
            rec[name] = dict(path=str(p), sha256=sha256(p), signal_arm=pol.get('signal_arm'),
                             diagnostic_model=pol.get('diagnostic_model'), stale_model=pol.get('stale_model'))
            if input_kind == 'analysis' and pol.get('stale_model') and not allow_stale:
                raise InferenceError(f'{era}: {name} uses a stale model; retrain and rebuild before analysis fits')
            if pol.get('signal_arm') not in (None, arm):
                raise InferenceError(f'{era}: {name} signal_arm={pol.get("signal_arm")} != --arm {arm}')
    if input_kind == 'analysis':
        tpr = rec.get('template_policy')
        if not tpr or tpr['signal_arm'] != arm or tpr['diagnostic_model'] is not False:
            raise InferenceError(f'{era}: analysis cards need template_policy.json with signal_arm={arm} '
                                 'and diagnostic_model=false next to the card')
    return dc, rec


def stability_rerun(rc, a, ws, fd, name, tag, mtok, q):
    """Rerun at a smaller rMax and require the same quantiles.

    An ill-conditioned likelihood (e.g. degenerate nuisances) can give an
    AsymptoticLimits result that depends on the r range without any warning in
    the log; seen on toy cards at rMax 1e5 (toy v1: 2.489 vs 0.538 at rMax 54; well-conditioned
    toy v2: median 2.089 vs 0.583, while rMax 2..1e4 agree to 0.5 %)."""
    if a.stability_tol <= 0:
        return dict(checked=False, reason='--stability_tol 0')
    r2 = a.stability_rmax_factor * q['0.975']
    if not (a.r_min < r2 < a.r_max):
        r2 = 0.5 * (a.r_max + max(a.r_min, q['0.975']))
    n2 = name + '_stab'
    rc.run(f'stab_{tag}', ['combine', '-M', 'AsymptoticLimits', str(ws), '-t', '-1', '--run', 'blind',
                           '--expectSignal', '0', '-m', mtok, '--rMin', repr(a.r_min), '--rMax', repr(r2),
                           '-n', n2], cwd=fd, timeout=a.timeout)
    hits = sorted(fd.glob(f'higgsCombine{n2}.AsymptoticLimits.mH{mtok}*.root'))
    if len(hits) != 1:
        raise InferenceError(f'{tag}: stability rerun produced {hits}')
    q2 = validate_expected_limits(read_limit_tree(hits[0]), r2)
    dev = {k: abs(q[k] - q2[k]) / q2[k] for k in q}
    if max(dev.values()) > a.stability_tol:
        raise InferenceError(f'{tag}: limit depends on rMax ({a.r_max:g}: {q}; {r2:g}: {q2}); '
                             'ill-conditioned fit, not reported')
    return dict(checked=True, r_max=r2, quantiles=q2, max_relative_deviation=max(dev.values()),
                limit_file=str(hits[0]), limit_file_sha256=sha256(hits[0]))


def find_cards(workflow, arm, root, from_run):
    """(['ERA=datacard', ...], stale) for every era with make_combine_inputs.py cards of `arm`."""
    base = root / 'outputs' / (f'{workflow}__run_{arm}_merged' if from_run else f'{workflow}__train_merged')
    names = (['cards', 'cards_STALE'] if from_run else [f'cards_{arm}', f'cards_{arm}_STALE'])
    cards, stale = [], set()
    for era in sorted(d.name for d in base.iterdir() if d.is_dir()) if base.is_dir() else []:
        found = [n for n in names if (base / era / n / 'cards' / 'datacard.txt').is_file()]
        if len(found) > 1:
            raise SystemExit(f'{base / era}: both stale and current cards; remove one')
        if found:
            cards.append(f'{era}={base / era / found[0] / "cards" / "datacard.txt"}')
            stale.add(found[0].endswith('_STALE'))
    if not cards:
        raise SystemExit(f'No arm {arm} cards under {base}: run make_combine_inputs.py first')
    if len(stale) > 1:
        raise SystemExit('Some eras have stale-model cards and some current ones; do not combine them')
    return cards, stale.pop()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--card', action='append', metavar='ERA=DATACARD',
                   help='per-era datacard (repeat); default: found under --input_root')
    p.add_argument('-w', '--workflow', default='hww_legacy_slim_ab', help='workflow of the cards under --input_root')
    p.add_argument('--input_root', help='output root holding the make_combine_inputs.py cards of every era')
    p.add_argument('--from_run', action='store_true', help='use the RUN-mode cards under --input_root')
    p.add_argument('--arm', choices=['A', 'B'], required=True)
    p.add_argument('--input_kind', choices=['synthetic_toy', 'analysis'], default='analysis',
                   help='label carried into every output; analysis requires template_policy.json')
    p.add_argument('--allow_stale_model', action='store_true',
                   help='fit cards built with a STALE model (diagnostic only; outputs go to results_<arm>_STALE '
                        'and inputs.json records allow_stale_model)')
    p.add_argument('--modes', default='full,rate_only,stat_only', help=f'comma list from {MODES}')
    p.add_argument('--group', action='append', metavar='NAME=ERA,ERA',
                   help='extra era groups (e.g. y2022=2022preEE,2022postEE)')
    p.add_argument('--no_per_era', action='store_true', help='skip single-era fits')
    p.add_argument('--no_all', action='store_true', help='skip the all-era combination')
    p.add_argument('--r_min', type=float, default=0.0)
    p.add_argument('--r_max', type=float, default=1000.0,
                   help='upper r bound of every AsymptoticLimits call (default 1000). rMax=1e5 gave wrong, '
                   'rMax-dependent quantiles without any warning on well-conditioned synthetic toys '
                   '(stable from rMax 2 to 1e4); raise it only if q97.5 approaches it (that is refused)')
    p.add_argument('--free_rate_process', default='tt', help='process whose free rateParam must be present')
    p.add_argument('--stability_rmax_factor', type=float, default=20.0,
                   help='rerun every limit with rMax = factor x the 97.5%% quantile')
    p.add_argument('--stability_tol', type=float, default=0.01,
                   help='max relative quantile change between the two rMax values (0 disables, recorded)')
    p.add_argument('--output', help='NEW directory (default with --input_root: <root>/results_[run_]<arm>[_STALE])')
    p.add_argument('--timeout', type=float, default=7200, help='per-command timeout [s]')
    a = p.parse_args(argv)
    a.mass = 125.0  # Combine -m label only; the cards have no mass dependence
    if a.input_root and not a.card:
        a.card, stale = find_cards(a.workflow, a.arm, Path(a.input_root), a.from_run)
        if not a.group:
            a.group = [f'{g}={",".join(e)}' for g, e in (('y2022', ['2022preEE', '2022postEE']),
                                                        ('y2023', ['2023preBPix', '2023postBPix']))
                       if all(any(c.startswith(x + '=') for c in a.card) for x in e)]
        if not a.output:
            a.output = str(Path(a.input_root) / (('results_run_' if a.from_run else 'results_') + a.arm
                                                 + ('_STALE' if stale else '')))
    if not a.card or not a.output:
        p.error('give --input_root (cards found there), or --card ERA=DATACARD ... and --output')

    modes = [m.strip() for m in a.modes.split(',') if m.strip()]
    if not modes or any(m not in MODES for m in modes) or len(set(modes)) != len(modes):
        p.error(f'--modes must be a comma list from {MODES}')
    if not (a.r_max > a.r_min >= 0):
        p.error('need r_max > r_min >= 0')
    mtok = mass_token(a.mass)
    cards = parse_pairs(a.card, 'card')
    groups = {}
    if not a.no_per_era:
        groups.update({e: [e] for e in cards})
    for g, members in parse_pairs(a.group, 'group').items():
        eras = [m for m in members.split(',') if m]
        if not eras or any(e not in cards for e in eras) or len(set(eras)) != len(eras):
            p.error(f'group {g}: eras must be distinct and among --card')
        if g in groups:
            p.error(f'group name {g} clashes with an era')
        groups[g] = eras
    if not a.no_all and len(cards) > 1:
        if 'all' in groups:
            p.error('group name "all" is reserved')
        groups['all'] = list(cards)
    if not groups:
        p.error('nothing to fit')
    require_combine_env()
    out = new_dir(a.output)
    rc = Receipts(out)
    results, derived = {}, {}
    state = dict(stage='inputs')
    try:
        parsed, inputs = {}, {}
        for era, path in cards.items():
            parsed[era], inputs[era] = check_input_card(era, path, a.arm, a.input_kind, a.free_rate_process,
                                                        allow_stale=a.allow_stale_model)
        dups = {}
        for era, r in inputs.items():
            dups.setdefault(r['card_sha256'], []).append(era)
        if any(len(v) > 1 for v in dups.values()):
            raise InferenceError(f'identical cards given for several eras: {[v for v in dups.values() if len(v) > 1]}')
        write_json(out / 'inputs.json', dict(cards=inputs, groups=groups, arm=a.arm, input_kind=a.input_kind,
                                             allow_stale_model=a.allow_stale_model))
        for mode in modes:
            derived[mode] = {}
            for era in cards:
                d = out / 'cards' / mode / era
                d.mkdir(parents=True)
                derived[mode][era] = derive_card(parsed[era], mode, d / 'datacard.txt')
        for mode in modes:
            results[mode] = {}
            for g, eras in groups.items():
                state.update(stage='fit', mode=mode, group=g)
                fd = out / 'fits' / mode / g
                fd.mkdir(parents=True)
                tag = f'{mode}_{g}'
                comb = fd / 'combined.txt'
                rc.run(f'cards_{tag}', ['combineCards.py'] +
                       [f'{era_label(e)}={derived[mode][e]["card"]}' for e in eras],
                       cwd=fd, stdout_to=comb, timeout=a.timeout)
                cdc = parse_datacard(comb)
                check_absolute_shapes(cdc)
                rp = check_free_rate_param(cdc, a.free_rate_process)
                ws = fd / 'workspace.root'
                rc.run(f't2w_{tag}', ['text2workspace.py', str(comb), '-o', str(ws), '-m', mtok],
                       cwd=fd, timeout=a.timeout)
                name = f'_{a.arm}_{tag}'
                rc.run(f'limit_{tag}', ['combine', '-M', 'AsymptoticLimits', str(ws), '-t', '-1',
                                        '--run', 'blind', '--expectSignal', '0', '-m', mtok,
                                        '--rMin', repr(a.r_min), '--rMax', repr(a.r_max), '-n', name],
                       cwd=fd, timeout=a.timeout)
                hits = sorted(fd.glob(f'higgsCombine{name}.AsymptoticLimits.mH{mtok}*.root'))
                if len(hits) != 1:
                    raise InferenceError(f'{tag}: expected one AsymptoticLimits output, found {hits}')
                q = validate_expected_limits(read_limit_tree(hits[0]), a.r_max)
                stab = stability_rerun(rc, a, ws, fd, name, tag, mtok, q)
                results[mode][g] = dict(eras=eras, quantiles=q, median=q['0.5'], limit_file=str(hits[0]),
                                        limit_file_sha256=sha256(hits[0]), combined_card=str(comb),
                                        combined_card_sha256=sha256(comb), workspace=str(ws),
                                        workspace_sha256=sha256(ws), rate_params=rp,
                                        n_systematics=len(cdc.systs), stability=stab)
    except Exception as e:  # noqa: BLE001 - every failure is recorded and fatal
        write_json(out / 'failure.json', dict(
            validated=False, error=f'{type(e).__name__}: {e}', state=state,
            traceback=traceback.format_exc(),
            completed_before_failure_NOT_A_RESULT=results))
        print(f'run_expected_limits: FAILED ({type(e).__name__}: {e}); see {out/"failure.json"}', file=sys.stderr)
        return 2
    summary = dict(
        validated=True, validation_scope='software checks of the fit outputs only; '
        'physics validity depends on the input cards (agent-reported until reviewed)',
        input_kind=a.input_kind, arm=a.arm, mass=a.mass, mass_token=mtok,
        dataset='background-only Asimov (-t -1 --run blind --expectSignal 0); no observed limit',
        units='signal strength r relative to the signal normalization in the cards',
        r_range=[a.r_min, a.r_max], modes=modes, mode_semantics={m: MODE_DOC[m] for m in modes},
        free_rate_process=a.free_rate_process,
        rate_param_note='combineCards merges same-named rateParams: one free parameter shared by all eras of a group',
        groups=groups, results=results, derived_cards=derived,
        environment=environment_record(),
        tools=tool_hashes(__file__, Path(__file__).with_name('inference_common.py')),
    )
    write_json(out / 'summary.json', summary)
    for mode in modes:
        for g, r in results[mode].items():
            qs = ' '.join(f'{r["quantiles"][k]:.4g}' for k in r['quantiles'])
            print(f'{a.arm} {mode:9s} {g:12s} median {r["median"]:.4g}  [{qs}]')
    print(f'summary: {out/"summary.json"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())

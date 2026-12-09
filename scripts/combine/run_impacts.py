#!/usr/bin/env python3
"""Blind impacts, pulls/constraints and prefit/postfit shapes for a slim card.

Run inside the Combine CMSSW environment (cmsenv). Standard Combine procedure
only; no frozen-nuisance shortcut is used or offered:

  text2workspace.py CARD -o workspace.root -m MASS
  per Asimov signal strength X in --asimov_r (default 1,0), in asimov_rX/:
    combine -M FitDiagnostics WS -t -1 --expectSignal X -m MASS --rMin A --rMax B
            --saveShapes --saveWithUncertainties --saveNormalizations -n _asimov_rX
    combineTool.py -M Impacts -d WS -m MASS -t -1 --expectSignal X --rMin A --rMax B
            --robustFit 1 --doInitialFit
    combineTool.py -M Impacts ... --robustFit 1 --doFits [--parallel N]
    combineTool.py -M Impacts ... -o impacts.json
    plotImpacts.py -i impacts_ranked.json -o impacts_ranked     (prop_bin* removed)

The dataset is always the Asimov dataset (-t -1) built at r=X with nuisances
at their prefit values, so best-fit pulls are zero by construction and the
informative quantities are constraints (postfit/prefit uncertainty) and impacts.
No real data is fitted. --include_free_params adds --allPars (impacts also for
unconstrained parameters such as the free tt rateParam).

Checks (any failure -> failure.json, exit 2, no summary.json):
  every command return code 0 and no failure lines in its log;
  fit_s and fit_b status 0 and covQual 3 (unless --allow_cov_qual 2 is set:
  then covQual 2 'forced positive definite' is accepted and recorded);
  impacts.json: POI best fit and every parameter's (low, best, high) and
  impact finite; every lnN/shape nuisance in the card has an impact entry;
  best-fit r not at an r boundary.
autoMCStats: prop_bin* parameters are fitted and kept in impacts.json;
impacts_ranked.json and the plots exclude them (recorded in summary.json).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference_common import (  # noqa: E402
    SYST_TYPES, InferenceError, Receipts, check_absolute_shapes, check_free_rate_param,
    environment_record, mass_token, new_dir, parse_datacard, require_combine_env, sha256,
    tool_hashes, write_json,
)

MCSTAT_PREFIX = 'prop_bin'


def _finite(*v):
    return all(isinstance(x, (int, float)) and math.isfinite(x) for x in v)


def check_impacts(data, card_nuisances, r_range, poi='r', free_params=()):
    """Validate a combineTool impacts.json dict. Returns a compact record."""
    pois = {p['name']: p for p in data.get('POIs', [])}
    if poi not in pois:
        raise InferenceError(f'impacts.json has no POI {poi}')
    lo, best, hi = pois[poi]['fit']
    if not _finite(lo, best, hi) or not lo <= best <= hi:
        raise InferenceError(f'bad POI fit {pois[poi]["fit"]}')
    span = r_range[1] - r_range[0]
    if min(best - r_range[0], r_range[1] - best) < 1e-3 * span:
        raise InferenceError(f'best-fit {poi}={best} at the r boundary {r_range}')
    seen, bad = set(), []
    for par in data.get('params', []):
        n = par['name']
        if n in seen:
            raise InferenceError(f'duplicate parameter {n} in impacts.json')
        seen.add(n)
        vals = list(par.get(poi, [])) + list(par.get('fit', [])) + [par.get(f'impact_{poi}')]
        if len(vals) != 7 or not _finite(*vals):
            bad.append(n)
    if bad:
        raise InferenceError(f'nonfinite/missing impact entries: {bad[:10]}')
    missing = sorted(set(card_nuisances) - seen)
    if missing:
        raise InferenceError(f'card nuisances without impacts: {missing[:10]}')
    missing_free = sorted(set(free_params) - seen)
    if missing_free:
        raise InferenceError(f'free parameters requested but absent: {missing_free}')
    mc = sorted(n for n in seen if n.startswith(MCSTAT_PREFIX))
    return dict(poi_fit=[lo, best, hi], n_params=len(seen), n_mcstat=len(mc),
                n_ranked=len(seen) - len(mc))


def ranked_copy(data):
    out = dict(data)
    out['params'] = [p for p in data['params'] if not p['name'].startswith(MCSTAT_PREFIX)]
    return out


def read_fit_diagnostics(path, allow_cov_qual=3):
    """fit_s/fit_b status, covQual and per-parameter pulls/constraints (PyROOT)."""
    import ROOT  # noqa: available in cmsenv
    f = ROOT.TFile.Open(str(path))
    if not f or f.IsZombie():
        raise InferenceError(f'cannot open {path}')
    prefit = f.Get('nuisances_prefit')
    pre = {}
    if prefit:
        it = prefit.createIterator()
        v = it.Next()
        while v:
            pre[v.GetName()] = (v.getVal(), v.getError())
            v = it.Next()
    out = {}
    for fit in ('fit_s', 'fit_b'):
        r = f.Get(fit)
        if not r:
            raise InferenceError(f'{path}: {fit} missing (fit failed)')
        rec = dict(status=int(r.status()), covQual=int(r.covQual()), edm=float(r.edm()),
                   minNll=float(r.minNll()), params={})
        pars = r.floatParsFinal()
        for i in range(pars.getSize()):
            p = pars.at(i)
            n, val, err = p.GetName(), float(p.getVal()), float(p.getError())
            entry = dict(value=val, error=err)
            if n in pre and pre[n][1] > 0:
                p0, s0 = pre[n]
                entry.update(prefit_value=p0, prefit_error=s0, pull=(val - p0) / s0, constraint=err / s0)
            rec['params'][n] = entry
        out[fit] = rec
    f.Close()
    for fit, rec in out.items():
        if rec['status'] != 0:
            raise InferenceError(f'{path}: {fit} status {rec["status"]} (not converged)')
        if rec['covQual'] < allow_cov_qual:
            raise InferenceError(f'{path}: {fit} covQual {rec["covQual"]} < {allow_cov_qual}')
        bad = [n for n, e in rec['params'].items() if not _finite(e['value'], e['error'])]
        if bad:
            raise InferenceError(f'{path}: {fit} nonfinite parameters {bad[:5]}')
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--card', required=True, help='datacard with ABSOLUTE shape paths '
                   '(e.g. fits/full/<group>/combined.txt from run_expected_limits.py)')
    p.add_argument('--input_kind', choices=['synthetic_toy', 'analysis'], required=True)
    p.add_argument("--mass", type=float, default=125.0, help="Combine -m label only (cards have no mass dependence)")
    p.add_argument('--r_min', type=float, required=True)
    p.add_argument('--r_max', type=float, required=True)
    p.add_argument('--asimov_r', default='1,0', help='comma list of injected r for the Asimov dataset')
    p.add_argument('--free_rate_process', default='tt')
    p.add_argument('--include_free_params', action='store_true', help='pass --allPars (impacts of rateParams)')
    p.add_argument('--parallel', type=int, default=1)
    p.add_argument('--allow_cov_qual', type=int, choices=[2, 3], default=3)
    p.add_argument('--no_fit_diagnostics', action='store_true')
    p.add_argument('--output', required=True, help='NEW directory')
    p.add_argument('--timeout', type=float, default=14400)
    a = p.parse_args(argv)
    if not a.r_max > a.r_min:
        p.error('need r_max > r_min')
    try:
        asimov = [float(x) for x in a.asimov_r.split(',') if x.strip()]
    except ValueError:
        p.error('--asimov_r must be numbers')
    if not asimov or not all(a.r_min < x < a.r_max for x in asimov):
        p.error('every --asimov_r value must lie inside (r_min, r_max)')
    if a.parallel < 1:
        p.error('--parallel >= 1')
    mtok = mass_token(a.mass)
    card = Path(a.card).absolute()
    dc = parse_datacard(card)
    check_absolute_shapes(dc)
    rate_params = check_free_rate_param(dc, a.free_rate_process)
    nuis = sorted(n for n, (t, _, _) in dc.systs.items() if t in SYST_TYPES)
    require_combine_env()
    out = new_dir(a.output)
    rc = Receipts(out)
    results = {}
    try:
        ws = out / 'workspace.root'
        rc.run('t2w', ['text2workspace.py', str(card), '-o', str(ws), '-m', mtok], cwd=out, timeout=a.timeout)
        rng = ['--rMin', repr(a.r_min), '--rMax', repr(a.r_max)]
        for x in asimov:
            lab = f'r{x:g}'.replace('.', 'p').replace('-', 'm')
            d = out / f'asimov_{lab}'
            d.mkdir()
            res = dict(asimov_r=x, dir=str(d))
            asim = ['-t', '-1', '--expectSignal', repr(x)]
            if not a.no_fit_diagnostics:
                rc.run(f'fitdiag_{lab}', ['combine', '-M', 'FitDiagnostics', str(ws), *asim, '-m', mtok, *rng,
                                          '--saveShapes', '--saveWithUncertainties', '--saveNormalizations',
                                          '-n', f'_asimov_{lab}'], cwd=d, timeout=a.timeout)
                fd = d / f'fitDiagnostics_asimov_{lab}.root'
                if not fd.is_file():
                    raise InferenceError(f'missing {fd}')
                fits = read_fit_diagnostics(fd, a.allow_cov_qual)
                (d / 'fit_summary.json').write_text(json.dumps(fits, indent=1, sort_keys=True, allow_nan=False))
                res.update(fit_diagnostics=str(fd), fit_diagnostics_sha256=sha256(fd),
                           fit_status={k: dict(status=v['status'], covQual=v['covQual']) for k, v in fits.items()})
                from render_fit_diagnostics import render_all
                res['plots'] = render_all(fd, d / 'fit_summary.json', d / 'plots',
                                          label=f'Asimov r={x:g}; {a.input_kind}')
            base = ['combineTool.py', '-M', 'Impacts', '-d', str(ws), '-m', mtok, *asim, *rng]
            fitopt = ['--robustFit', '1'] + (['--allPars'] if a.include_free_params else [])
            rc.run(f'imp_init_{lab}', base + fitopt + ['--doInitialFit'], cwd=d, timeout=a.timeout)
            rc.run(f'imp_fits_{lab}', base + fitopt + ['--doFits', '--parallel', str(a.parallel)],
                   cwd=d, timeout=a.timeout)
            ij = d / 'impacts.json'
            rc.run(f'imp_json_{lab}', base + (['--allPars'] if a.include_free_params else []) + ['-o', str(ij)],
                   cwd=d, timeout=a.timeout)
            data = json.loads(ij.read_text())
            chk = check_impacts(data, nuis, (a.r_min, a.r_max),
                                free_params=rate_params if a.include_free_params else ())
            rj = d / 'impacts_ranked.json'
            rj.write_text(json.dumps(ranked_copy(data), indent=1))
            rc.run(f'imp_plot_{lab}', ['plotImpacts.py', '-i', str(rj), '-o', str(d / 'impacts_ranked')],
                   cwd=d, timeout=a.timeout)
            from render_fit_diagnostics import render_impacts
            res['impact_plots'] = render_impacts(rj, d / 'plots_impacts', label=f'Asimov r={x:g}; {a.input_kind}')
            res.update(impacts=str(ij), impacts_sha256=sha256(ij), impacts_ranked=str(rj),
                       impacts_check=chk, plotimpacts_pdf=[str(q) for q in sorted(d.glob('impacts_ranked*.pdf'))])
            results[lab] = res
    except Exception as e:  # noqa: BLE001
        write_json(out / 'failure.json', dict(validated=False, error=f'{type(e).__name__}: {e}',
                                              traceback=traceback.format_exc(),
                                              completed_before_failure_NOT_A_RESULT=results))
        print(f'run_impacts: FAILED ({type(e).__name__}: {e}); see {out/"failure.json"}', file=sys.stderr)
        return 2
    write_json(out / 'summary.json', dict(
        validated=True, validation_scope='fit convergence and output completeness only; agent-reported',
        input_kind=a.input_kind, card=str(card), card_sha256=sha256(card), mass=a.mass,
        dataset='Asimov (-t -1) at the listed expectSignal values; no data fitted',
        r_range=[a.r_min, a.r_max], card_nuisances=nuis, free_rate_params=rate_params,
        include_free_params=a.include_free_params, mcstat_policy='prop_bin* fitted and kept in impacts.json; '
        'excluded from impacts_ranked.json and plots', results=results,
        environment=environment_record(),
        tools=tool_hashes(__file__, Path(__file__).with_name('inference_common.py'),
                          Path(__file__).with_name('render_fit_diagnostics.py'))))
    print(f'summary: {out/"summary.json"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python3
"""Prefit MC (and blinded data) distributions of schema-3 legacy-slim trees.

Reads the validated slim inventory through SlimInputs (partition/file/chunk/shift
coverage is proven before any row is used), normalizes MC exactly as the fold
split and the cards do (split_slim.physics_scales: lumi*xsec/full-generated sumw,
Route-B stitched scale for arm B; selected-yield negrw renormalization per
(era, sample) as slim_templates/normalize_record), and writes per-variable PNGs, a
numbers JSON and a sha256 manifest. Never trains, scores templates, runs Combine
or writes cards.

Blinding (hard rules, not options):
  * data is never drawn without --show_data;
  * --show_data needs --model_manifest and a region that excludes the signal
    argmax channel (cr_union or one CR_* channel); preselection data contains
    SR events and is refused;
  * data object/lepton shift trees are never read into the plot.
Uncertainty band (prefit, symmetrized, no fit correlations): MC stat (sum w^2)
plus, with --syst_band, every configured weight shape and object shift
(per-nuisance max |up-nom|,|down-nom| on the MC sum, summed in quadrature) and
the configured lnN rates (era-translated). Policy is applied as in the cards:
no_theory processes (tt) take nominal for scalevar/ps_; CMS_negrw_vjets only on
vjets; the 3FS/4FS shape only on arm A central 4FS; card-policy
shape_only_systematics are normalized with template_prescriptions.normalize_shape_only
over the full selected range (under/overflow included). The tt rate is a free
rateParam in the fit and is NOT in the band; the hDamp alternative (separate
workflow) is NOT in the band. Every substitution is logged in the JSON.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

from slim_common import (class_of, is_mc, negrw_renorm, new_dir, output_manifest, sha256, write_json, cernbox)

FS_SHAPE = 'xsec_hplusc_3FS_4FS'
THEORY = ('scalevar', 'ps_')


def parse_variable(spec):
    """name, name:nbins:lo:hi or name:e0,e1,...  -> (name, edges or None)."""
    parts = spec.split(':')
    if len(parts) == 1:
        return parts[0], None
    if len(parts) == 2:
        edges = np.array([float(x) for x in parts[1].split(',')])
    elif len(parts) == 4:
        edges = np.linspace(float(parts[2]), float(parts[3]), int(parts[1]) + 1)
    else:
        raise ValueError(f'Bad variable spec {spec!r}')
    if len(edges) < 2 or not np.all(np.diff(edges) > 0) or not np.all(np.isfinite(edges)):
        raise ValueError(f'{spec}: edges must be finite and strictly increasing')
    return parts[0], edges


def flow_index(x, edges):
    """0 = underflow, 1..nb = bins (lo <= x < hi), nb+1 = overflow."""
    x = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError('Nonfinite plotted variable')
    return np.digitize(x, edges)


def lnn_delta(value):
    terms = [float(v) for v in str(value).split('/')]
    return max(abs(t - 1.) for t in terms)


class Region:
    """preselection (no model) or an argmax region from a fold-model scorer."""

    def __init__(self, name, cfg, models=None):
        combine = cfg.combine
        self.name, self.models = name, models
        self.classes = list(combine['classes'])
        self.signal_channels = [ch for ch, c in combine['channels'].items() if c == combine['signal']]
        if combine.get('channel_splits'):
            raise ValueError('Channel splits are not supported by this plotter')
        if name == 'preselection':
            if models is not None:
                raise ValueError('preselection takes no model')
            self.keep = None
        else:
            if models is None:
                raise ValueError(f'Region {name} needs --model_manifest')
            if name == 'cr_union':
                self.keep = [i for i, c in enumerate(self.classes) if c != combine['signal']]
            elif name in combine['channels']:
                self.keep = [self.classes.index(combine['channels'][name])]
            else:
                raise ValueError(f'Unknown region {name}')
        self.blind_ok = self.keep is not None and self.classes.index(combine['signal']) not in self.keep

    def mask(self, table):
        if self.keep is None:
            return np.ones(len(table), dtype=bool)
        from analysis.features.hww import FEATURES, matrix
        scores = self.models.score(matrix({k: table[k].to_numpy() for k in FEATURES}), table['event'].to_numpy())
        return np.isin(np.argmax(np.asarray(scores), axis=1), self.keep)


def auto_edges(source, routeb, arm, names, nbins=30):
    """Unweighted 0.5-99.5 percentile range of arm-selected nominal MC (recorded in the JSON)."""
    vals = {n: [] for n in names}
    for table, md, _ in source.tables(routeb, arm, nominal_only=True):
        if not is_mc(source, md['sample']) or not len(table):
            continue
        for n in names:
            vals[n].append(table[n].to_numpy().astype(np.float64))
    out = {}
    for n, v in vals.items():
        v = np.concatenate(v) if v else np.empty(0)
        if not len(v):
            raise ValueError(f'No MC rows for {n}')
        lo, hi = np.percentile(v, [0.5, 99.5])
        if hi <= lo:
            hi = lo + 1.
        out[n] = np.linspace(lo, hi, nbins + 1)
    return out


def fill(source, cfg, routeb, arm, scales, variables, region, show_data=False, syst_band=True):
    """Per-sample histograms (with flow bins) of every requested variable and variation."""
    combine = cfg.combine
    nuisance = combine.get('negrw_shape_name', 'CMS_negrw_vjets')
    renorm = negrw_renorm(source, routeb, arm, nuisance)
    fs_targets = set(cfg.corrections_config['event_weights'].get('hpluscFSShape', []) or [])
    object_shifts = list(source.required_shifts) if syst_band else []
    per_sample, data = {}, {v: np.zeros(len(e) + 1) for v, e in variables.items()}
    log = dict(data_rows_not_read_blind=0, data_shift_trees_skipped=0, data_rows_plotted=0,
               mc_rows=0, mc_rows_in_region=0, data_rows_in_region=0)
    present = {}
    for table, md, applied in source.tables(routeb, arm):
        sample, shift = md['sample'], md['shift']
        if not is_mc(source, sample):
            if shift != 'nominal':
                log['data_shift_trees_skipped'] += 1
                continue
            if not show_data:
                log['data_rows_not_read_blind'] += len(table)
                continue
            if not len(table):
                continue
            m = region.mask(table)
            log['data_rows_in_region'] += int(m.sum())
            for v, edges in variables.items():
                idx = flow_index(table[v].to_numpy()[m], edges)
                data[v] += np.bincount(idx, minlength=len(edges) + 1)
            log['data_rows_plotted'] += int(m.sum())
            continue
        if shift != 'nominal' and shift not in object_shifts:
            continue
        hs = per_sample.setdefault(sample, {v: {} for v in variables})
        if not len(table):
            continue
        m = region.mask(table)
        log['mc_rows'] += len(table)
        log['mc_rows_in_region'] += int(m.sum())
        f = renorm.get((sample, shift), {}) if applied else {}
        base = table['weight_nominal'].to_numpy()[m] * scales[sample]
        weights = {}
        if shift == 'nominal':
            weights['nominal'] = base * f.get('nominal', 1.)
            if syst_band:
                for var in json.loads(md['weight_variations']):
                    if var in (FS_SHAPE + 'Up', FS_SHAPE + 'Down') and (arm != 'A' or sample not in fs_targets):
                        continue
                    factor = f.get(var, f.get('nominal', 1.)) if var.startswith(nuisance) else f.get('nominal', 1.)
                    weights[var] = table['weight_' + var].to_numpy()[m] * scales[sample] * factor
                present[sample] = set(weights)
        else:
            weights[shift] = base * f.get('nominal', 1.)
        for v, edges in variables.items():
            idx = flow_index(table[v].to_numpy()[m], edges)
            for var, w in weights.items():
                c, s2 = hs[v].setdefault(var, (np.zeros(len(edges) + 1), np.zeros(len(edges) + 1)))
                c += np.bincount(idx, weights=w, minlength=len(edges) + 1)
                s2 += np.bincount(idx, weights=w * w, minlength=len(edges) + 1)
    return per_sample, data, log, present, renorm


def assemble(per_sample, source, cfg, arm, variables, syst_band, policy):
    """Class-level hists[var] = {'all': {class: {variation: (c, s2)}}} with the card exclusion rules."""
    combine = cfg.combine
    nuisance = combine.get('negrw_shape_name', 'CMS_negrw_vjets')
    classes = list(combine['classes'])
    weight_shapes = list(combine['shape_systematics']) if syst_band else []
    if syst_band and combine.get('negrw_uncertainty', True) and 'vjets' in classes:
        weight_shapes.append(nuisance)
    object_shapes = sorted({s[:-2] for s in source.required_shifts if s.endswith('Up')}) if syst_band else []
    variations = ['nominal'] + [s + d for s in weight_shapes + object_shapes for d in ('Up', 'Down')]
    subs = policy.setdefault('substituted_nominal', [])
    out = {}
    for v, edges in variables.items():
        nb = len(edges) + 1
        hists = {'all': {p: {var: (np.zeros(nb), np.zeros(nb)) for var in variations} for p in classes}}
        for sample, hs in per_sample.items():
            p = class_of(cfg, source, sample)
            rec = hs[v]
            if 'nominal' not in rec:
                # A shift can bring a sample into selection; keep those shifted
                # yields with an actual zero nominal/weight template.
                rec = dict(rec, nominal=(np.zeros(nb), np.zeros(nb)))
            for var in variations:
                syst = var[:-2] if var.endswith('Up') else var[:-4] if var.endswith('Down') else ''
                if syst in object_shapes:
                    got = rec.get(var)  # evaluated on every chunk (SlimInputs): absent = real zero
                elif var == 'nominal':
                    got = rec['nominal']
                else:
                    reason = ('no_theory' if syst.startswith(THEORY) and p in combine.get('no_theory', [])
                              else 'no_scalevar' if syst.startswith('scalevar') and p in combine.get('no_scalevar', [])
                              else 'negrw_vjets_only' if syst == nuisance and p != 'vjets'
                              else 'fs_shape_arm_A_4fs_only' if syst == FS_SHAPE and
                              (arm != 'A' or sample not in set(cfg.corrections_config['event_weights'].get('hpluscFSShape', []) or [])) else None)
                    got = None if reason else rec.get(var)
                    if got is None:
                        got = rec['nominal']
                        if v == next(iter(variables)):
                            subs.append([sample, var, reason or 'absent_in_trees'])
                if got is not None:
                    hists['all'][p][var][0][:] += got[0]
                    hists['all'][p][var][1][:] += got[1]
        if syst_band and combine.get('shape_only_systematics'):
            from scripts.combine.template_prescriptions import normalize_shape_only
            sub = policy.setdefault('shape_only_by_variable', {})
            pol = {}
            # A process with zero nominal yield in these inputs (absent from a partial
            # inventory) has nothing to normalize; it is logged, never silently dropped.
            absent = {p for p in classes if hists['all'][p]['nominal'][0].sum() == 0}
            spec = {n: [p for p in ps if p not in absent] for n, ps in combine['shape_only_systematics'].items()}
            policy.setdefault('shape_only_skipped_zero_yield', sorted(absent))
            normalize_shape_only(hists, dict(combine, shape_only_systematics={n: ps for n, ps in spec.items() if ps}),
                                 variations, pol)
            sub[v] = pol.get('shape_only_systematics', [])
        out[v] = hists['all']
    return out, variations, weight_shapes, object_shapes


def band(classes_h, combine, weight_shapes, object_shapes, syst_band):
    nom = sum(h['nominal'][0] for h in classes_h.values())
    stat2 = sum(h['nominal'][1] for h in classes_h.values())
    comps = {'mc_stat': np.sqrt(stat2)}
    if syst_band:
        for s in weight_shapes + object_shapes:
            up = sum(h[s + 'Up'][0] for h in classes_h.values())
            dn = sum(h[s + 'Down'][0] for h in classes_h.values())
            comps[s] = np.maximum(np.abs(up - nom), np.abs(dn - nom))
        for name, procs in combine.get('lnN', {}).items():
            comps['lnN:' + name] = sum(lnn_delta(k) * classes_h[p]['nominal'][0] for p, k in procs.items() if p in classes_h)
    total = np.sqrt(sum(c ** 2 for c in comps.values()))
    return nom, total, comps


def render(path, v, edges, classes_h, nom, total, data, labels, signal):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    has_data = data is not None
    fig, axes = plt.subplots(2 if has_data else 1, 1, figsize=(7, 6.5 if has_data else 5), sharex=True,
                             gridspec_kw={'height_ratios': [3, 1]} if has_data else None)
    ax = axes[0] if has_data else axes
    inner = slice(1, len(edges))
    bottom = np.zeros(len(edges) - 1)
    for p in classes_h:
        y = classes_h[p]['nominal'][0][inner]
        ax.stairs(bottom + y, edges, baseline=bottom, fill=True, label=p, alpha=.85)
        bottom = bottom + y
    ax.stairs(nom[inner] + total[inner], edges, baseline=nom[inner] - total[inner], fill=True, hatch='///',
              alpha=.25, color='gray', label='MC unc.')
    centers = .5 * (edges[1:] + edges[:-1])
    if has_data:
        d = data[inner]
        ax.errorbar(centers, d, yerr=np.sqrt(d), fmt='ko', ms=3, label='data (CR only)')
        r = axes[1]
        with np.errstate(divide='ignore', invalid='ignore'):
            r.errorbar(centers, np.where(nom[inner] > 0, d / nom[inner], np.nan),
                       yerr=np.where(nom[inner] > 0, np.sqrt(d) / nom[inner], np.nan), fmt='ko', ms=3)
            rel = np.where(nom[inner] > 0, total[inner] / nom[inner], 0)
        r.stairs(1 + rel, edges, baseline=1 - rel, fill=True, alpha=.25, color='gray', hatch='///')
        r.axhline(1, color='k', lw=.8)
        r.set_ylim(0.5, 1.5)
        r.set_ylabel('data/MC')
        r.set_xlabel(v)
    else:
        ax.set_xlabel(v)
    ax.set_ylabel('events (prefit)')
    ax.legend(fontsize=7, ncol=2)
    ax.set_title(labels, fontsize=7, loc='left')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run(source, cfg, routeb, arm, scales, variables, region, outdir, show_data=False, syst_band=True,
        partial_label=None, inputs=None, lumi=None):
    from scripts.combine.slim_templates import arm_config
    from scripts.combine.build_cards_from_templates import configure_era
    if show_data and not region.blind_ok:
        raise ValueError('Blinding: data only in a region that excludes the signal argmax channel')
    cfg = configure_era(arm_config(cfg, arm), source.year)
    outdir = new_dir(outdir)
    per_sample, data, log, present, renorm = fill(source, cfg, routeb, arm, scales, variables, region,
                                                  show_data, syst_band)
    policy = {}
    hists, variations, weight_shapes, object_shapes = assemble(per_sample, source, cfg, arm, variables,
                                                               syst_band, policy)
    configured = set(cfg.combine['shape_systematics'])
    in_trees = {v[:-2] for s in present.values() for v in s if v.endswith('Up')}
    numbers = dict(
        status='DIAGNOSTIC prefit distribution, agent-made; not a physics validation' +
               (f'; {partial_label}' if partial_label else ''),
        era=source.year, arm=arm, region=region.name, lumi=lumi, show_data=bool(show_data),
        normalization='weight_nominal * split_slim.physics_scales (lumi*xsec/full-generated sumw; Route-B '
                      'stitched for arm B) * per-(era,sample) selected-yield negrw renormalization',
        band=('MC stat' + (' + weight shapes + object shifts + lnN (prefit, symmetrized per nuisance, '
                           'quadrature; tt free rateParam and hDamp alternative not included)' if syst_band else '')),
        configured_shapes_absent_in_all_trees=sorted(configured - in_trees) if syst_band else None,
        row_log=log, policy=policy,
        negrw_renorm={f'{s}|{sh}': f for (s, sh), f in sorted(renorm.items())},
        scales=dict(sorted(scales.items())), variables={})
    signal = cfg.combine['signal']
    for v, edges in variables.items():
        nom, total, comps = band(hists[v], cfg.combine, weight_shapes, object_shapes, syst_band)
        d = data[v] if show_data else None
        label = (f'{source.year} arm {arm} region {region.name}\nagent-made prefit diagnostic, NOT validated'
                 + (f' | {partial_label}' if partial_label else '') + ' | bins 0/-1 of JSON are under/overflow')
        render(outdir / f'{v}.png', v, edges, hists[v], nom, total, d, label, signal)
        numbers['variables'][v] = dict(
            edges=edges, bins='index 0 underflow, 1..nb in-range, nb+1 overflow',
            per_class={p: {'yield': h['nominal'][0], 'sumw2': h['nominal'][1]} for p, h in hists[v].items()},
            mc_total=nom, band_total=total, band_components=comps,
            data=d if show_data else 'not read (blind)')
    write_json(outdir / 'numbers.json', numbers)
    return output_manifest(outdir, inputs or {}, dict(tool='scripts/plots/slim_datamc.py',
                                                      tool_sha256=sha256(__file__),
                                                      cernbox=cernbox(outdir)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('-w', '--workflow', required=True)
    p.add_argument('--input_manifest', required=True)
    p.add_argument('--era', required=True)
    p.add_argument('--arm', choices=['A', 'B'], required=True)
    p.add_argument('--variables', nargs='+', required=True, help='name | name:nbins:lo:hi | name:e0,e1,...')
    p.add_argument('--output', required=True, help='new directory')
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--region', default='preselection', help='preselection | cr_union | <channel> (needs --model_manifest)')
    p.add_argument('--model_manifest', help='registered slim fold models of the same arm (argmax regions)')
    p.add_argument('--show_data', action='store_true', help='only with a region excluding the SR')
    p.add_argument('--syst_band', action='store_true')
    p.add_argument('--card_policy')
    p.add_argument('--exclusions')
    p.add_argument('--fileset_json')
    p.add_argument('--allow_partial_coverage', action='store_true',
                   help='pilot/subset inventories: skip dataset coverage, stamp every output PARTIAL')
    a = p.parse_args()
    if Path(a.output).exists():
        p.error(f'Refusing to overwrite {a.output}')
    if a.show_data and a.region == 'preselection':
        p.error('Blinding: --show_data needs --region cr_union or a CR_* channel')
    from analysis.features.hww import signature, selection_signature
    from analysis.filesets.utils import get_dataset_config
    from analysis.processing_checks import check_dataset_coverage, load_exclusions
    from analysis.processors.base import _routeb_provenance
    from analysis.sinks.slim_inputs import SlimInputs
    from analysis.stitching.hplusc_routeb import RouteBConfig
    from analysis.workflows.config import WorkflowConfigBuilder
    from scripts.combine.build_cards_from_templates import load_lumi, negrw_identity
    from scripts.combine.template_prescriptions import load_card_policy
    from scripts.mva.split_slim import physics_scales
    cfg = load_card_policy(WorkflowConfigBuilder(a.workflow).build_workflow_config(), a.card_policy)
    routeb = RouteBConfig.from_workflow(a.workflow)
    if routeb is None or not routeb.defer_selection:
        p.error('Use the inclusive A/B legacy-slim workflow')
    raw = Path(a.input_manifest).read_bytes()
    source = SlimInputs(json.loads(raw), a.workflow, a.era, cfg, get_dataset_config(a.era), signature(cfg),
                        selection_signature(cfg), negrw_identity(cfg), _routeb_provenance(a.workflow), a.folds)
    partial = None
    if a.allow_partial_coverage:
        partial = 'PARTIAL INPUT COVERAGE (subset inventory; missing samples absent)'
    else:
        mc = {s for s in source.output['samples'] if is_mc(source, s)}
        check_dataset_coverage(a.workflow, a.era, mc, source.output['execution_checks']['files'],
                               load_exclusions(a.exclusions), a.fileset_json)
    models = None
    if a.model_manifest:
        from analysis.models.registry import FoldModels
        from scripts.combine.slim_templates import arm_config, check_model_binding
        c2 = arm_config(cfg, a.arm)
        models = FoldModels(a.model_manifest, signature(c2), selection_signature(c2), c2.combine['classes'],
                            a.folds, False, year=a.era, slim_arm=a.arm)
        check_model_binding(models, a.arm, source, input_manifest_sha256=hashlib.sha256(raw).hexdigest())
    region = Region(a.region, cfg, models)
    lumi = load_lumi(a.era)
    scales = physics_scales(source, routeb, a.arm, lumi)
    specs = [parse_variable(s) for s in a.variables]
    auto = [n for n, e in specs if e is None]
    edges = auto_edges(source, routeb, a.arm, auto) if auto else {}
    variables = {n: (e if e is not None else edges[n]) for n, e in specs}
    inputs = dict(input_manifest=dict(path=str(Path(a.input_manifest).resolve()),
                                      sha256=hashlib.sha256(raw).hexdigest()),
                  workflow=a.workflow, card_policy=(dict(path=a.card_policy, sha256=sha256(a.card_policy))
                                                    if a.card_policy else None),
                  model_manifest=(dict(path=a.model_manifest, sha256=sha256(a.model_manifest))
                                  if a.model_manifest else None),
                  auto_binned=auto)
    run(source, cfg, routeb, a.arm, scales, variables, region, a.output, a.show_data, a.syst_band,
        partial, inputs, lumi)
    print(Path(a.output) / 'manifest.json')


if __name__ == '__main__':
    main()

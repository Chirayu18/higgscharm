"""Datacards and templates for one era and signal arm (and the shared ROOT/datacard writers).

    python3 scripts/combine/make_combine_inputs.py -w hww_legacy_slim_ab -y 2022postEE --arm A --input_root $ROOT
    python3 scripts/combine/make_combine_inputs.py -w hww_legacy_slim_ab -y 2022postEE --arm A --input_root $ROOT --from_run

Train path: joins the merged train trees (run_postprocess.py --mode train) with their
held-out scores (scripts/mva/run_inference.py) and fills templates for nominal, every
weight variation and every object shift. --from_run: uses the merged RUN templates
(run_postprocess.py --mode run). Both then build the cards with the same tested
builder: argmax channel, winning-class score bins, L*xsec/full-generated sumw (Route B
scale for arm B), negrw selected-yield renormalisation, the A-only 3FS/4FS scheme
nuisance, shape-only background scales and the tt hDamp alternative templates from
the workflow YAML `combine` block. Output (never overwritten):
  train: <root>/outputs/<wf>__train_merged/<era>/cards_<arm>[_STALE]/
  run:   <root>/outputs/<wf>__run_<arm>_merged/<era>/cards[_STALE]/
each with scored.coffea, scoring_policy.json and cards/{templates.root,datacard.txt}.
"""

import argparse
import contextlib
import logging
import os
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import glob

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import uproot
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.filesets.utils import get_dataset_config
from analysis.workflows.config import WorkflowConfigBuilder

OUTPUT_DIR = Path.cwd() / "outputs"
LUMI_FILE = Path.cwd() / "analysis" / "postprocess" / "luminosity.yaml"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-w", "--workflow", required=True,
                        choices=[f.stem for f in (Path.cwd() / "analysis" / "workflows").glob("*.yaml")])
    parser.add_argument("-y", "--year", required=True,
                        choices=["2022preEE", "2022postEE", "2023preBPix", "2023postBPix"])
    parser.add_argument("--arm", choices=["A", "B"], required=True)
    parser.add_argument("--input_root", "--output_root", dest="input_root", required=True, help="output root of the production / postprocess")
    parser.add_argument("--from_run", action="store_true", help="cards from merged RUN templates")
    parser.add_argument("--output", default=None, help="new output directory (default: see above)")
    parser.add_argument("--not_applicable", default=None, help="YAML {sample: [nuisances]} declared not applicable")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--allow_diagnostic_model", action="store_true", help="isolated software checks only")
    return parser.parse_args()


def load_lumi(year):
    with open(LUMI_FILE) as f:
        return yaml.safe_load(f)[year]


def read_scale(sample, year, base_dir, lumi):
    """lumi*xsec/sumw for an MC/signal sample; 1.0 for data.

    SELF-NORMALISING: sumw comes from the per-chunk sumw_records written by
    dump_chunk_sumw on the PRE-selection events of every read chunk -- including
    chunks that select zero events and therefore write no data shard. This is the
    repo's own read_parquet_sumw() logic and is the correct generator sumw.

    NOT USED: the per-shard schema metadata in parquets_<sample>/base/. It undercounts
    low-efficiency samples badly (WtoLNu_2Jets 5.4x, TbarQto2Q 72x) precisely because
    zero-selection chunks wrote no shard.
    """
    info = get_dataset_config(year).get(sample, {})
    era = info.get("era")
    if era not in ("mc", "signal"):
        return 1.0
    xsec = float(info["xsec"])
    # FIX 2026-11-04 (P0-2): an MC sample with xsec <= 0 (WminusH_WtoLNu / WplusH_Wto2Q were 0.0 in the era YAMLs) used
    # to be scaled to zero silently and vanish from the card
    if not xsec > 0:
        raise ValueError(
            f"MC sample {sample!r} ({year}) has xsec={xsec} in the fileset YAML: it would be scaled to zero and "
            "silently drop out of the card. Set a positive cross section."
        )

    import re as _re

    # --- sumw_records (self-normalising) ---
    # server-side EOS listings: a stale FUSE listing here silently undercounts sumw
    from analysis.utils.eos_io import glob as eos_glob, read_parquet as eos_read_parquet

    rec_dirs = eos_glob(f"{base_dir}/{sample}_*/sumw_records") + eos_glob(
        f"{base_dir}/{sample}/sumw_records"
    )
    # guard against prefix collisions (DYto2L_2Jets_50 vs ..._50_ext)
    rec_dirs = [
        d for d in rec_dirs
        if _re.fullmatch(rf"{_re.escape(sample)}(_\d+)?", Path(d).parent.name)
    ]
    rec_files = [f for d in rec_dirs for f in eos_glob(f"{d}/*.parquet")]
    sumw = 0.0
    for f in rec_files:
        sumw += float(sum(eos_read_parquet(f, columns=["sumw"])["sumw"].to_pylist()))

    if sumw <= 0:
        raise ValueError(
            f"no sumw for MC sample {sample!r}: no sumw_records under "
            f"{base_dir}/{sample}*/sumw_records. Reprocess the sample -- "
            f"dump_chunk_sumw writes these unconditionally."
        )
    return lumi * xsec / sumw


def gather_samples(year, process_map):
    """combine_process -> [sample, ...] for every MC/signal sample whose
    higgscharm `process` is listed under that combine process."""
    inverse = {}
    for combine_proc, hch_processes in process_map.items():
        for hch in hch_processes:
            inverse[hch] = combine_proc

    dataset_config = get_dataset_config(year)
    combine_to_samples = defaultdict(list)
    for sample, info in dataset_config.items():
        if info.get("era") not in ("mc", "signal"):
            continue
        combine_proc = inverse.get(info.get("process"))
        if combine_proc is not None:
            combine_to_samples[combine_proc].append(sample)
    return combine_to_samples


def build_variations(shape_systematics):
    variations = [("nominal", "weight_nominal")]
    for s in shape_systematics:
        variations.append((f"{s}Up", f"weight_{s}Up"))
        variations.append((f"{s}Down", f"weight_{s}Down"))
    return variations


def fill_hist(values, weights, edges):
    h, _ = np.histogram(values, bins=edges, weights=weights)
    h2, _ = np.histogram(values, bins=edges, weights=weights ** 2)
    return h, h2


def clip_negative_bins(proc_hists, channels, processes, variations, floor=1e-6):
    """Floor non-positive template bins to a tiny positive value, coordinated
    across the nominal and its systematic variations.

    Negative-weight NLO MC (here: low-stat vjets) can give negative bin contents,
    which combine cannot fit (a negative expected yield breaks the Poisson
    likelihood / gives a "Bogus norm"). For each (channel, process):
      * nominal bins <= floor are set to floor;
      * a systematic bin <= floor is set to floor;
      * crucially, wherever the *nominal* bin was floored, the matching
        systematic bin is forced to floor too, so kappa = 1 there instead of an
        exploding floor/large ratio that would crash text2workspace.

    Only bins that are actually non-positive change; well-populated templates are
    untouched. sumw2 (the stat error) is left as-is.
    """
    var_names = [v for v, _ in variations]
    n_clipped = 0
    for ch in channels:
        for cp in processes:
            nom_counts, nom_s2 = proc_hists[ch][cp]["nominal"]
            clipped = nom_counts <= floor
            n_clipped += int(clipped.sum())
            new_nom = np.where(clipped, floor, nom_counts)
            proc_hists[ch][cp]["nominal"] = (new_nom, nom_s2)
            for v in var_names:
                if v == "nominal":
                    continue
                c, s2 = proc_hists[ch][cp][v]
                c = np.where(c <= floor, floor, c)
                c = np.where(clipped, floor, c)  # nominal floored -> kappa = 1
                proc_hists[ch][cp][v] = (c, s2)
    return n_clipped


def smooth_shape_variations(proc_hists, channels, processes, variations,
                            nominal_name="nominal", frac=0.6):
    """Smooth each shape variation's bin-by-bin ratio to nominal (AN-23-102 7.2.1).

    Low-stat shape templates (esp. the 0.17-event signal, scalevar/ps_*, object
    shifts) have bin-to-bin MC-stat fluctuations that combine mistakes for real
    shape information -> artificial nuisance constraints that inflate the limit.
    We LOWESS-smooth the variation/nominal ratio over the populated bins and
    rescale to preserve the variation's total yield (the genuine rate effect is
    kept; only the shape noise is removed). Falls back to a 3-point moving
    average if statsmodels is unavailable.
    """
    try:
        from statsmodels.nonparametric.smoothers_lowess import lowess
        def _smooth(y, x):
            return lowess(y, x, frac=frac, return_sorted=False)
    except Exception:
        def _smooth(y, x):
            k = np.array([0.25, 0.5, 0.25])
            return np.convolve(np.pad(y, 1, mode="edge"), k, mode="valid")

    var_names = [v for v, _ in variations if v != nominal_name]
    n_sm = 0
    for ch in channels:
        for cp in processes:
            nom = proc_hists[ch][cp][nominal_name][0]
            if nom.max() <= 0:
                continue
            pop = nom > nom.max() * 1e-3
            if pop.sum() < 4:                  # too few bins to smooth meaningfully
                continue
            x = np.arange(len(nom))[pop].astype(float)
            for v in var_names:
                var, s2 = proc_hists[ch][cp][v]
                ratio = np.ones_like(nom)
                ratio[pop] = var[pop] / nom[pop]
                sm = ratio.copy()
                sm[pop] = _smooth(ratio[pop], x)
                new = sm * nom
                tot = new[pop].sum()
                if tot > 0:
                    new[pop] *= var[pop].sum() / tot   # preserve variation yield
                proc_hists[ch][cp][v] = (new, s2)
                n_sm += 1
    return n_sm


def to_uproot_th1(counts, sumw2, edges, name, title=None):
    centers = 0.5 * (edges[:-1] + edges[1:])
    return uproot.writing.identify.to_TH1x(
        fName=name,
        fTitle=title or name,
        data=np.concatenate([[0.0], counts.astype(np.float64), [0.0]]),
        fEntries=float(counts.sum()),
        fTsumw=float(counts.sum()),
        fTsumw2=float(sumw2.sum()),
        fTsumwx=float(np.sum(centers * counts)),
        fTsumwx2=float(np.sum(centers ** 2 * counts)),
        fSumw2=np.concatenate([[0.0], sumw2.astype(np.float64), [0.0]]),
        fXaxis=uproot.writing.identify.to_TAxis(
            fName="xaxis",
            fTitle="D = P(argmax class)",
            fNbins=len(counts),
            fXmin=float(edges[0]),
            fXmax=float(edges[-1]),
            fXbins=edges.astype(np.float64),
        ),
    )


def process_sample(pq_path, sample, year, base_dir, classes, score_cols,
                   channels_by_class, variations, nbins, edges, lumi,
                   is_vjets=False, negrw_shape_name=None):
    """Returns {channel: {var_name: (counts, sumw2)}} for one sample.

    If is_vjets and a weight_negrw column is present, apply the neg-weight
    reweighting (arXiv:2510.16217): every fill weight w -> |w| * g, with
    g = weight_negrw = 2*P+(x)-1, then renormalise this sample's reweighted
    yield back to its nominal (Sum|w|g -> Sum w). This removes the SR MC-stat
    variance at the source WITHOUT changing the central yield, and REPLACES the
    DY-template smoothing (do not also smooth). g is a generator-level sign
    reweight, independent of the reco systematic, so it multiplies every
    variation. See Projects/HToWW/negrw-training/.
    """
    df = pd.read_parquet(pq_path)
    if len(df) == 0:
        return None
    missing = [c for c in score_cols if c not in df.columns]
    if missing:
        raise KeyError(f"{pq_path.name} missing score columns {missing}; "
                       f"run scripts/mva/run_inference.py first")

    scale = read_scale(sample, year, base_dir, lumi)
    scores = df[score_cols].to_numpy(dtype=np.float64)
    argmax = np.argmax(scores, axis=1)
    D = scores[np.arange(len(scores)), argmax]

    # argmax index -> channel name (class order == score_cols order)
    out = {ch: {} for ch in channels_by_class.values()}
    channel_idx = {channels_by_class[cls]: (argmax == i) for i, cls in enumerate(classes)}
    nominal_w = df["weight_nominal"].to_numpy(dtype=np.float64)

    use_negrw = is_vjets and ("weight_negrw" in df.columns)
    if use_negrw:
        g_negrw = df["weight_negrw"].to_numpy(dtype=np.float64)
        _sw = nominal_w.sum()
        _swg = (np.abs(nominal_w) * g_negrw).sum()
        negrw_renorm = (_sw / _swg) if _swg != 0 else 1.0
        logging.info(f"    [negrw] {sample}: renorm={negrw_renorm:.4f} "
                     f"(Sum w={_sw:.4g}, Sum|w|g={_swg:.4g})")

    for var_name, col in variations:
        if col == "__negrw__":
            continue   # negrw Up/Down handled in the dedicated block below
        w = (df[col].to_numpy(dtype=np.float64) if col in df.columns
             else nominal_w)
        # A non-finite systematic weight means the event has no info for that
        # variation (e.g. diboson MC produced without PSWeights -> NaN ps_isr/fsr).
        # Such events get no shift: fall back to their nominal weight, so the
        # Up/Down template stays finite (otherwise text2workspace dies on a
        # "Bogus norm nan" kappa).
        bad = ~np.isfinite(w)
        if bad.any():
            w = np.where(bad, nominal_w, w)
        if use_negrw:
            w = np.abs(w) * g_negrw * negrw_renorm   # |w|*g, yield-preserving
        w = w * scale
        for ch, mask in channel_idx.items():
            if mask.any():
                out[ch][var_name] = fill_hist(D[mask], w[mask], edges)
            else:
                out[ch][var_name] = (np.zeros(nbins), np.zeros(nbins))

    # neg-weight reweighting UNCERTAINTY (arXiv:2510.16217 sec IV): the 20-model
    # ensemble spread weight_negrw_std = 2*std(P+) -> a shape nuisance on vjets.
    # Up/Down = |w_nom| * clip(g +/- g_std, -1, 1), each renormalised to the nominal
    # yield so the nuisance is SHAPE-ONLY (rate stays = nominal, as for the other
    # shape systs here). Emitted for EVERY process so combine finds the template:
    # non-vjets get their nominal (Up==Down==nominal -> kappa 1, no effect).
    if negrw_shape_name:
        up_name, dn_name = f"{negrw_shape_name}Up", f"{negrw_shape_name}Down"
        if use_negrw and "weight_negrw_std" in df.columns:
            g_std = df["weight_negrw_std"].to_numpy(dtype=np.float64)
            for vn, gv in ((up_name, np.clip(g_negrw + g_std, -1.0, 1.0)),
                           (dn_name, np.clip(g_negrw - g_std, -1.0, 1.0))):
                swv = (np.abs(nominal_w) * gv).sum()
                rv = (nominal_w.sum() / swv) if swv != 0 else 1.0
                wv = np.abs(nominal_w) * gv * rv * scale
                for ch, mask in channel_idx.items():
                    out[ch][vn] = (fill_hist(D[mask], wv[mask], edges)
                                   if mask.any() else (np.zeros(nbins), np.zeros(nbins)))
        else:
            # non-vjets (or no std col): Up=Down=nominal so the shape row is a no-op.
            for vn in (up_name, dn_name):
                for ch in out:
                    out[ch][vn] = out[ch]["nominal"]
    return out


@contextlib.contextmanager
def _local_stage(root_path, copy_existing=False):
    """Yield a path on local scratch; on clean exit copy it to root_path in ONE sequential pass.

    uproot writes a ROOT file non-sequentially: it seeks back to rewrite the header, the
    directory and its key list, and reuses freed segments while objects are added; update()
    rewrites them in place again. Written that way straight onto EOS through the FUSE mount,
    the EOS server copy can keep stale bytes over a few hundred bytes inside one object while
    the writing node's FUSE view shows the intended bytes. ROOT opens /eos paths over xrootd
    (TNetXNGFile), i.e. the server copy, so text2workspace hit `R__unzip_header: error in
    header` on objects that uproot read fine through FUSE (uproot also fails on the xrootd
    copy). Building the file on local disk (TMPDIR, else /tmp) and copying it once, front to
    back, removes the in-place writes from EOS. Same bytes, same content, no compression change.
    """
    root_path = Path(root_path)
    root_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="htoww_root_stage_") as tmp:
        local = Path(tmp) / root_path.name
        if copy_existing:
            shutil.copyfile(root_path, local)
        yield local
        partial = root_path.with_name(f".{root_path.name}.partial")
        with open(local, "rb") as src, open(partial, "wb") as dst:
            shutil.copyfileobj(src, dst, 4 << 20)
            dst.flush()
            os.fsync(dst.fileno())
        if partial.stat().st_size != local.stat().st_size:
            raise OSError(f"staged copy of {root_path} is {partial.stat().st_size} bytes, "
                          f"expected {local.stat().st_size}")
        os.replace(partial, root_path)


def write_root(root_path, proc_hists, channels, processes, variations, edges):
    histograms = {}
    for ch in channels:
        for cp in processes:
            for var_name, _ in variations:
                counts, sumw2 = proc_hists[ch][cp][var_name]
                if var_name == "nominal":
                    hname = f"{ch}_{cp}"
                else:
                    hname = f"{ch}_{cp}_{var_name}"
                histograms[hname] = to_uproot_th1(counts, sumw2, edges, hname)
    with _local_stage(root_path) as local, uproot.recreate(str(local)) as f:
        for name, h in histograms.items():
            f[name] = h
    return len(histograms)


def write_data_obs(root_path, proc_hists, channels, backgrounds, edges):
    """Append per-channel Asimov bkg-only data_obs to the ROOT file (updated on local scratch)."""
    data = {}
    for ch in channels:
        counts = np.sum([proc_hists[ch][b]["nominal"][0] for b in backgrounds], axis=0)
        sumw2 = np.sum([proc_hists[ch][b]["nominal"][1] for b in backgrounds], axis=0)
        data[ch] = (counts, sumw2)
    with _local_stage(root_path, copy_existing=True) as local, uproot.update(str(local)) as f:
        for ch, (counts, sumw2) in data.items():
            f[f"{ch}_data_obs"] = to_uproot_th1(counts, sumw2, edges, f"{ch}_data_obs")
    return {ch: data[ch][0].sum() for ch in channels}


def fmt_cell(val, width):
    s = val if isinstance(val, str) else f"{val:.4f}"
    return s.ljust(max(width, len(s) + 1))


def write_datacard(datacard_path, root_name, combine, proc_hists, edges,
                   obj_shift_systs=None):
    channels = list(combine["channels"].keys())
    signal = combine["signal"]
    classes = combine["classes"]
    backgrounds = [c for c in classes if c != signal]
    processes = [signal] + backgrounds
    shape_systs = combine["shape_systematics"]
    no_scalevar = set(combine.get("no_scalevar", []))
    # processes whose normalization is taken from data via a rateParam (CR->SR):
    # drop their theory shape uncertainties (scalevar_*, ps_*), as in AN-23-102 for tt.
    no_theory = set(combine.get("no_theory", []))
    rate_params = combine.get("rate_params", [])
    lnN = combine["lnN"]
    auto_mc_stats = combine.get("autoMCStats", 10)

    yields = {
        (ch, p): float(proc_hists[ch][p]["nominal"][0].sum())
        for ch in channels for p in processes
    }

    proc_ids = {signal: 0}
    for i, b in enumerate(backgrounds, start=1):
        proc_ids[b] = i

    name_w, col_w = 28, 14
    L = []
    L.append("# Datacard (HIG-24-018-style argmax channels), yaml-driven")
    L.append(f"# Built from {root_name}")
    L.append(f"imax {len(channels)}")
    L.append(f"jmax {len(backgrounds)}")
    L.append("kmax *")
    L.append("-" * 100)
    for ch in channels:
        L.append(f"shapes * {ch:<14s} {root_name} {ch}_$PROCESS {ch}_$PROCESS_$SYSTEMATIC")
    L.append("-" * 100)
    L.append("bin         " + "  ".join(f"{c:<14s}" for c in channels))
    L.append("observation " + "  ".join(f"{'-1':<14s}" for _ in channels))
    L.append("-" * 100)

    columns = [(ch, p) for ch in channels for p in processes]
    header = "bin".ljust(name_w) + " "
    proc_n = "process".ljust(name_w) + " "
    proc_i = "process".ljust(name_w) + " "
    rate_l = "rate".ljust(name_w) + " "
    for ch, p in columns:
        header += ch.ljust(col_w)
        proc_n += p.ljust(col_w)
        proc_i += str(proc_ids[p]).ljust(col_w)
        rate_l += f"{yields[(ch, p)]:.4f}".ljust(col_w)
    L += [header.rstrip(), proc_n.rstrip(), proc_i.rstrip(), rate_l.rstrip()]
    L.append("-" * 100)

    for name, mapping in lnN.items():
        row = f"{name:<{name_w-6}} lnN   "
        for ch, p in columns:
            row += fmt_cell(mapping.get(p, "-"), col_w)
        L.append(row.rstrip())

    for s in shape_systs:
        row = f"{s:<{name_w-6}} shape "
        is_theory = s.startswith("scalevar") or s.startswith("ps_")
        for ch, p in columns:
            if s.startswith("scalevar") and p in no_scalevar:
                row += fmt_cell("-", col_w)
            elif is_theory and p in no_theory:
                row += fmt_cell("-", col_w)
            else:
                row += fmt_cell("1", col_w)
        L.append(row.rstrip())

    # Dedicated alternatives replace only their explicit nominal sample subset.
    from alternative_templates import alternative_spec
    for name, spec in alternative_spec(combine).items():
        row = f"{name:<{name_w-6}} shape "
        for ch, p in columns:
            row += fmt_cell("1" if p == spec['process'] else "-", col_w)
        L.append(row.rstrip())

    # object-shift (kinematic) systematics: MC-wide shape, applies to all processes
    for s in (obj_shift_systs or []):
        row = f"{s:<{name_w-6}} shape "
        for ch, p in columns:
            row += fmt_cell("1", col_w)
        L.append(row.rstrip())

    # neg-weight reweighting uncertainty: shape nuisance on VJETS ONLY (the ensemble
    # spread of g). Templates {ch}_vjets_{name}{Up,Down} are in the ROOT; other
    # processes have Up==Down==nominal so "-" here keeps the row vjets-only.
    negrw_shape = combine.get("negrw_shape_name", "CMS_negrw_vjets")
    if combine.get("negrw_uncertainty", True) and "vjets" in processes:
        row = f"{negrw_shape:<{name_w-6}} shape "
        for ch, p in columns:
            row += fmt_cell("1" if p == "vjets" else "-", col_w)
        L.append(row.rstrip())

    L.append("-" * 100)
    for ch in channels:
        L.append(f"{ch} autoMCStats {auto_mc_stats}")
    # data-driven background normalizations: one shared parameter across all channels,
    # so the (background-pure) CR pins the rate and propagates it into the SR.
    for p in rate_params:
        L.append(f"rate_{p} rateParam * {p} 1.0 [0,5]")
    L.append("")

    datacard_path.parent.mkdir(parents=True, exist_ok=True)
    datacard_path.write_text("\n".join(L))
    return yields



def _scores_dir(mdir, arm):
    found = [d for d in (mdir / f"mva_{arm}", mdir / f"mva_{arm}_STALE") if (d / "provenance.json").is_file()]
    if not found:
        sys.exit(f"No scores for arm {arm} in {mdir}: run scripts/mva/run_inference.py first")
    if len(found) == 2:
        sys.exit(f"Both {found[0].name} and {found[1].name} exist in {mdir}: remove the one not wanted")
    return found[0]


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    import hashlib
    import json
    from coffea.util import load, save
    from analysis.features.hww import signature, selection_signature
    from analysis.models.registry import FoldModels
    from analysis.processors.base import _routeb_provenance
    from analysis.sinks.slim_inputs import MergedSlimInputs, merged_dir
    from analysis.stitching.hplusc_routeb import RouteBConfig
    from scripts.combine.alternative_templates import alternative_sample_names
    from scripts.combine.build_cards_from_templates import negrw_identity
    from scripts.combine.slim_templates import arm_config, score_slim, write_cards

    base_cfg = WorkflowConfigBuilder(workflow=args.workflow).build_workflow_config()
    cfg = arm_config(base_cfg, args.arm)
    routeb = RouteBConfig.from_workflow(args.workflow)
    if routeb is None or not routeb.defer_selection:
        sys.exit("Use an inclusive A/B workflow (stitching.hplusc_routeb.defer_selection)")
    root = Path(args.input_root)
    if args.from_run:
        run_dir = root / "outputs" / f"{args.workflow}__run_{args.arm}_merged" / args.year
        if not (run_dir / "run.coffea").is_file():
            sys.exit(f"No merged RUN output in {run_dir}: run run_postprocess.py --mode run first")
        output = load(str(run_dir / "run.coffea"))
        stale = next(iter(output["provenance"].get("stale_model", {None})))
        policy = dict(source_mode="run", signal_arm=args.arm, stale_model=stale,
                      run_output_sha256=hashlib.sha256((run_dir / "run.coffea").read_bytes()).hexdigest(),
                      coverage=json.loads((run_dir / "coverage.json").read_text()))
        dest = Path(args.output) if args.output else run_dir / ("cards" + ("_STALE" if stale else ""))
    else:
        mdir = merged_dir(args.workflow, args.year, root)
        sdir = _scores_dir(mdir, args.arm)
        prov = json.loads((sdir / "provenance.json").read_text())
        stale = prov.get("stale_model")
        models = FoldModels(prov["model_manifest"], signature(cfg), selection_signature(cfg), cfg.combine["classes"],
                            args.folds, args.allow_diagnostic_model, year=args.year, slim_arm=args.arm, stale=stale)
        if models.manifest_hash != prov["model_manifest_sha256"]:
            sys.exit(f"{sdir}: scored with a model whose manifest has since changed; rerun run_inference.py")
        source = MergedSlimInputs(mdir, args.workflow, args.year, cfg, get_dataset_config(args.year),
                                  signature(cfg), selection_signature(cfg), negrw_identity(cfg),
                                  _routeb_provenance(args.workflow), args.folds)
        if prov["inventory_sha256"] != source.inventory_sha256:
            sys.exit(f"{sdir}: scores belong to a different merge; rerun run_inference.py")
        score_cols = [f"mva_score_{c}" for c in cfg.combine["classes"]]

        def scorer(table, md):
            stored = pq.read_table(sdir / md["shift"] / f"{md['sample']}.parquet")
            if not np.array_equal(stored["event"].to_numpy(), table["event"].to_numpy()):
                raise ValueError(f"{md['sample']}/{md['shift']}: scores and tree rows differ")
            return np.column_stack([stored[c].to_numpy() for c in score_cols]).astype(np.float32)

        from scripts.mva.run_inference import inputs_sha256
        eras = models.meta.get("training_data", {}).get("split_eras", [])
        output, counts = score_slim(source, cfg, routeb, args.arm, models, scorer=scorer,
                                    input_manifest_sha256=None if stale else inputs_sha256(args.workflow, eras, root))
        policy = dict(source_mode="train", signal_arm=args.arm, stale_model=stale, counts=counts,
                      model_manifest_sha256=models.manifest_hash, scores=str(sdir),
                      inventory_sha256=source.inventory_sha256, negrw_model_sha256=source.negrw_hash,
                      negrw_policy="already applied; selected-yield renormalization at template merge",
                      diagnostic_model=bool(models.meta.get("diagnostic_only", False)),
                      required_object_shifts=source.required_shifts,
                      coverage=json.loads((mdir / "coverage.json").read_text()))
        dest = Path(args.output) if args.output else mdir / (f"cards_{args.arm}" + ("_STALE" if stale else ""))
    if dest.exists():
        sys.exit(f"Refusing to overwrite {dest}")
    if stale:
        logging.warning(f"STALE MODEL ({stale}): these cards must be redone after retraining")
    # alternative samples (e.g. tt hDamp) build only their nuisance's templates
    alternatives = alternative_sample_names(base_cfg.combine)
    alternative = None
    if alternatives:
        alternative = dict(output, samples={s: e for s, e in output["samples"].items() if s in alternatives})
        output = dict(output, samples={s: e for s, e in output["samples"].items() if s not in alternatives})
    na = yaml.safe_load(Path(args.not_applicable).read_text()) if args.not_applicable else {}
    # combine.applicability: nuisances produced only for some datasets (prefix gates in the corrections)
    for nuisance, spec in (base_cfg.combine.get("applicability") or {}).items():
        prefixes = tuple(spec["dataset_prefixes"])
        if not prefixes or not spec.get("source"):
            sys.exit(f"combine.applicability.{nuisance}: needs dataset_prefixes and a source")
        for sample in output["samples"]:
            if not sample.startswith(prefixes) and nuisance not in na.get(sample, []):
                na.setdefault(sample, []).append(nuisance)
    policy["applicability"] = base_cfg.combine.get("applicability") or {}
    dest.mkdir(parents=True)
    save(dict(output, samples={**output["samples"], **(alternative or {}).get("samples", {})}), str(dest / "scored.coffea"))
    (dest / "scoring_policy.json").write_text(json.dumps(policy, indent=2, sort_keys=True, default=str) + "\n")
    print(write_cards(output, base_cfg, routeb, args.arm, args.year, dest / "cards", policy, na, alternative))


if __name__ == "__main__":
    main()

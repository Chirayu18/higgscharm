"""Shared helpers for the blind inference tools (limits, impacts, card audit).

Pure standard library plus optional uproot/ROOT for reading Combine output. No
shell is ever used: every external command is an argv list run with
subprocess (shell=False) and recorded with its cwd, return code, log path and
the log's sha256 (``Receipts``).

Datacards are parsed with a small, strict parser for the subset of Combine's
text format written by the slim card writer (make_combine_inputs.write_datacard)
and by combineCards.py: shapes, bin/observation, bin/process/process/rate,
lnN/lnU/shape/shapeN rows, autoMCStats, rateParam and group lines. Anything else
(gmN, param, extArg, discrete, nuisance edit, ...) is refused for derivation
rather than silently dropped.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

EXPECTED_QUANTILES = (0.025, 0.16, 0.5, 0.84, 0.975)
SHAPE_TYPES = ('shape', 'shapeN', 'shapeN2', 'shape?')
RATE_TYPES = ('lnN', 'lnU')
SYST_TYPES = RATE_TYPES + SHAPE_TYPES
MODES = ('full', 'rate_only', 'stat_only')
MODE_DOC = {
    'full': 'card unchanged: all lnN, all shape rows, autoMCStats, rateParams',
    'rate_only': 'shape rows removed; lnN rows, autoMCStats and rateParams kept '
                 '(same content as the historical rate_systematics cards)',
    'stat_only': 'all lnN and shape rows removed; autoMCStats and rateParams kept '
                 '(same content as the historical stat_only cards; tt rate stays free)',
}
LABEL_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_]*$')
# Lines that mean a fit or limit cannot be trusted. Matched case-insensitively.
FAILURE_PATTERNS = (
    r'minimization failed', r'fit failed', r'did not converge', r'failed to converge',
    r'minimizer failed', r'covariance matrix .*not pos', r'error: ', r'traceback \(most recent call last\)',
    r'segmentation violation', r'all fits failed', r'\bnan\b.*limit', r'limit.*\bnan\b',
)


class InferenceError(RuntimeError):
    """A check failed; results must not be reported."""


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def utcnow() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def new_dir(path) -> Path:
    """Create a NEW directory; refuse an existing path (file, dir or symlink)."""
    p = Path(path).absolute()
    if p.exists() or p.is_symlink():
        raise FileExistsError(f'Refusing to reuse existing output: {p}')
    p.mkdir(parents=True)
    return p


def write_json(path, obj):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'Refusing to overwrite {path}')
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')
    return path


def check_label(label, what='label'):
    if not isinstance(label, str) or not LABEL_RE.match(label):
        raise ValueError(f'Bad {what} {label!r}: use [A-Za-z0-9][A-Za-z0-9_]*')
    return label


def mass_token(mass: float) -> str:
    """Combine names outputs with mH%g."""
    if not (isinstance(mass, (int, float)) and math.isfinite(mass) and mass > 0):
        raise ValueError(f'Bad mass {mass!r}')
    return f'{mass:g}'


def scan_log(path, patterns=FAILURE_PATTERNS):
    """Return log lines that match a failure pattern (case-insensitive)."""
    rx = [re.compile(p, re.IGNORECASE) for p in patterns]
    hits = []
    with open(path, errors='replace') as f:
        for i, line in enumerate(f, 1):
            if any(r.search(line) for r in rx):
                hits.append(f'{i}: {line.rstrip()[:300]}')
    return hits


# --------------------------------------------------------------------------- receipts
class Receipts:
    """Run argv commands without a shell; record every one in commands.json."""

    def __init__(self, outdir, env=None):
        self.outdir = Path(outdir)
        self.logdir = self.outdir / 'logs'
        self.logdir.mkdir(exist_ok=False)
        self.commands = []
        self.env = env

    def _flush(self):
        tmp = self.outdir / 'commands.json.tmp'
        tmp.write_text(json.dumps(self.commands, indent=2, sort_keys=True) + '\n')
        tmp.replace(self.outdir / 'commands.json')
        codes = {c['id']: c['returncode'] for c in self.commands}
        tmp = self.outdir / 'exit_codes.json.tmp'
        tmp.write_text(json.dumps(codes, indent=2, sort_keys=True) + '\n')
        tmp.replace(self.outdir / 'exit_codes.json')

    def run(self, cid, argv, cwd, stdout_to=None, check=True, scan=True, timeout=None):
        check_label(cid, 'command id')
        if any(c['id'] == cid for c in self.commands):
            raise ValueError(f'Duplicate command id {cid}')
        if not isinstance(argv, (list, tuple)) or not argv or not all(isinstance(a, str) for a in argv):
            raise TypeError('argv must be a non-empty list of str (no shell)')
        log = self.logdir / f'{cid}.log'
        out = Path(stdout_to) if stdout_to else None
        if out is not None and out.exists():
            raise FileExistsError(f'Refusing to overwrite {out}')
        rec = dict(id=cid, argv=list(argv), cwd=str(Path(cwd).absolute()), log=str(log),
                   stdout_file=str(out) if out else None, start=utcnow())
        with open(log, 'w') as lf:
            if out is None:
                proc = subprocess.run(list(argv), cwd=str(cwd), stdout=lf, stderr=subprocess.STDOUT,
                                      shell=False, env=self.env, timeout=timeout)
            else:
                with open(out, 'w') as of:
                    proc = subprocess.run(list(argv), cwd=str(cwd), stdout=of, stderr=lf,
                                          shell=False, env=self.env, timeout=timeout)
        rec.update(end=utcnow(), returncode=proc.returncode, log_sha256=sha256(log))
        if out is not None:
            rec['stdout_sha256'] = sha256(out)
        rec['log_failure_lines'] = scan_log(log) if scan else []
        self.commands.append(rec)
        self._flush()
        if check and proc.returncode != 0:
            raise InferenceError(f'{cid}: return code {proc.returncode}; see {log}')
        if check and rec['log_failure_lines']:
            raise InferenceError(f'{cid}: failure lines in log: {rec["log_failure_lines"][:5]}')
        return rec


# --------------------------------------------------------------------------- datacards
@dataclass
class Datacard:
    path: Path
    lines: list                       # raw lines
    shapes: list = field(default_factory=list)      # (lineno, tokens)
    obs_bins: list = field(default_factory=list)
    observation: list = field(default_factory=list)
    col_bins: list = field(default_factory=list)
    col_procs: list = field(default_factory=list)
    col_ids: list = field(default_factory=list)
    rates: list = field(default_factory=list)
    systs: dict = field(default_factory=dict)       # name -> (type, [cells], lineno)
    automc: dict = field(default_factory=dict)      # bin -> (threshold tokens, lineno)
    rate_params: list = field(default_factory=list)  # (name, bin, proc, init, range, lineno)
    groups: list = field(default_factory=list)      # (name, [members], lineno)
    other: list = field(default_factory=list)       # (lineno, tokens) unsupported directives

    @property
    def bins(self):
        return list(dict.fromkeys(self.col_bins))

    @property
    def processes(self):
        return list(dict.fromkeys(self.col_procs))

    @property
    def signal_processes(self):
        return sorted({p for p, i in zip(self.col_procs, self.col_ids) if int(i) <= 0})

    def applies(self, name):
        """(bin, process) columns where a systematic row is not '-'/0."""
        typ, cells, _ = self.systs[name]
        out = []
        for b, p, c in zip(self.col_bins, self.col_procs, cells):
            if c in ('-', '0', '0.0'):
                continue
            out.append((b, p))
        return out

    def shape_files(self):
        """[(bin, process, file, nominal pattern, syst pattern)] with absolute files."""
        out = []
        for _, t in self.shapes:
            f = t[3]
            fp = f if os.path.isabs(f) else os.path.normpath(os.path.join(self.path.parent, f))
            out.append((t[2], t[1], fp, t[4] if len(t) > 4 else None, t[5] if len(t) > 5 else None))
        return out


def _tokens(line):
    s = line.split('#', 1)[0].strip()
    return s.split() if s else []


def parse_datacard(path) -> Datacard:
    path = Path(path).absolute()
    lines = path.read_text().splitlines()
    dc = Datacard(path=path, lines=lines)
    seen_bin = 0
    proc_lines = 0
    for n, line in enumerate(lines):
        t = _tokens(line)
        if not t or set(t[0]) == {'-'}:
            continue
        k = t[0]
        if k in ('imax', 'jmax', 'kmax'):
            continue
        if k == 'shapes':
            if len(t) < 4:
                raise ValueError(f'{path}:{n+1}: malformed shapes line')
            dc.shapes.append((n, t))
        elif k == 'bin' and seen_bin == 0:
            dc.obs_bins = t[1:]
            seen_bin = 1
        elif k == 'observation':
            dc.observation = t[1:]
        elif k == 'bin':
            dc.col_bins = t[1:]
            seen_bin = 2
        elif k == 'process':
            if proc_lines == 0:
                dc.col_procs = t[1:]
            else:
                dc.col_ids = t[1:]
            proc_lines += 1
        elif k == 'rate':
            dc.rates = [float(x) for x in t[1:]]
        elif len(t) >= 2 and t[1] in SYST_TYPES:
            if t[0] in dc.systs:
                raise ValueError(f'{path}:{n+1}: duplicate systematic {t[0]}')
            dc.systs[t[0]] = (t[1], t[2:], n)
        elif len(t) >= 2 and t[1] == 'autoMCStats':
            dc.automc[t[0]] = (t[2:], n)
        elif len(t) >= 2 and t[1] == 'rateParam':
            if len(t) < 5:
                raise ValueError(f'{path}:{n+1}: malformed rateParam')
            dc.rate_params.append((t[0], t[2], t[3], t[4], t[5] if len(t) > 5 else None, n))
        elif len(t) >= 3 and t[1] == 'group' and t[2] == '=':
            dc.groups.append((t[0], t[3:], n))
        else:
            dc.other.append((n, t))
    ncol = len(dc.col_bins)
    if not ncol or not (len(dc.col_procs) == len(dc.col_ids) == len(dc.rates) == ncol):
        raise ValueError(f'{path}: inconsistent bin/process/rate columns')
    if len(dc.obs_bins) != len(dc.observation):
        raise ValueError(f'{path}: inconsistent bin/observation lines')
    for name, (typ, cells, n) in dc.systs.items():
        if len(cells) != ncol:
            raise ValueError(f'{path}:{n+1}: {name} has {len(cells)} cells, expected {ncol}')
    for r in dc.rates:
        if not math.isfinite(r):
            raise ValueError(f'{path}: nonfinite rate')
    return dc


def derive_card(dc: Datacard, mode: str, dest) -> dict:
    """Write a mode variant of ``dc`` to ``dest`` with absolute shape paths.

    Returns a record of what was removed. Refuses unsupported directives and an
    existing destination. Nominal process rates/shape patterns are unchanged.
    """
    if mode not in MODES:
        raise ValueError(f'Unknown mode {mode!r}; choose from {MODES}')
    if dc.other:
        raise InferenceError(f'{dc.path}: unsupported datacard directives, refusing to derive: '
                             + '; '.join(' '.join(t) for _, t in dc.other[:5]))
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(f'Refusing to overwrite {dest}')
    drop = set()
    for name, (typ, _, n) in dc.systs.items():
        if mode == 'stat_only' and typ in SYST_TYPES:
            drop.add(n)
        elif mode == 'rate_only' and typ in SHAPE_TYPES:
            drop.add(n)
    dropped_groups = []
    if drop:
        # group lines may reference removed nuisances; drop them in variants
        for g, _, n in dc.groups:
            drop.add(n)
            dropped_groups.append(g)
    shape_lines = {n: t for n, t in dc.shapes}
    out = []
    for n, line in enumerate(dc.lines):
        if n in drop:
            continue
        if n in shape_lines:
            t = list(shape_lines[n])
            f = t[3]
            if any(c.isspace() for c in f):
                raise InferenceError(f'Whitespace in shape path {f!r}')
            absf = f if os.path.isabs(f) else os.path.normpath(os.path.join(dc.path.parent, f))
            if not Path(absf).is_file():
                raise InferenceError(f'{dc.path}: shape file missing: {absf}')
            t[3] = absf
            out.append(' '.join(t))
        else:
            out.append(line)
    dest.write_text('\n'.join(out) + '\n')
    removed = sorted(name for name, (_, _, n) in dc.systs.items() if n in drop)
    kept = sorted(name for name, (_, _, n) in dc.systs.items() if n not in drop)
    return dict(mode=mode, source=str(dc.path), source_sha256=sha256(dc.path), card=str(dest),
                card_sha256=sha256(dest), removed_systematics=removed, kept_systematics=kept,
                dropped_groups=dropped_groups, rate_params=[r[0] for r in dc.rate_params],
                automcstats_bins=sorted(dc.automc), semantics=MODE_DOC[mode])


def check_free_rate_param(dc: Datacard, process: str):
    """The process must carry a rateParam on every bin it appears in, with no
    Gaussian 'param' constraint on that parameter."""
    names = {r[0] for r in dc.rate_params if r[2] == process}
    if not names:
        raise InferenceError(f'{dc.path}: no rateParam for {process}')
    procs_bins = {b for b, p in zip(dc.col_bins, dc.col_procs) if p == process}
    covered = set()
    for name, b, p, init, rng, _ in dc.rate_params:
        if p != process:
            continue
        if b == '*':
            covered |= procs_bins
        else:
            covered |= {x for x in procs_bins if re.fullmatch(b.replace('*', '.*'), x)}
    if covered != procs_bins:
        raise InferenceError(f'{dc.path}: rateParam for {process} misses bins {sorted(procs_bins - covered)}')
    constrained = [t for _, t in dc.other if len(t) >= 2 and t[0] in names and t[1] == 'param']
    if constrained:
        raise InferenceError(f'{dc.path}: rateParam {sorted(names)} is constrained by a param line')
    return sorted(names)


def check_absolute_shapes(dc: Datacard):
    bad = [t[3] for _, t in dc.shapes if not os.path.isabs(t[3])]
    if bad:
        raise InferenceError(f'{dc.path}: relative shape paths after combination: {bad[:3]}')
    missing = [t[3] for _, t in dc.shapes if not Path(t[3]).is_file()]
    if missing:
        raise InferenceError(f'{dc.path}: missing shape files: {missing[:3]}')


# --------------------------------------------------------------------------- limit trees
def read_limit_tree(path):
    """Return [(quantileExpected, limit, limitErr)] from a higgsCombine ROOT file."""
    try:
        import uproot  # noqa
        with uproot.open(path) as f:
            t = f['limit']
            a = t.arrays(['quantileExpected', 'limit', 'limitErr'], library='np')
            return [(float(q), float(l), float(e)) for q, l, e in
                    zip(a['quantileExpected'], a['limit'], a['limitErr'])]
    except ImportError:
        import ROOT  # noqa
        f = ROOT.TFile.Open(str(path))
        t = f.Get('limit')
        out = [(float(e.quantileExpected), float(e.limit), float(e.limitErr)) for e in t]
        f.Close()
        return out


def validate_expected_limits(rows, r_max, tol=1e-3):
    """Strict check of blind AsymptoticLimits output. Returns {quantile: limit}."""
    if any(abs(q + 1) < tol for q, _, _ in rows):
        raise InferenceError('Observed limit entry present in a blind result')
    got = {}
    for q, l, _ in rows:
        match = [e for e in EXPECTED_QUANTILES if abs(q - e) < tol]
        if not match:
            raise InferenceError(f'Unexpected quantile {q}')
        if match[0] in got:
            raise InferenceError(f'Duplicate quantile {match[0]}')
        got[match[0]] = l
    missing = [q for q in EXPECTED_QUANTILES if q not in got]
    if missing:
        raise InferenceError(f'Missing expected quantiles {missing}')
    vals = [got[q] for q in EXPECTED_QUANTILES]
    if not all(math.isfinite(v) and v > 0 for v in vals):
        raise InferenceError(f'Nonfinite or nonpositive expected limits {vals}')
    if any(b < a for a, b in zip(vals, vals[1:])):
        raise InferenceError(f'Expected limits not ordered {vals}')
    if vals[-1] >= 0.99 * r_max:
        raise InferenceError(f'Expected limit {vals[-1]} at the rMax boundary {r_max}; widen --r_max')
    return {str(q): got[q] for q in EXPECTED_QUANTILES}


def tool_hashes(*files):
    return {Path(f).name: sha256(f) for f in files}


def environment_record():
    import shutil
    rec = {k: os.environ.get(k) for k in ('CMSSW_BASE', 'CMSSW_VERSION', 'SCRAM_ARCH', 'HOSTNAME')}
    for exe in ('combine', 'text2workspace.py', 'combineCards.py', 'combineTool.py', 'plotImpacts.py'):
        p = shutil.which(exe)
        rec[exe] = {'path': p, 'sha256': sha256(p) if p else None}
    base = os.environ.get('CMSSW_BASE')
    if base:
        cl = Path(base) / 'src' / 'HiggsAnalysis' / 'CombinedLimit'
        try:
            rec['combine_git_describe'] = subprocess.run(
                ['git', '-C', str(cl), 'describe', '--tags', '--always', '--dirty'],
                capture_output=True, text=True, shell=False, timeout=60).stdout.strip() or None
        except Exception as e:  # recorded, not fatal
            rec['combine_git_describe'] = f'unavailable: {type(e).__name__}'
    return rec


def require_combine_env():
    import shutil
    missing = [e for e in ('combine', 'text2workspace.py', 'combineCards.py') if not shutil.which(e)]
    if missing:
        raise InferenceError(f'Not inside a CMSSW+Combine environment (missing {missing}); '
                             'run cmsenv in the Combine CMSSW area first')

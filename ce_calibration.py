"""
ce_calibration.py
===================

Changes with respect to ce_calibration_3.py:
    - the parquet cache of the Geant4 files is validated against the .root files
      (fingerprint record next to every parquet file, automatic rebuild if stale);
    - the CE-scan caches depend on the identity of the .root files, not only on their names;
    - functions for the checks of the MC chain (cache vs .root, Geant4 truth,
      raw PMT hits, prompt / delayed events).

Support functions for the calibration of the nVETO collection efficiency (CE)
used by the hitlet simulator, based on AmBe data / MC matching.

Workflow (driven by the companion notebook CE_calibration.ipynb):
    1. Build and fit the background-subtracted AmBe data spectrum.
    2. Cache the Geant4 output (with / without the 4.4 MeV gamma) as parquet files.
    3. Run the hitlet simulator on every Geant4 file for a list of CE values and
       group the surviving hits into nVETO-like events.
    (3b. Optionally, determine the with-gamma fraction from the 2.2 / 4.4 MeV area ratio.)
    4. Combine the with/without-gamma MC samples and fit the combined spectrum
       with the same model used for the data.
    5. Compare the fitted peak positions vs CE with the data and extract CE_best.

Also contains the dataset registry (DATASETS), shared with SR2_capture_time_fits.ipynb
(whose functions are in sr2_capture_time.py).
"""

# ============================================================
# Imports
# ============================================================
import gc
import hashlib
import inspect
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import awkward as ak
import matplotlib.pyplot as plt
import numpy as np
from iminuit import Minuit, cost
from scipy import special


# ============================================================
# Generic helpers
# ============================================================
# Fields stored for every simulated nVETO event
EVENT_FIELDS = ("g4id", "t_start_ns", "duration_ns", "area",
                "n_hits", "n_pmt", "center_time_ns")

# Bump this number whenever the event definition changes, so old caches are rebuilt
EVENT_FORMAT_VERSION = 1


def ce_to_tag(ce):
    """File tag for a CE value: 0.752 -> 'CE752', 0.78 -> 'CE78', 1.0 -> 'CE1p0'."""
    # Round to 4 decimals to remove floating-point noise (e.g. 0.7200000001)
    value = round(float(ce), 4)
    # repr gives the shortest exact string of the rounded value (0.752 -> '0.752')
    text = repr(value)
    # For 0 < CE < 1 keep only the decimal digits (user convention: CE752),
    # with at least two digits so that 0.70 -> 'CE70' instead of 'CE7'
    if 0 < value < 1:
        return "CE" + text.split(".")[1].ljust(2, "0")
    # For CE >= 1 keep the full number, otherwise 1.0 and 0.0 would share 'CE0'
    return "CE" + text.replace(".", "p")


def ram_gb():
    """Resident memory of the current process in GB (NaN if psutil is missing)."""
    # psutil is optional: it is only used for memory monitoring
    try:
        import psutil
    except ImportError:
        return float("nan")
    # rss = memory actually held in RAM by this process
    return psutil.Process().memory_info().rss / 1024**3


def file_md5(path):
    """MD5 checksum of a file (identifies the version of an input file in the cache settings)."""
    digest = hashlib.md5()
    with open(path, "rb") as f:
        # Read in 1 MB blocks to keep the memory usage low
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def values_md5(values):
    """MD5 checksum of a list of numbers (e.g. the SPE acceptances)."""
    return hashlib.md5(np.asarray(values, dtype=np.float64).tobytes()).hexdigest()


def _settings_key(settings):
    """Canonical JSON string used to check that a cache matches the current settings."""
    # sort_keys makes the string independent of the dict insertion order
    return json.dumps(settings, sort_keys=True, default=str)


def save_npz(path, arrays, settings):
    """Save a dict of arrays together with the settings that produced them."""
    # Make sure the destination folder exists
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Store the settings as a 0-d string array next to the data arrays
    np.savez(path, _settings=np.array(_settings_key(settings)), **arrays)


def load_npz(path, settings=None):
    """Load a cache written by save_npz; return None if missing or made with other settings."""
    # Missing file -> nothing cached yet
    path = Path(path)
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as f:
        # Settings mismatch -> the cache belongs to a different configuration
        if settings is not None and str(f["_settings"]) != _settings_key(settings):
            return None
        # Copy the arrays so they survive the closing of the file
        return {k: f[k].copy() for k in f.files if k != "_settings"}


def read_npz_settings(path):
    """Settings stored in a cache written by save_npz (None if the file is missing)."""
    path = Path(path)
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as f:
        return json.loads(str(f["_settings"]))


# ============================================================
# Spectrum model (same for data and MC)
# ============================================================
def normal(x, A, mu, s, o):
    """Area-normalised Gaussian whose width follows sigma^2 = s * mu + o."""
    # Resolution model: photo-statistics term (s * mu) plus a constant term (o)
    sigma = np.sqrt(mu * s + o)
    # A is the integral of the peak (counts or rate, depending on the histogram)
    return A * np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)


def threshold(x, mu_th, sigma_th):
    """Smooth detector threshold modelled as a Gaussian CDF."""
    # Rises from 0 to 1 around mu_th with width sigma_th
    return 0.5 * (1 + special.erf((x - mu_th) / (np.sqrt(2) * sigma_th)))


def main_func_water(x, A1, A2, A3, A4, mu1, mu2, mu3, mu4,
                    sigma_th, mu_th, s, o, c):
    """Pure-water model: 4 peaks + flat term, times the threshold."""
    # Sum of the four peaks sharing the same resolution model
    peaks = (normal(x, A1, mu1, s, o)
             + normal(x, A2, mu2, s, o)
             + normal(x, A3, mu3, s, o)
             + normal(x, A4, mu4, s, o)
             )
    # The threshold multiplies both the peaks and the flat term c
    return threshold(x, mu_th, sigma_th) * (peaks + c)


def main_func_gd(x, A1, A2, A3, A4, A5, mu1, mu2, mu3, mu4, mu5,
                 sigma_th, mu_th, s, o, c):
    """Gd-loaded water model: 5 peaks + flat term, times the threshold."""
    # Sum of the five peaks sharing the same resolution model
    peaks = (normal(x, A1, mu1, s, o)
             + normal(x, A2, mu2, s, o)
             + normal(x, A3, mu3, s, o)
             + normal(x, A4, mu4, s, o)
             + normal(x, A5, mu5, s, o)
             )
    # The threshold multiplies both the peaks and the flat term c
    return threshold(x, mu_th, sigma_th) * (peaks + c)


# Registry: medium -> model function and number of peaks
MODELS = {
    "water": dict(func=main_func_water, n_peaks=4),
    "gd": dict(func=main_func_gd, n_peaks=5),
}


def get_model(medium):
    """Return the model entry (func, n_peaks) for 'water' or 'gd'."""
    # Fail early with the list of valid choices
    if medium not in MODELS:
        raise ValueError(f"Unknown medium '{medium}'. Valid choices: {list(MODELS)}")
    return MODELS[medium]


def model_parameters(model):
    """Names of the fit parameters of a model (everything after x)."""
    # iminuit uses the same introspection to name the parameters
    return list(inspect.signature(model).parameters)[1:]


def peak_components(x, values, n_peaks):
    """Single peaks (threshold included, flat term excluded) for plotting."""
    # Threshold evaluated once and shared by all components
    thr = threshold(x, values["mu_th"], values["sigma_th"])
    # One curve per peak, in the order mu1, mu2, ...
    return [thr * normal(x, values[f"A{i}"], values[f"mu{i}"], values["s"], values["o"])
            for i in range(1, n_peaks + 1)]


# ============================================================
# Fit machinery
# ============================================================
@dataclass
class FitResult:
    """Compact, serialisable summary of a Minuit fit."""
    values: dict           # best-fit values
    errors: dict           # Hesse errors
    minos: dict            # name -> (lower, upper) Minos errors, or None
    valid: bool            # Minuit valid minimum
    at_limit: list         # free parameters sitting on one of their limits
    fval: float            # chi2 (lsq) or Poisson deviance (scaled_poisson)
    ndof: int              # fitted bins - free parameters
    cost_type: str         # 'lsq' or 'scaled_poisson'
    covariance_ok: bool = True   # Hesse matrix accurate and not forced positive-definite
    dropped: list = field(default_factory=list)   # empty peaks removed from the fit (A = 0, mu fixed)
    correlation: np.ndarray = field(default=None, repr=False)   # correlation matrix of all parameters
    minuit: object = field(default=None, repr=False)            # the Minuit object (not serialised)

    @property
    def gof_ndof(self):
        """Goodness of fit per degree of freedom."""
        # Guard against ndof <= 0 (more parameters than bins)
        return self.fval / self.ndof if self.ndof > 0 else float("nan")

    def summary(self):
        """One-line textual summary."""
        # chi2 for least squares, deviance D for the Poisson cost
        name = "chi2" if self.cost_type == "lsq" else "D"
        text = (f"valid={self.valid} | cov ok={self.covariance_ok} | "
                f"{name}/ndof = {self.fval:.1f}/{self.ndof} = {self.gof_ndof:.2f} | "
                f"at limit: {self.at_limit}")
        # Report the peaks removed because their amplitude vanished
        return text + (f" | dropped: {self.dropped}" if self.dropped else "")

    def to_dict(self):
        """JSON-friendly dictionary (Minuit object and matrices dropped)."""
        return dict(values=self.values,
                    errors=self.errors,
                    minos=self.minos,
                    valid=self.valid,
                    at_limit=self.at_limit,
                    fval=self.fval,
                    ndof=self.ndof,
                    cost_type=self.cost_type,
                    covariance_ok=self.covariance_ok,
                    dropped=self.dropped,
                    )


def make_scaled_poisson_cost(x, sum_w, sum_w2, model):
    """
    Poisson deviance for a weighted histogram (Bohm-Zech scaled Poisson).

    Each bin is described by an effective number of counts n = sum_w / s with
    scale s = sum_w2 / sum_w, which follows a Poisson law with mean model / s.
    Empty bins use the average scale of the histogram and are kept in the fit.
    """
    # Average scale used for the empty bins
    filled = sum_w > 0
    mean_scale = sum_w2[filled].sum() / sum_w[filled].sum()
    # Per-bin scale: sum of squared weights over sum of weights
    scale = np.full_like(sum_w, mean_scale, dtype=float)
    scale[filled] = sum_w2[filled] / sum_w[filled]
    # Effective (Poisson-like) counts per bin
    n_eff = sum_w / scale

    def deviance(*par):
        # Expected effective counts; clip to avoid log(0) for vanishing model values
        mu = np.clip(model(x, *par), 1e-12, None) / scale
        # Poisson deviance: 2 * sum[mu - n + n * log(n / mu)], the log term only where n > 0
        term = mu - n_eff
        term[filled] += n_eff[filled] * np.log(n_eff[filled] / mu[filled])
        return 2.0 * np.sum(term)

    # A deviance behaves like a chi2: one-sigma errors at Delta = 1
    deviance.errordef = Minuit.LEAST_SQUARES
    return deviance


def _parameter_at_limit(param, rel_tol=1e-3):
    """True if a free parameter sits on (or extremely close to) one of its limits."""
    # Fixed parameters cannot be "at limit" in the meaningful sense
    if param.is_fixed:
        return False
    lo, hi = param.lower_limit, param.upper_limit
    # Tolerance proportional to the allowed range (or to the value for one-sided limits)
    if param.has_lower_limit and param.has_upper_limit:
        tol = rel_tol * (hi - lo)
    else:
        tol = rel_tol * max(1.0, abs(param.value))
    # Check each existing bound separately
    at_lo = param.has_lower_limit and (param.value - lo) <= tol
    at_hi = param.has_upper_limit and (hi - param.value) <= tol
    return bool(at_lo or at_hi)


def fit_spectrum(x, y, model, p0, limits=None, y_err=None, y_var=None,
                 cost_type="lsq", fixed=(), x_min=None, minos_params=(),
                 ncall=200_000, n_minos_restarts=2, drop_empty_peaks=True, n_retries=2):
    """
    Fit a binned spectrum with the given model.

    cost_type = 'lsq'            : least squares with errors y_err (data: rates with errors)
    cost_type = 'scaled_poisson' : Poisson deviance for weighted counts y with variance y_var (MC)
    If Minos finds a lower minimum, Migrad is restarted from it (at most n_minos_restarts times).
    If drop_empty_peaks is True, a peak whose amplitude converges to its lower limit (and whose
    position is not in minos_params) is removed (A fixed to the limit, mu fixed) and the fit
    is repeated: an empty peak leaves its position unconstrained, which spoils the covariance.
    """
    # Work with float arrays
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    # Bins used in the fit: above the analysis threshold (if requested)
    sel = np.ones_like(x, dtype=bool) if x_min is None else x >= x_min
    # Parameter names in the order expected by the model
    names = model_parameters(model)
    missing = set(names) - set(p0)
    if missing:
        raise ValueError(f"Missing starting values for: {sorted(missing)}")

    if cost_type == "lsq":
        # Least squares needs strictly positive errors: drop bins with zero error
        if y_err is None:
            raise ValueError("cost_type='lsq' requires y_err")
        y_err = np.asarray(y_err, dtype=float)
        sel &= y_err > 0
        fcn = cost.LeastSquares(x[sel], y[sel], y_err[sel], model)
        # Parameter names are taken from the model signature
        m = Minuit(fcn, **{n: p0[n] for n in names})
    elif cost_type == "scaled_poisson":
        # The Poisson cost needs the sum of squared weights per bin
        if y_var is None:
            raise ValueError("cost_type='scaled_poisson' requires y_var (sum of squared weights)")
        y_var = np.asarray(y_var, dtype=float)
        fcn = make_scaled_poisson_cost(x[sel], y[sel], y_var[sel], model)
        # Custom cost: names must be passed explicitly
        # (errordef = 1 is carried by the cost function itself)
        m = Minuit(fcn, *[p0[n] for n in names], name=names)
    else:
        raise ValueError(f"Unknown cost_type '{cost_type}'")

    # Apply parameter limits and fixed parameters
    for name, lim in (limits or {}).items():
        m.limits[name] = lim
    for name in fixed:
        m.fixed[name] = True

    # Minimisation followed by an accurate covariance estimate
    m.migrad(ncall=ncall)
    m.hesse()

    # Remove empty peaks (never the matched ones) and repeat the minimisation
    dropped = []
    if drop_empty_peaks:
        for name in names:
            # Only peak amplitudes A1, A2, ... are candidates
            if not re.fullmatch(r"A\d+", name) or m.fixed[name]:
                continue
            mu_name = "mu" + name[1:]
            if mu_name in minos_params or not np.isfinite(m.limits[name][0]):
                continue
            # Amplitude on its lower limit (within 1e-3 of the allowed range)
            lo, hi = m.limits[name]
            tol = 1e-3 * (hi - lo) if np.isfinite(hi) else 1e-3 * max(1.0, abs(m.values[name]))
            if m.values[name] - lo <= max(tol, 1e-6):
                m.values[name] = lo
                m.fixed[name] = True
                m.fixed[mu_name] = True
                dropped.append(mu_name)
        # Refit without the empty peaks
        if dropped:
            m.migrad(ncall=ncall)
            m.hesse()

    # Migrad may stop with the EDM above tolerance (typically a parameter close to a limit):
    # restart from the current point, with a Simplex step to leave the flat region
    for _ in range(n_retries):
        if m.valid:
            break
        m.simplex(ncall=ncall)
        m.migrad(ncall=ncall)
        m.hesse()

    # Minos only on the requested (free) parameters and only for a valid minimum
    minos = {name: None for name in minos_params}
    free_minos = [n for n in minos_params if not m.fixed[n]]
    for attempt in range(n_minos_restarts + 1):
        if not (m.valid and free_minos):
            break
        try:
            m.minos(*free_minos)
        except RuntimeError:
            # Minos can fail on pathological likelihood shapes: keep Hesse errors
            break
        # Minos may discover a lower minimum: restart Migrad from there and redo Minos
        new_min = any(m.merrors[n].lower_new_min or m.merrors[n].upper_new_min for n in free_minos)
        if new_min and attempt < n_minos_restarts:
            m.migrad(ncall=ncall)
            m.hesse()
            continue
        # Store only the valid Minos intervals (the others fall back to Hesse)
        for name in free_minos:
            me = m.merrors[name]
            minos[name] = (float(me.lower), float(me.upper)) if me.is_valid else None
        break

    # Correlation matrix (None if the covariance could not be computed)
    corr = np.asarray(m.covariance.correlation()) if m.covariance is not None else None

    # Covariance quality: a matrix forced positive-definite gives unreliable errors
    cov_ok = bool(m.fmin.has_accurate_covar and not m.fmin.has_made_posdef_covar)

    # Collect the summary
    return FitResult(values={k: float(m.values[k]) for k in m.parameters},
                     errors={k: float(m.errors[k]) for k in m.parameters},
                     minos=minos,
                     valid=bool(m.valid),
                     at_limit=[p.name for p in m.params if _parameter_at_limit(p)],
                     fval=float(m.fval),
                     ndof=int(sel.sum()) - int(m.nfit),
                     cost_type=cost_type,
                     covariance_ok=cov_ok,
                     dropped=dropped,
                     correlation=corr,
                     minuit=m,
                     )


def peak_value(result, name):
    """Best-fit value and symmetric error of a parameter (Minos if available, else Hesse)."""
    value = result.values[name]
    me = result.minos.get(name) if result.minos else None
    # Symmetrise the Minos interval; fall back to the Hesse error
    error = 0.5 * (abs(me[0]) + abs(me[1])) if me is not None else result.errors[name]
    return value, error


def peak_is_reliable(result, mu_name):
    """
    A peak is usable if the minimum is valid, the covariance is accurate (errors meaningful)
    and neither its position nor its amplitude is at a limit.
    """
    # mu1 -> A1, mu2 -> A2, ...
    a_name = "A" + mu_name[2:]
    return bool(result.valid
                and result.covariance_ok
                and mu_name not in result.at_limit
                and a_name not in result.at_limit)


# ============================================================
# Background runs paired with the AmBe calibration runs
# ============================================================
def select_background_runs(runs, ambe_runs,
                           allowed_sources=("", "none"),
                           allowed_tags=("", "warm_spot", "post_maintenance"),
                           allowed_modes=("nVeto_self_trigger", "background_linked"),
                           min_livetime_h=1.5):
    """
    For every AmBe run, the closest PREVIOUS background run that passes the selection.

    runs: run table of the context (st.select_runs(...)), with the columns
          name, number, source, tags, mode, start and livetime (or end).
    Selection of a background run (same criteria as the original pairing code):
      - run number smaller than the AmBe run (taken before the calibration)
      - no source, tag in allowed_tags (exact match of the whole tag string)
      - run mode in allowed_modes, live time above min_livetime_h hours
    Returns (background_runs, pairing): the list of distinct background runs (order of first
    use) and a pandas DataFrame with one row per AmBe run.
    """
    import datetime
    import pandas as pd

    table = runs.copy()
    # Missing source / tags mean "none"
    table["source"] = table["source"].fillna("")
    table["tags"] = table["tags"].fillna("")
    # Live time as timedelta (from end - start if the column is missing or not a timedelta)
    if "livetime" not in table or not pd.api.types.is_timedelta64_dtype(table["livetime"]):
        table["livetime"] = pd.to_datetime(table["end"]) - pd.to_datetime(table["start"])

    # Candidate background runs (everything except the "taken before" condition)
    is_bkg = (table["source"].isin(allowed_sources)
              & table["tags"].isin(allowed_tags)
              & table["mode"].isin(allowed_modes)
              & (table["livetime"] > datetime.timedelta(hours=min_livetime_h))
              )
    bkg = table[is_bkg].sort_values("number")

    rows = []
    for name in sorted(ambe_runs):
        # The AmBe run must be in the run table
        match = table[table["name"] == name]
        if match.empty:
            raise KeyError(f"AmBe run {name} not found in the run table")
        ambe = match.iloc[0]
        # Background runs taken before this AmBe run: the last one is the closest in time
        before = bkg[bkg["number"] < ambe["number"]]
        if before.empty:
            raise ValueError(f"No background run passes the selection before AmBe run {name}")
        b = before.iloc[-1]
        rows.append(dict(ambe_run=name,
                         ambe_start=ambe["start"],
                         background_run=b["name"],
                         background_start=b["start"],
                         background_livetime_h=b["livetime"].total_seconds() / 3600,
                         gap_h=(pd.to_datetime(ambe["start"]) - pd.to_datetime(b["start"])).total_seconds() / 3600,
                         background_mode=b["mode"],
                         background_tags=b["tags"],
                         ))
    pairing = pd.DataFrame(rows)
    # Distinct background runs: the same one may be the closest to several AmBe runs
    background_runs = list(dict.fromkeys(pairing["background_run"]))
    return background_runs, pairing


# ============================================================
# Data spectrum (AmBe minus background)
# ============================================================
def run_livetime_s(st, run_id, target="events_nv"):
    """Duration of a run in seconds from the strax metadata (end - start)."""
    # start/end are stored in ns since epoch
    meta = st.get_metadata(run_id, target)
    return (int(meta["end"]) - int(meta["start"])) / 1e9


def _histogram_runs(st, runs, n_bins, area_range, min_area_pe, min_contributing_pmt,
                    target="events_nv"):
    """Histogram of the event area of a list of runs, after the selection cuts."""
    # Load only the columns needed for the selection and the histogram
    events = st.get_array(list(runs),
                          targets=target,
                          keep_columns=["area", "n_contributing_pmt"],
                          )
    # Same cuts applied later to the MC events
    mask = (events["area"] >= min_area_pe) & (events["n_contributing_pmt"] >= min_contributing_pmt)
    counts, edges = np.histogram(events["area"][mask], bins=n_bins, range=area_range)
    # Total acquisition time of the runs
    livetime = sum(run_livetime_s(st, r, target) for r in runs)
    return counts, edges, livetime


def build_data_spectrum(st, ambe_runs, background_runs, n_bins, area_range,
                        min_area_pe, min_contributing_pmt, target="events_nv"):
    """Background-subtracted AmBe rate spectrum [Hz / bin] with Poisson errors."""
    # AmBe and background histograms with their live times
    n_ambe, edges, t_ambe = _histogram_runs(st,
                                            ambe_runs,
                                            n_bins,
                                            area_range,
                                            min_area_pe,
                                            min_contributing_pmt,
                                            target,
                                            )
    n_bkg, _, t_bkg = _histogram_runs(st,
                                      background_runs,
                                      n_bins,
                                      area_range,
                                      min_area_pe,
                                      min_contributing_pmt,
                                      target,
                                      )
    # Bin centres (valid for any uniform binning)
    centers = 0.5 * (edges[1:] + edges[:-1])
    # Rate difference and Gaussian propagation of the Poisson errors
    y = n_ambe / t_ambe - n_bkg / t_bkg
    y_err = np.sqrt(n_ambe / t_ambe**2 + n_bkg / t_bkg**2)
    # Keep only the bins above the analysis threshold
    sel = centers >= min_area_pe
    return dict(x=centers[sel],
                y=y[sel],
                y_err=y_err[sel],
                edges=edges,
                livetime_ambe_s=np.float64(t_ambe),
                livetime_background_s=np.float64(t_bkg),
                )


# ============================================================
# Geant4 output -> parquet cache
# ============================================================
# Branches needed by the hitlet simulator (target name -> accepted spellings)
G4_BRANCHES = {
    "eventid": ("eventid",),
    "pmthitTime": ("pmthitTime", "pmthittime"),
    "pmthitEnergy": ("pmthitEnergy", "pmthitenergy"),
    "pmthitID": ("pmthitID", "pmthitid"),
}


def list_g4_files(sim_dir, sim_name):
    """Sorted list of (file_index, path) for files named '<sim_name>_<index>.root'."""
    # The index is the integer between the last underscore and '.root'
    pattern = re.compile(rf"^{re.escape(sim_name)}_(\d+)\.root$")
    found = []
    for path in Path(sim_dir).iterdir():
        match = pattern.match(path.name)
        if match:
            found.append((int(match.group(1)), path))
    # Sort by file index so the processing order is reproducible
    return sorted(found)


def _pick_branch(available, spellings):
    """Return the first spelling present in the tree."""
    for name in spellings:
        if name in available:
            return name
    raise KeyError(f"None of {spellings} found in the Geant4 tree")


# Bump this number whenever the content of the parquet cache changes, so old caches are rebuilt
G4_CACHE_FORMAT_VERSION = 2


def root_fingerprint(path):
    """
    Identity of a Geant4 .root file: name, size in bytes and modification time.

    A new Geant4 production written with the same file names (same sim_name) changes the
    size and/or the modification time, so the fingerprint tells a reused cache that its
    source file is not the one it was made from.
    """
    path = Path(path)
    stat = path.stat()
    return dict(name=path.name, size=int(stat.st_size), mtime_ns=int(stat.st_mtime_ns))


def _sources_key(fingerprints):
    """Single MD5 string identifying an ordered list of .root fingerprints."""
    return hashlib.md5(_settings_key(list(fingerprints)).encode()).hexdigest()


def _record_path(chunk_path):
    """Path of the JSON record written next to every parquet file ('<chunk>.source.json')."""
    chunk_path = Path(chunk_path)
    return chunk_path.with_name(chunk_path.name + ".source.json")


def read_chunk_record(chunk_path):
    """Source record of a parquet cache file (None if it does not exist)."""
    path = _record_path(chunk_path)
    if not path.is_file():
        return None
    with open(path) as f:
        return json.load(f)


def _stale_reason(chunk_path, root_path, primaries_per_file, separate_ids):
    """None if chunk_path is a valid copy of root_path, otherwise the reason why it is not."""
    if not Path(chunk_path).is_file():
        return "no cache file"
    record = read_chunk_record(chunk_path)
    if record is None:
        return "no source record (cache written by an older version of this module)"
    if record.get("format") != G4_CACHE_FORMAT_VERSION:
        return f"cache format {record.get('format')} != {G4_CACHE_FORMAT_VERSION}"
    current = root_fingerprint(root_path)
    if record["source"] != current:
        return f".root file changed since the cache was made (cached {record['source']}, now {current})"
    if (record["primaries_per_file"] != int(primaries_per_file)
            or record["separate_ids"] != bool(separate_ids)):
        return "eventid offset settings (primaries_per_file / separate_ids) changed"
    return None


def cache_g4_chunks(sim_dir, sim_name, chunk_dir, primaries_per_file,
                    separate_ids=True, overwrite=False, tree_name="events"):
    """
    Convert every Geant4 .root file into one parquet file with the hit branches.

    If separate_ids is True, eventid restarts in every .root file: an offset
    primaries_per_file * file_index is added so that ids are unique in the sample.

    Next to every parquet file a record '<chunk>.source.json' stores the fingerprint
    (name, size, modification time) of the .root file it was made from. A parquet file
    is reused only if that record matches the current .root file: re-running Geant4
    with the same sim_name therefore rebuilds the cache automatically.

    Returns (list of parquet paths, list of number of entries per file, report), where
    report has one dict per file: file_index, root, chunk, action ('reused' / 'built'), reason.
    """
    # uproot is only needed here
    import uproot

    # Destination folder of the cached files
    chunk_dir = Path(chunk_dir)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    # All Geant4 files of this production
    root_files = list_g4_files(sim_dir, sim_name)
    if not root_files:
        raise FileNotFoundError(f"No '{sim_name}_<n>.root' files in {sim_dir}")

    chunk_files, n_entries, report = [], [], []
    for file_index, root_path in root_files:
        # One parquet file per Geant4 file; the name keeps the Geant4 file index
        chunk_path = chunk_dir / f"{sim_name}_g4file_{file_index:04d}.parquet"

        # Reuse the existing cache only if it was made from this very .root file
        reason = "OVERWRITE_G4_CACHE" if overwrite else _stale_reason(chunk_path, root_path,
                                                                      primaries_per_file, separate_ids)
        if reason is None:
            record = read_chunk_record(chunk_path)
            n_entries.append(int(record["n_entries"]))
            chunk_files.append(chunk_path)
            report.append(dict(file_index=file_index, root=root_path.name, chunk=chunk_path.name,
                               action="reused", reason=""))
            continue

        # Remove the old record first: if the job dies while writing, the file is rebuilt next time
        _record_path(chunk_path).unlink(missing_ok=True)

        # Read only the needed branches
        with uproot.open(root_path) as root_file:
            tree = root_file[tree_name]
            available = set(tree.keys())
            sources = {target: _pick_branch(available, sp) for target, sp in G4_BRANCHES.items()}
            arrays = tree.arrays(list(sources.values()))

        # Rename to the spelling expected by the hitlet simulator (jagged fields kept as they are)
        chunk = ak.zip({target: arrays[src] for target, src in sources.items()}, depth_limit=1)

        # Make eventid unique across files
        if separate_ids:
            chunk["eventid"] = chunk["eventid"] + primaries_per_file * file_index

        # Write the cache, then its source record (the record is the proof of a complete file)
        ak.to_parquet(chunk, chunk_path)
        record = dict(format=G4_CACHE_FORMAT_VERSION,
                      source=root_fingerprint(root_path),
                      n_entries=int(len(chunk)),
                      primaries_per_file=int(primaries_per_file),
                      separate_ids=bool(separate_ids),
                      branches=sources,
                      )
        with open(_record_path(chunk_path), "w") as f:
            json.dump(record, f, indent=2)

        chunk_files.append(chunk_path)
        n_entries.append(len(chunk))
        report.append(dict(file_index=file_index, root=root_path.name, chunk=chunk_path.name,
                           action="built", reason=reason))
        del chunk, arrays
        gc.collect()

    return chunk_files, n_entries, report


def g4_sources_key(chunk_files):
    """
    Key of the Geant4 .root files behind a list of parquet caches (from their source records).

    It goes into the settings of every CE-scan cache: if any .root file changes, the parquet
    file is rebuilt, its record changes, the key changes and the CE scan is redone.
    """
    fingerprints = []
    for chunk_path in chunk_files:
        record = read_chunk_record(chunk_path)
        if record is None:
            raise RuntimeError(f"{Path(chunk_path).name}: no source record, rebuild it with cache_g4_chunks")
        fingerprints.append(record["source"])
    return _sources_key(fingerprints)


def g4_sources_key_from_root(sim_dir, sim_name):
    """Same key as g4_sources_key, computed directly from the .root files on disk."""
    return _sources_key([root_fingerprint(path) for _, path in list_g4_files(sim_dir, sim_name)])


# ============================================================
# Hitlet simulation and event building
# ============================================================
def simulate_chunk_hits(chunk_path, ce, hit_sim, y_cdf, spe_acc, seed):
    """
    Run the hitlet simulator on one cached Geant4 file for a given CE.

    Returns the surviving hits as jagged arrays (one entry per Geant4 primary).
    """
    # The hitlet simulator draws from numpy's global generator: seed it for reproducibility
    np.random.seed(seed)
    # Load the cached Geant4 hits
    data = ak.from_parquet(chunk_path)

    # Keep only the hits on the nVETO PMTs
    hit_sim.cut_nveto_data(data)
    # Number of raw hits per primary, needed to rebuild the jagged structure
    n_raw_hits = ak.num(data["pmthitEnergy"])
    # Photon energy -> wavelength (input of the quantum-efficiency curves)
    hit_sim.convert_energy_to_wavelength(data)
    # QE, SPE acceptance and collection efficiency + charge sampling (flat arrays)
    survived, charges = hit_sim.applying_cut_and_charge(data,
                                                        y_cdf,
                                                        spe_acc,
                                                        c_eff=ce,
                                                        )
    # Restore the per-primary structure of charges and survival mask
    data["pmthitCharge"] = ak.unflatten(charges, n_raw_hits)
    hit_sim.cut_surviving(data,
                          ak.unflatten(survived, n_raw_hits),
                          )

    # Sanity check: all hit fields must have been filtered consistently
    n_charge = ak.num(data["pmthitCharge"])
    for name in ("pmthitTime", "pmthitID"):
        if not ak.all(ak.num(data[name]) == n_charge):
            raise RuntimeError(f"'{name}' was not filtered together with the charges: "
                               "check hit_sim.cut_surviving")

    return dict(eventid=ak.to_numpy(data["eventid"]),
                charge=data["pmthitCharge"],
                time=data["pmthitTime"],
                pmt=data["pmthitID"],
                )


def _empty_events():
    """Event dictionary with zero events and the right dtypes."""
    return dict(g4id=np.zeros(0, dtype=np.int64),
                t_start_ns=np.zeros(0),
                duration_ns=np.zeros(0),
                area=np.zeros(0),
                n_hits=np.zeros(0, dtype=np.int64),
                n_pmt=np.zeros(0, dtype=np.int64),
                center_time_ns=np.zeros(0),
                )


def build_events(eventid, charge, time, pmt, resolving_time_ns, time_to_ns=1e9):
    """
    Group the surviving hits of each primary into nVETO-like events.

    Inside a primary, hits are sorted in time and a new event starts whenever
    the gap to the previous hit exceeds resolving_time_ns. A single primary can
    therefore give several events (e.g. prompt 4.4 MeV gamma and the n-capture
    gamma ~O(100 us) later), as in the strax nVETO processing.
    """
    # Number of surviving hits per primary
    counts = ak.to_numpy(ak.num(charge, axis=1))
    if counts.sum() == 0:
        return _empty_events()

    # Flatten everything to one entry per hit, remembering the primary id
    evt = np.repeat(np.asarray(eventid, dtype=np.int64), counts)
    q = ak.to_numpy(ak.flatten(charge)).astype(np.float64)
    t = ak.to_numpy(ak.flatten(time)).astype(np.float64) * time_to_ns
    ch = ak.to_numpy(ak.flatten(pmt)).astype(np.int64)

    # Sort by primary and, inside each primary, by time
    order = np.lexsort((t, evt))
    evt, q, t, ch = evt[order], q[order], t[order], ch[order]

    # A hit opens a new event if it belongs to a new primary or follows a large time gap
    new = np.ones(len(t), dtype=bool)
    new[1:] = (evt[1:] != evt[:-1]) | (np.diff(t) > resolving_time_ns)
    # Event index of every hit
    eid = np.cumsum(new) - 1
    n_events = int(eid[-1]) + 1

    # Start time, last hit index and duration of every event
    first = np.flatnonzero(new)
    last = np.r_[first[1:] - 1, len(t) - 1]
    t0 = t[first]

    # Area and number of hits per event
    area = np.bincount(eid, weights=q, minlength=n_events)
    n_hits = np.bincount(eid, minlength=n_events)

    # Charge-weighted mean time relative to the first hit (NaN for zero area)
    weighted_t = np.bincount(eid, weights=q * (t - t0[eid]), minlength=n_events)
    center = np.full(n_events, np.nan)
    np.divide(weighted_t, area, out=center, where=area > 0)

    # Number of distinct PMTs per event: count unique (event, channel) pairs
    ch_shift = ch - ch.min()
    stride = int(ch_shift.max()) + 1
    unique_pairs = np.unique(eid * stride + ch_shift)
    n_pmt = np.bincount(unique_pairs // stride, minlength=n_events)

    return dict(g4id=evt[first],
                t_start_ns=t0,
                duration_ns=t[last] - t0,
                area=area,
                n_hits=n_hits,
                n_pmt=n_pmt,
                center_time_ns=center,
                )


def _chunk_seed(seed, chunk_index, ce, common_random_numbers):
    """Seed for one (Geant4 file, CE) pair."""
    # Same seed for all CE values -> common random numbers (smoother peak-vs-CE trend)
    base = seed + 1_000_003 * chunk_index
    # Otherwise mix in the CE so that every CE value gets independent fluctuations
    if not common_random_numbers:
        base += 7_919 * int(round(float(ce) * 1e4))
    # numpy's legacy seed must be a 32-bit unsigned integer
    return int(base % 2**32)


def run_ce_scan(chunk_files, ce_values, out_dir, tag, hit_sim, y_cdf, spe_acc,
                resolving_time_ns, time_to_ns=1e9, seed=42,
                common_random_numbers=True, recompute=False, verbose=True,
                extra_settings=None):
    """
    Hitlet simulation + event building for every CE value.

    One cache file per CE ('<tag>_CEscan_<CE tag>.npz') is written so that the
    scan can be extended or resumed; a cache is reused only if it was produced
    with exactly the same settings. extra_settings (dict) is added to the cache key:
    use it for the hitlet-simulator inputs (code version, SPE acceptance, CDF, QE),
    so that a change of any of them triggers a new simulation. Returns {ce: events_dict}.
    """
    # Destination of the cached events
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    # Identity of the Geant4 files behind the parquet caches: file names alone are not
    # enough, a new production with the same sim_name must invalidate the CE caches
    sources_key = g4_sources_key(chunk_files)

    for ce in ce_values:
        # Cache file and settings identifying this run
        out_path = out_dir / f"{tag}_CEscan_{ce_to_tag(ce)}.npz"
        settings = dict(ce=float(ce),
                        chunks=[Path(c).name for c in chunk_files],
                        g4_sources=sources_key,
                        resolving_time_ns=float(resolving_time_ns),
                        time_to_ns=float(time_to_ns),
                        seed=int(seed),
                        common_random_numbers=bool(common_random_numbers),
                        event_format=EVENT_FORMAT_VERSION,
                        **(extra_settings or {}),
                        )

        # Reuse a valid cache
        if not recompute:
            cached = load_npz(out_path, settings)
            if cached is not None:
                results[ce] = cached
                if verbose:
                    print(f"[{tag} | CE={ce:.4f}] cache loaded: {len(cached['area'])} events")
                continue

        # Process all Geant4 files at this CE
        parts = []
        for k, chunk in enumerate(chunk_files):
            # Surviving hits for this file
            hits = simulate_chunk_hits(chunk,
                                       ce,
                                       hit_sim,
                                       y_cdf,
                                       spe_acc,
                                       _chunk_seed(seed, k, ce, common_random_numbers),
                                       )
            # Group the hits into events
            parts.append(build_events(hits["eventid"],
                                      hits["charge"],
                                      hits["time"],
                                      hits["pmt"],
                                      resolving_time_ns,
                                      time_to_ns,
                                      ))
            # Release memory before the next file
            del hits
            gc.collect()

        # Concatenate all files and save the result
        events = {f: np.concatenate([p[f] for p in parts]) for f in EVENT_FIELDS}
        save_npz(out_path, events, settings)
        results[ce] = events
        if verbose:
            print(f"[{tag} | CE={ce:.4f}] processed {len(chunk_files)} files -> "
                  f"{len(events['area'])} events | RAM {ram_gb():.2f} GB")

    return results


def save_scan_summary(results, path, n_primaries, settings=None):
    """
    Single file with the events of all CE values (keys '<CE tag>_<field>'), the number of
    generated primaries and the scan settings: it is enough to redo the whole analysis
    without the Geant4 files and without the hitlet simulator.
    """
    # CE values and normalisation stored explicitly to rebuild everything when loading
    arrays = {"ce_values": np.array(sorted(results), dtype=float),
              "n_primaries": np.array(int(n_primaries)),
              }
    for ce, events in results.items():
        for f in EVENT_FIELDS:
            arrays[f"{ce_to_tag(ce)}_{f}"] = events[f]
    save_npz(path, arrays, settings or {})


def load_scan_summary(path, settings=None):
    """
    Read a file written by save_scan_summary.
    Returns ({ce: events}, n_primaries), or None if missing / made with other settings.
    """
    arrays = load_npz(path, settings)
    if arrays is None:
        return None
    # Rebuild the per-CE event dictionaries
    events = {float(ce): {f: arrays[f"{ce_to_tag(ce)}_{f}"] for f in EVENT_FIELDS}
              for ce in arrays["ce_values"]}
    return events, int(arrays["n_primaries"])


def run_thinning_check(chunk_files, ce_high, ce_low, hit_sim, y_cdf, spe_acc,
                       resolving_time_ns, time_to_ns=1e9, seed=42, n_chunks=3):
    """
    Validation: removing surviving hits with probability 1 - ce_low / ce_high from a
    CE = ce_high simulation should reproduce a direct CE = ce_low simulation.
    Returns (events_thinned, events_direct).
    """
    # Independent generator for the thinning
    rng = np.random.default_rng(seed)
    thinned, direct = [], []
    for k, chunk in enumerate(chunk_files[:n_chunks]):
        # High-CE simulation, then random removal of hits
        hits = simulate_chunk_hits(chunk, ce_high, hit_sim, y_cdf, spe_acc, seed + k)
        n_per_primary = ak.num(hits["charge"])
        keep = rng.random(int(ak.sum(n_per_primary))) < ce_low / ce_high
        keep = ak.unflatten(keep, n_per_primary)
        thinned.append(build_events(hits["eventid"],
                                    hits["charge"][keep],
                                    hits["time"][keep],
                                    hits["pmt"][keep],
                                    resolving_time_ns,
                                    time_to_ns,
                                    ))
        # Direct low-CE simulation of the same file
        hits = simulate_chunk_hits(chunk, ce_low, hit_sim, y_cdf, spe_acc, seed + k + 12_345)
        direct.append(build_events(hits["eventid"],
                                   hits["charge"],
                                   hits["time"],
                                   hits["pmt"],
                                   resolving_time_ns,
                                   time_to_ns,
                                   ))
    # Merge the files of each sample
    merge = lambda parts: {f: np.concatenate([p[f] for p in parts]) for f in EVENT_FIELDS}
    return merge(thinned), merge(direct)


# ============================================================
# MC combination (with / without the 4.4 MeV gamma)
# ============================================================
def event_mask(events, min_area_pe, min_contributing_pmt):
    """Selection cuts, identical to those applied to the data."""
    return (events["area"] >= min_area_pe) & (events["n_pmt"] >= min_contributing_pmt)


def combined_histogram(events_wo, events_wc, n_primaries_wo, n_primaries_wc,
                       fraction_with_gamma, n_bins, area_range, min_area_pe,
                       min_contributing_pmt):
    """
    Weighted area histogram of the combined MC sample.

    Each event is weighted by fraction / n_primaries of its sample, so the result
    represents a source emitting the 4.4 MeV gamma together with the neutron in a
    fraction 'fraction_with_gamma' of the decays, independently of how many
    primaries were simulated in each sample. Weights are rescaled by the total
    number of primaries to keep them of order one.

    Returns (bin centres, sum of weights, sum of squared weights).
    """
    # Total number of simulated primaries (overall normalisation)
    n_total = n_primaries_wo + n_primaries_wc
    # Per-event weight of each sample
    w_wo = (1.0 - fraction_with_gamma) / n_primaries_wo * n_total
    w_wc = fraction_with_gamma / n_primaries_wc * n_total

    # Plain histograms of the selected events
    sel_wo = event_mask(events_wo, min_area_pe, min_contributing_pmt)
    sel_wc = event_mask(events_wc, min_area_pe, min_contributing_pmt)
    h_wo, edges = np.histogram(events_wo["area"][sel_wo], bins=n_bins, range=area_range)
    h_wc, _ = np.histogram(events_wc["area"][sel_wc], bins=n_bins, range=area_range)

    # Weighted sum and its variance (sum of squared weights)
    sum_w = w_wo * h_wo + w_wc * h_wc
    sum_w2 = w_wo**2 * h_wo + w_wc**2 * h_wc
    centers = 0.5 * (edges[1:] + edges[:-1])
    return centers, sum_w, sum_w2


# ============================================================
# MC fit: starting values and scan over CE
# ============================================================
def mc_start_values(data_values, n_peaks, ce, ce_data_guess, amplitude_norm,
                    previous=None, peak_window=0.3, other_peak_window=None,
                    matched=("mu1", "mu2")):
    """
    Starting values and limits of the MC fit at a given CE.

    Peak positions are scaled as CE / ce_data_guess (area ~ CE) starting from the
    data fit; amplitudes are scaled to the MC normalisation. If 'previous'
    = (values, ce_prev) of a successful fit is given, it is used as warm start.

    The matched peaks ('matched') get the window +/- peak_window around the expected
    position. The other peaks (high-area components, not used in the matching) describe
    the MC tail, whose shape need not follow the data: a too narrow window pins them on
    the upper limit, which stops Migrad with EDM above tolerance and invalidates the fit.
    Their window is therefore asymmetric (if other_peak_window is given):
        lower limit: mu_exp * (1 - peak_window), and never below the expected position of
                     the highest matched peak (they must not slide under it and take its area);
        upper limit: mu_exp * (1 + other_peak_window).
    """
    # Expected scaling of the peak positions with respect to the data
    scale = ce / ce_data_guess
    p0 = dict(data_values)
    # Amplitudes: data rates -> MC weighted counts
    for i in range(1, n_peaks + 1):
        p0[f"A{i}"] = data_values[f"A{i}"] * amplitude_norm
        p0[f"mu{i}"] = data_values[f"mu{i}"] * scale
    # No residual background in the MC
    p0["c"] = 0.0

    # Warm start from the previous CE value (positions rescaled to the new CE)
    if previous is not None:
        prev_values, prev_ce = previous
        for i in range(1, n_peaks + 1):
            p0[f"mu{i}"] = prev_values[f"mu{i}"] * ce / prev_ce
            p0[f"A{i}"] = prev_values[f"A{i}"]
        for name in ("sigma_th", "mu_th", "s", "o"):
            p0[name] = prev_values[name]

    # Limits: amplitudes positive, peaks inside a window around the expected position
    limits = {}
    # Expected position of the highest matched peak: floor for the unmatched ones
    matched_exp = [data_values[m] * scale for m in matched if m in data_values]
    floor = max(matched_exp) if matched_exp else -np.inf
    for i in range(1, n_peaks + 1):
        limits[f"A{i}"] = (0.0, 50.0 * max(p0[f"A{i}"], 1.0))
        mu_exp = data_values[f"mu{i}"] * scale
        lower, upper = mu_exp * (1 - peak_window), mu_exp * (1 + peak_window)
        if other_peak_window is not None and f"mu{i}" not in matched:
            lower = max(lower, floor)
            upper = mu_exp * (1 + other_peak_window)
        limits[f"mu{i}"] = (lower, upper)
        # Keep the starting value inside its limits
        p0[f"mu{i}"] = float(np.clip(p0[f"mu{i}"], *limits[f"mu{i}"]))
    # Shared shape parameters
    limits.update(sigma_th=(0.1, 50.0),
                  mu_th=(-50.0, 50.0),
                  s=(1e-3, 50.0),
                  o=(1e-3, 200.0),
                  )
    # Keep the shared starting values inside their limits too
    for name in ("sigma_th", "mu_th", "s", "o"):
        p0[name] = float(np.clip(p0[name], *limits[name]))
    return p0, limits


def fit_combined_mc_scan(mc_events, n_primaries, ce_values, fraction_with_gamma,
                         data_result, data_y_sum, model, n_peaks, match_params,
                         ce_data_guess, n_bins, area_range, min_area_pe,
                         min_contributing_pmt, peak_window=0.3, other_peak_window=None,
                         verbose=True):
    """
    Combine with/without-gamma MC and fit the spectrum at every CE.

    mc_events   : {'without_gamma': {ce: events}, 'with_gamma': {ce: events}}
    n_primaries : {'without_gamma': N, 'with_gamma': N}
    Returns {ce: dict(x, sum_w, sum_w2, result, peak_ok)}.
    """
    fits, previous = {}, None
    for ce in sorted(ce_values):
        # Weighted combined histogram at this CE
        x, sum_w, sum_w2 = combined_histogram(mc_events["without_gamma"][ce],
                                              mc_events["with_gamma"][ce],
                                              n_primaries["without_gamma"],
                                              n_primaries["with_gamma"],
                                              fraction_with_gamma,
                                              n_bins,
                                              area_range,
                                              min_area_pe,
                                              min_contributing_pmt,
                                              )
        # MC / data normalisation, used to scale the starting amplitudes
        norm = sum_w[x >= min_area_pe].sum() / data_y_sum
        p0, limits = mc_start_values(data_result.values,
                                     n_peaks,
                                     ce,
                                     ce_data_guess,
                                     norm,
                                     previous=previous,
                                     peak_window=peak_window,
                                     other_peak_window=other_peak_window,
                                     matched=tuple(match_params),
                                     )
        # Poisson fit of the weighted histogram (flat term fixed to zero)
        result = fit_spectrum(x,
                              sum_w,
                              model,
                              p0,
                              limits=limits,
                              y_var=sum_w2,
                              cost_type="scaled_poisson",
                              fixed=("c",),
                              x_min=min_area_pe,
                              minos_params=match_params,
                              )
        # Peak-by-peak reliability flags
        peak_ok = {name: peak_is_reliable(result, name) for name in match_params}
        fits[ce] = dict(x=x, sum_w=sum_w, sum_w2=sum_w2, result=result, peak_ok=peak_ok)

        # Warm start only from fits where all matched peaks are reliable
        if all(peak_ok.values()):
            previous = (result.values, ce)

        if verbose:
            peaks = ", ".join(f"{n}={result.values[n]:.2f}+/-{result.errors[n]:.2f}"
                              for n in match_params)
            print(f"CE={ce:.4f} | {result.summary()} | {peaks} | ok={peak_ok}")
    return fits


# ============================================================
# Fraction of neutrons emitted with the 4.4 MeV gamma
# ============================================================
def area_ratio(result, num="A1", den="A2"):
    """
    Ratio of two peak integrals and its error.

    In this model A_i is already the integral of peak i (normal() is area-normalised),
    so no sigma * sqrt(2 pi) factor is needed. The error uses the full covariance,
    including the A1-A2 correlation.
    """
    a, b = result.values[num], result.values[den]
    ratio = a / b
    cov = result.minuit.covariance if result.minuit is not None else None
    # No covariance available -> undefined error
    if cov is None:
        return ratio, float("nan")
    # Relative variance of a / b: (da/a)^2 + (db/b)^2 - 2 cov(a, b) / (a b)
    rel_var = (cov[num, num] / a**2
               + cov[den, den] / b**2
               - 2.0 * cov[num, den] / (a * b)
               )
    return ratio, float(abs(ratio) * np.sqrt(max(rel_var, 0.0)))


def scan_fraction(events_wo, events_wc, n_primaries_wo, n_primaries_wc, fractions,
                  ce, data_result, data_y_sum, model, n_peaks, ce_data_guess,
                  n_bins, area_range, min_area_pe, min_contributing_pmt,
                  ratio_params=("A1", "A2"), peak_window=0.3, other_peak_window=None,
                  verbose=True):
    """
    Fit the combined MC spectrum at one CE for several values of the with-gamma
    fraction and return the ratio of the two peak integrals for each of them.

    Returns dict(fraction, ratio, ratio_err, ok, results) (arrays sorted by fraction).
    """
    # Peak positions belonging to the two amplitudes (A1 -> mu1, ...): they are never dropped
    mu_params = tuple("mu" + a[1:] for a in ratio_params)
    out = dict(fraction=[], ratio=[], ratio_err=[], ok=[], results=[])
    previous = None

    for fraction in sorted(fractions):
        # Weighted combined histogram for this fraction
        x, sum_w, sum_w2 = combined_histogram(events_wo,
                                              events_wc,
                                              n_primaries_wo,
                                              n_primaries_wc,
                                              fraction,
                                              n_bins,
                                              area_range,
                                              min_area_pe,
                                              min_contributing_pmt,
                                              )
        # Starting values from the data fit, then warm start from the previous fraction
        norm = sum_w[x >= min_area_pe].sum() / data_y_sum
        p0, limits = mc_start_values(data_result.values,
                                     n_peaks,
                                     ce,
                                     ce_data_guess,
                                     norm,
                                     previous=previous,
                                     peak_window=peak_window,
                                     other_peak_window=other_peak_window,
                                     matched=mu_params,
                                     )
        # Same fit as the CE scan (scaled Poisson, flat term fixed to zero)
        result = fit_spectrum(x,
                              sum_w,
                              model,
                              p0,
                              limits=limits,
                              y_var=sum_w2,
                              cost_type="scaled_poisson",
                              fixed=("c",),
                              x_min=min_area_pe,
                              minos_params=mu_params,
                              )
        # Both peaks must be reliable for the ratio to be usable
        ok = all(peak_is_reliable(result, mu) for mu in mu_params)
        ratio, ratio_err = area_ratio(result, *ratio_params)
        if ok:
            previous = (result.values, ce)

        # Store the point
        out["fraction"].append(float(fraction))
        out["ratio"].append(ratio)
        out["ratio_err"].append(ratio_err)
        out["ok"].append(ok)
        out["results"].append(result)
        if verbose:
            print(f"f_gamma = {fraction:.3f} | {ratio_params[0]}/{ratio_params[1]} = "
                  f"{ratio:.4f} +/- {ratio_err:.4f} | ok = {ok} | {result.summary()}")

    # Arrays for the numeric fields
    for key in ("fraction", "ratio", "ratio_err", "ok"):
        out[key] = np.asarray(out[key])
    return out


def ratio_vs_fraction(f, a, b, d):
    """
    Expected dependence of the area ratio on the with-gamma fraction f.

    The combined histogram is linear in f, h = (1 - f) h_wo + f h_wc, so (for a stable fit)
    each peak integral is linear in f too: A_i = alpha_i + (beta_i - alpha_i) f.
    Dividing numerator and denominator by (beta_2 - alpha_2) gives R = (a + b f) / (d + f),
    with d ~ 0 because the without-gamma sample has (almost) no 4.4 MeV peak.
    """
    return (a + b * f) / (d + f)


def fraction_from_ratio(scan, r_data, r_data_err):
    """
    Fraction for which the MC area ratio equals the data one.

    R(f) = (a + b f) / (d + f) is fitted to the reliable scan points and inverted:
    f = (a - R d) / (R - b). The error combines the data error and the MC error of the
    ratio at the crossing (taken from the single fits, NOT reduced by the number of scan
    points: all points use the same MC events, so they are fully correlated).
    """
    from scipy.optimize import curve_fit

    # Reliable points only
    sel = scan["ok"] & np.isfinite(scan["ratio_err"]) & (scan["ratio_err"] > 0)
    f, r, r_err = scan["fraction"][sel], scan["ratio"][sel], scan["ratio_err"][sel]
    if len(f) < 4:
        return None

    # Starting values with d = 0: R = a / f + b is linear in 1 / f
    a0, b0 = np.polyfit(1.0 / f, r, 1)
    coef, cov = curve_fit(ratio_vs_fraction,
                          f,
                          r,
                          p0=(a0, b0, 0.0),
                          sigma=r_err,
                          absolute_sigma=True,
                          maxfev=20_000,
                          )
    a, b, d = coef

    # Inversion at the data value
    f_best = (a - r_data * d) / (r_data - b)
    # Local slope dR/df at the crossing
    slope = (b * d - a) / (d + f_best) ** 2
    # MC error of the ratio at the crossing (interpolated between scan points)
    r_err_mc = float(np.interp(f_best, f, r_err))

    # Error contributions on f from data and MC
    err_data = abs(r_data_err / slope)
    err_mc = abs(r_err_mc / slope)
    return dict(f_best=float(f_best),
                f_err=float(np.hypot(err_data, err_mc)),
                f_err_data=float(err_data),
                f_err_mc=float(err_mc),
                coef=dict(a=float(a), b=float(b), d=float(d)),
                in_range=bool(f.min() <= f_best <= f.max()),
                r_data=float(r_data),
                r_data_err=float(r_data_err),
                )


def plot_fraction_scan(ax, scan, match, ratio_label="A1 / A2", reference=None,
                       reference_label="reference"):
    """Area ratio vs with-gamma fraction (MC), data value, best fraction and (optional) reference value."""
    ok = scan["ok"]
    # Reliable and rejected MC points
    ax.errorbar(scan["fraction"][ok], scan["ratio"][ok], yerr=scan["ratio_err"][ok],
                fmt="o", capsize=3, color="C0", label="MC fit")
    if (~ok).any():
        ax.plot(scan["fraction"][~ok], scan["ratio"][~ok], "x", color="gray", label="MC fit (rejected)")

    if match is not None:
        # Data value with its band
        ax.axhline(match["r_data"], color="k", ls=":", label=f"Data: {match['r_data']:.3f}")
        ax.axhspan(match["r_data"] - match["r_data_err"],
                   match["r_data"] + match["r_data_err"],
                   color="k",
                   alpha=0.1,
                   )
        # Fitted R(f) and crossing
        grid = np.linspace(scan["fraction"].min(), scan["fraction"].max(), 200)
        ax.plot(grid, ratio_vs_fraction(grid, **match["coef"]), color="C0", lw=1,
                label="R(f) = (a + b f) / (d + f)")
        ax.axvline(match["f_best"], color="C3", ls="--",
                   label=f"f_best = {match['f_best']:.3f} $\\pm$ {match['f_err']:.3f}")
        ax.axvspan(match["f_best"] - match["f_err"],
                   match["f_best"] + match["f_err"],
                   color="C3",
                   alpha=0.15,
                   )

    # Reference value of the fraction (e.g. from a previous analysis)
    if reference is not None:
        ax.axvline(reference, color="k", ls="-.", label=f"{reference_label}: {reference:.2f}")

    ax.set_xlabel("Fraction with 4.4 MeV gamma (= 1 - weight w/o gamma)")
    ax.set_ylabel(f"Area ratio {ratio_label}")
    ax.grid(alpha=0.3)
    ax.legend()


# ============================================================
# CE matching
# ============================================================
def ce_best_from_peaks(ce, q, q_err, q_data, q_data_err, with_offset=True):
    """
    Fit Q(CE) and invert it at the data peak position.

    with_offset = True  : Q = a + b * CE (weighted linear fit)
    with_offset = False : Q = b * CE     (proportionality)
    Returns dict(ce_best, ce_err, coef, cov, chi2, ndof), or None if too few points.
    """
    ce, q, q_err = (np.asarray(v, dtype=float) for v in (ce, q, q_err))
    weights = 1.0 / q_err**2

    if with_offset:
        # Need at least 3 points to have one degree of freedom
        if len(ce) < 3:
            return None
        # Weighted least squares: polyfit uses w = 1 / sigma; returns [b, a]
        (b, a), cov = np.polyfit(ce, q, 1, w=1.0 / q_err, cov="unscaled")
        # Inversion at the data value
        ce_best = (q_data - a) / b
        # Error propagation: derivatives w.r.t. (b, a) and q_data
        grad = np.array([-ce_best / b, -1.0 / b])
        var = grad @ cov @ grad + (q_data_err / b) ** 2
        model_q = a + b * ce
        coef = dict(a=float(a), b=float(b))
        n_par = 2
    else:
        # Need at least 2 points to have one degree of freedom
        if len(ce) < 2:
            return None
        # Analytic weighted fit of a line through the origin
        b = np.sum(weights * q * ce) / np.sum(weights * ce**2)
        var_b = 1.0 / np.sum(weights * ce**2)
        cov = np.array([[var_b]])
        ce_best = q_data / b
        var = (q_data_err / b) ** 2 + (ce_best / b) ** 2 * var_b
        model_q = b * ce
        coef = dict(a=0.0, b=float(b))
        n_par = 1

    # Goodness of the linear description
    chi2 = float(np.sum(weights * (q - model_q) ** 2))
    return dict(ce_best=float(ce_best),
                ce_err=float(np.sqrt(var)),
                coef=coef,
                cov=np.asarray(cov).tolist(),
                chi2=chi2,
                ndof=int(len(ce) - n_par),
                )


def match_ce_scan(mc_fits, data_result, match_params, min_points=4):
    """
    Peak position vs CE and CE_best for each matched peak.

    Returns {mu_name: dict(ce, q, q_err, rejected, q_data, q_data_err, linear, proportional)}.
    """
    out = {}
    for mu_name in match_params:
        # Accepted / rejected CE values for this peak
        good = [ce for ce in sorted(mc_fits) if mc_fits[ce]["peak_ok"][mu_name]]
        bad = [ce for ce in sorted(mc_fits) if not mc_fits[ce]["peak_ok"][mu_name]]
        # MC peak positions with their errors
        q = np.array([peak_value(mc_fits[ce]["result"], mu_name)[0] for ce in good])
        q_err = np.array([peak_value(mc_fits[ce]["result"], mu_name)[1] for ce in good])
        # Data peak position
        q_data, q_data_err = peak_value(data_result, mu_name)
        entry = dict(ce=good,
                     q=q.tolist(),
                     q_err=q_err.tolist(),
                     rejected=bad,
                     q_data=q_data,
                     q_data_err=q_data_err,
                     linear=None,
                     proportional=None,
                     )
        # Matching only with enough reliable points
        if len(good) >= min_points:
            entry["linear"] = ce_best_from_peaks(good, q, q_err, q_data, q_data_err, True)
            entry["proportional"] = ce_best_from_peaks(good, q, q_err, q_data, q_data_err, False)
        out[mu_name] = entry
    return out


def combine_ce_estimates(estimates):
    """Weighted mean of independent CE estimates [(value, error), ...] with its chi2."""
    vals = np.array([v for v, _ in estimates], dtype=float)
    errs = np.array([e for _, e in estimates], dtype=float)
    w = 1.0 / errs**2
    mean = np.sum(w * vals) / np.sum(w)
    # chi2 tells whether the estimates are mutually compatible
    chi2 = float(np.sum(w * (vals - mean) ** 2))
    return dict(ce_best=float(mean),
                ce_err=float(np.sqrt(1.0 / np.sum(w))),
                chi2=chi2,
                ndof=len(vals) - 1,
                )


# ============================================================
# Data / MC comparison of the event observables (n_pmt, n_hits)
# ============================================================
def strax_min_hits(st, run_id, default=None):
    """
    Value of event_min_hits_nv used by the events_nv plugin of this context.

    strax keeps an nVETO event only if at least this many hitlets fall inside the
    resolving time; the MC has no such condition, so it is emulated with n_pmt >= N.
    """
    try:
        # Plugin as configured for this run (context options included)
        plugin = st.get_single_plugin(run_id, "events_nv")
        return int(plugin.config["event_min_hits_nv"])
    except Exception as err:
        # Fall back to the user value if the context cannot be queried
        print(f"event_min_hits_nv not read from the context ({err!r}): using {default}")
        return default


def _data_hist2d_runs(st, runs, y_edges, area_edges, min_area_pe, target="events_nv"):
    """
    2D histograms (area, field) of a list of runs for every field in y_edges
    ({field: edges}), with the area cut only, and the total live time.
    """
    # Load the needed columns once for all the observables
    events = st.get_array(list(runs), targets=target, keep_columns=["area", *y_edges])
    sel = events["area"] >= min_area_pe
    counts = {}
    for name, edges in y_edges.items():
        counts[name], _, _ = np.histogram2d(events["area"][sel], events[name][sel],
                                            bins=(area_edges, edges))
    livetime = sum(run_livetime_s(st, r, target) for r in runs)
    return counts, livetime


def data_hist2d(st, ambe_runs, background_runs, y_edges, area_edges, min_area_pe,
                target="events_nv"):
    """
    Background-subtracted rate histograms in (area, field) [Hz / bin] with their variance,
    for every field in y_edges ({field: edges}). Returns {field: (h, var)}.

    No cut on the number of PMTs is applied, so the effect of that cut can be studied.
    """
    n_ambe, t_ambe = _data_hist2d_runs(st, ambe_runs, y_edges, area_edges, min_area_pe, target)
    n_bkg, t_bkg = _data_hist2d_runs(st, background_runs, y_edges, area_edges, min_area_pe, target)
    out = {}
    for name in y_edges:
        # Rate difference and Poisson variance of the difference
        out[name] = (n_ambe[name] / t_ambe - n_bkg[name] / t_bkg,
                     n_ambe[name] / t_ambe**2 + n_bkg[name] / t_bkg**2)
    return out


def mc_hist2d(events_wo, events_wc, n_primaries_wo, n_primaries_wc, fraction_with_gamma,
              y_field, area_edges, y_edges, min_area_pe, min_hits_emulation=None):
    """
    Weighted (area, y_field) histogram of the combined MC and its variance (sum of w^2).

    Same weights as combined_histogram(). If min_hits_emulation = N, only events with
    n_pmt >= N are kept, emulating the strax coincidence condition (>= N hitlets).
    """
    # Per-event weight of each sample (same normalisation as combined_histogram)
    n_total = n_primaries_wo + n_primaries_wc
    weights = ((1.0 - fraction_with_gamma) / n_primaries_wo * n_total,
               fraction_with_gamma / n_primaries_wc * n_total)

    h = np.zeros((len(area_edges) - 1, len(y_edges) - 1))
    var = np.zeros_like(h)
    for events, w in zip((events_wo, events_wc), weights):
        # Area cut and (optional) emulated strax coincidence
        sel = events["area"] >= min_area_pe
        if min_hits_emulation is not None:
            sel &= events["n_pmt"] >= min_hits_emulation
        counts, _, _ = np.histogram2d(events["area"][sel], events[y_field][sel],
                                      bins=(area_edges, y_edges))
        # Weighted counts and sum of squared weights
        h += w * counts
        var += w**2 * counts
    return h, var


def slice_distribution(h, var, area_edges, area_range):
    """
    Distribution of the y observable for events with area inside area_range,
    normalised to unit sum (normalisation uncertainty neglected).
    """
    # Area bins whose centre falls in the window
    centers = 0.5 * (area_edges[1:] + area_edges[:-1])
    sel = (centers >= area_range[0]) & (centers < area_range[1])
    y, y_var = h[sel].sum(axis=0), var[sel].sum(axis=0)
    total = y.sum()
    if total <= 0:
        return np.zeros_like(y), np.zeros_like(y)
    return y / total, np.sqrt(y_var) / total


def cut_efficiency(h, var, y_edges, y_min, min_significance=3.0):
    """
    Fraction of events with y >= y_min in every area bin, with its error.

    S = events passing, F = events failing are independent sums, so
    eps = S / (S + F) and var(eps) = [(1 - eps)^2 var(S) + eps^2 var(F)] / (S + F)^2.
    Area bins whose (background-subtracted) content is below min_significance standard
    deviations are left undefined (NaN).
    """
    # y bins above / below the cut (identified by their centre, integer observables
    # should use half-integer edges, e.g. np.arange(-0.5, 121))
    passing = 0.5 * (y_edges[1:] + y_edges[:-1]) >= y_min
    s, s_var = h[:, passing].sum(axis=1), var[:, passing].sum(axis=1)
    f, f_var = h[:, ~passing].sum(axis=1), var[:, ~passing].sum(axis=1)
    total = s + f
    # Efficiency defined only where the (subtracted) total is positive
    eps = np.full(len(total), np.nan)
    err = np.full(len(total), np.nan)
    # Only area bins with a significant content
    ok = total > min_significance * np.sqrt(s_var + f_var)
    eps[ok] = s[ok] / total[ok]
    err[ok] = np.sqrt((1 - eps[ok])**2 * s_var[ok] + eps[ok]**2 * f_var[ok]) / total[ok]
    return eps, err


def mean_profile(h, var, y_edges, min_significance=3.0):
    """
    Mean of the y observable in every area bin, with its error (from the bin variances).
    Area bins with a content below min_significance standard deviations are left NaN.
    """
    yc = 0.5 * (y_edges[1:] + y_edges[:-1])
    total = h.sum(axis=1)
    mean = np.full(len(total), np.nan)
    err = np.full(len(total), np.nan)
    # Only area bins with a significant content
    ok = total > min_significance * np.sqrt(var.sum(axis=1))
    mean[ok] = (h[ok] * yc).sum(axis=1) / total[ok]
    # d(mean)/d(h_j) = (y_j - mean) / total, bins treated as independent
    err[ok] = np.sqrt((var[ok] * (yc - mean[ok, None])**2).sum(axis=1)) / total[ok]
    return mean, err


def shape_chi2(d, d_err, m, m_err):
    """chi2 between two normalised distributions (bins with zero error skipped)."""
    var = d_err**2 + m_err**2
    ok = var > 0
    chi2 = float(np.sum((d[ok] - m[ok])**2 / var[ok]))
    # One constraint from the common normalisation
    return chi2, int(ok.sum()) - 1


# ============================================================
# Checks of the MC chain
# ============================================================
# Energy of the gamma from the first excited state of 12C (AmBe: 9Be(a, n)12C*)
AMBE_GAMMA_KEV = 4438.9
# nVETO PMT ids, same selection as hit_sim.cut_nveto_data
NV_PMT_RANGE = (2000, 2200)


def report_checks(title, checks):
    """
    Print a table of checks and return True if none of them failed.

    checks: list of (name, expected, found, status) with status 'PASS', 'WARN' or 'FAIL'.
    """
    print(f"===== {title}")
    for name, expected, found, status in checks:
        print(f"  [{status:^4}] {name}\n         expected: {expected}\n         found:    {found}")
    n_fail = sum(status == "FAIL" for *_, status in checks)
    n_warn = sum(status == "WARN" for *_, status in checks)
    print(f"  -> {len(checks)} checks: {n_fail} FAIL, {n_warn} WARN")
    return n_fail == 0


def check_cache_against_root(chunk_files, root_files, primaries_per_file, separate_ids,
                             tree_name="events"):
    """
    Compare every parquet cache file with the .root file it should be a copy of.

    Independent of the source records: the .root file is opened and, per file, the number of
    entries, the eventid list (after the offset) and the number of PMT hits of every
    primary are compared with the parquet file.
    Returns one dict per file (file_index, root, chunk, n_root, n_cache, hits_root, hits_cache,
    ok, problem).
    """
    import uproot

    if len(chunk_files) != len(root_files):
        raise ValueError(f"{len(chunk_files)} cache files for {len(root_files)} .root files")
    rows = []
    for (file_index, root_path), chunk_path in zip(root_files, chunk_files):
        # .root side: eventid and number of PMT hits per primary
        with uproot.open(root_path) as root_file:
            tree = root_file[tree_name]
            hit_branch = _pick_branch(set(tree.keys()), G4_BRANCHES["pmthitID"])
            eid_root = tree["eventid"].array(library="np").astype(np.int64)
            hits_root = ak.to_numpy(ak.num(tree[hit_branch].array(), axis=1))
        if separate_ids:
            eid_root = eid_root + primaries_per_file * file_index

        # parquet side: same quantities
        chunk = ak.from_parquet(chunk_path, columns=["eventid", "pmthitID"])
        eid_cache = ak.to_numpy(chunk["eventid"]).astype(np.int64)
        hits_cache = ak.to_numpy(ak.num(chunk["pmthitID"], axis=1))

        # The first difference found is enough to reject the file
        if len(eid_root) != len(eid_cache):
            problem = f"{len(eid_cache)} entries in the cache, {len(eid_root)} in the .root file"
        elif not np.array_equal(eid_root, eid_cache):
            problem = "different eventid"
        elif not np.array_equal(hits_root, hits_cache):
            problem = "different number of PMT hits per primary"
        else:
            problem = ""
        rows.append(dict(file_index=file_index,
                         root=Path(root_path).name,
                         chunk=Path(chunk_path).name,
                         n_root=len(eid_root),
                         n_cache=len(eid_cache),
                         hits_root=int(hits_root.sum()),
                         hits_cache=int(hits_cache.sum()),
                         ok=not problem,
                         problem=problem,
                         ))
    return rows


def _particle_label(particle):
    """Short label of a primary particle given as Geant4 name, bytes or PDG code."""
    if isinstance(particle, bytes):
        particle = particle.decode()
    return {"neutron": "n", 2112: "n", "gamma": "gamma", 22: "gamma"}.get(particle, str(particle))


def _population(types):
    """Population of one event from its primaries, e.g. ['neutron', 'gamma'] -> 'gamma + n'."""
    types = types if isinstance(types, list) else [types]
    labels = sorted(_particle_label(t) for t in types)
    return " + ".join(labels) if labels else "no primary"


def _per_event(values, reduce):
    """One number per event: scalar branches as they are, jagged branches reduced with 'reduce'."""
    if values.ndim > 1:
        values = ak.fill_none(reduce(values), np.nan)
    return ak.to_numpy(values).astype(np.float64)


def read_g4_truth(root_files, primaries_per_file, separate_ids, tree_name="events"):
    """
    Primary particles of every stored Geant4 event, read from the .root files.

    Returns a dict of arrays: g4id (same eventid offset as the cache), population
    ('n', 'gamma + n', ...), e_pri (total energy of the primaries, keV) and the primary
    vertex x, y, z (mm).
    """
    import uproot

    out = dict(g4id=[], population=[], e_pri=[], x=[], y=[], z=[])
    for file_index, root_path in root_files:
        with uproot.open(root_path) as root_file:
            arr = root_file[tree_name].arrays(["eventid", "type_pri", "e_pri", "xp_pri", "yp_pri", "zp_pri"])
        offset = primaries_per_file * file_index if separate_ids else 0
        out["g4id"].append(ak.to_numpy(arr["eventid"]).astype(np.int64) + offset)
        out["population"] += [_population(t) for t in ak.to_list(arr["type_pri"])]
        # e_pri: sum over the primaries if stored per primary; vertex: first primary
        out["e_pri"].append(_per_event(arr["e_pri"], lambda v: ak.sum(v, axis=1)))
        for key, branch in (("x", "xp_pri"), ("y", "yp_pri"), ("z", "zp_pri")):
            out[key].append(_per_event(arr[branch], lambda v: ak.firsts(v, axis=1)))
    return {k: (np.asarray(v) if k == "population" else np.concatenate(v)) for k, v in out.items()}


def read_g4_energy_spectrum(path):
    """
    Read a Geant4 'Spectrum' input file ('unit: MeV', 'spectrum:', then 'energy weight' lines).
    Returns (energy in keV, weight).
    """
    to_kev = {"ev": 1e-3, "kev": 1.0, "mev": 1e3, "gev": 1e6}
    unit, energy, weight = "mev", [], []
    with open(path) as f:
        for line in f:
            text = line.strip()
            low = text.lower()
            if not text or text.startswith("#") or low.startswith("spectrum"):
                continue
            if low.startswith("unit:"):
                unit = low.split(":", 1)[1].strip()
                continue
            e, w = text.split()[:2]
            energy.append(float(e))
            weight.append(float(w))
    return np.asarray(energy) * to_kev[unit], np.asarray(weight)


def expected_spectrum_counts(energy_kev, weight, edges, n_total, shift_kev=0.0):
    """
    Expected counts per bin for n_total primaries drawn from the spectrum (linear interpolation
    between the points of the file), shifted by shift_kev (e.g. + 4.44 MeV when e_pri is the
    sum of neutron and gamma energy). Also returns the expected mean energy.
    """
    # Fine grid over the whole spectrum: normalisation independent of the histogram range
    grid = np.linspace(energy_kev.min(), energy_kev.max(), 20_001)
    pdf = np.interp(grid, energy_kev, weight)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(grid))])
    mean = float(np.sum(0.5 * (grid[1:] * pdf[1:] + grid[:-1] * pdf[:-1]) * np.diff(grid)) / cdf[-1])
    # Probability in every bin of the (shifted) histogram
    cdf_at_edges = np.interp(np.asarray(edges) - shift_kev, grid, cdf, left=0.0, right=cdf[-1])
    return n_total * np.diff(cdf_at_edges) / cdf[-1], mean + shift_kev


def raw_hit_summary(chunk_files, t_prompt_ns, time_to_ns=1e9, pmt_range=NV_PMT_RANGE,
                    time_sample_step=20):
    """
    Raw nVETO PMT hits per primary, from the parquet cache: exactly the input of the hitlet
    simulator, before QE, SPE acceptance and CE.

    Returns a dict with, per primary, g4id, n_prompt / n_delayed (hits before / after
    t_prompt_ns) and t_first_ns (time of the first hit, NaN without hits), plus 't_sample':
    one hit time every 'time_sample_step' (for the time-unit check, without keeping all hits).
    """
    out = dict(g4id=[], n_prompt=[], n_delayed=[], t_first_ns=[], t_sample=[])
    for chunk_path in chunk_files:
        data = ak.from_parquet(chunk_path, columns=["eventid", "pmthitTime", "pmthitID"])
        in_nv = (data["pmthitID"] >= pmt_range[0]) & (data["pmthitID"] < pmt_range[1])
        t = data["pmthitTime"][in_nv] * time_to_ns
        out["g4id"].append(ak.to_numpy(data["eventid"]).astype(np.int64))
        out["n_prompt"].append(ak.to_numpy(ak.sum(t < t_prompt_ns, axis=1)))
        out["n_delayed"].append(ak.to_numpy(ak.sum(t >= t_prompt_ns, axis=1)))
        out["t_first_ns"].append(ak.to_numpy(ak.fill_none(ak.min(t, axis=1), np.nan)).astype(np.float64))
        out["t_sample"].append(ak.to_numpy(ak.flatten(t))[::time_sample_step].astype(np.float64))
        del data, t
        gc.collect()
    return {k: np.concatenate(v) for k, v in out.items()}


def lookup(keys, values, query, fill=np.nan):
    """
    values[i] for keys[i] == query, vectorised (e.g. the primary energy of every MC event
    from its g4id). 'fill' where the query key is missing; strings give an object array.
    """
    keys, values, query = np.asarray(keys), np.asarray(values), np.asarray(query)
    order = np.argsort(keys)
    pos = np.clip(np.searchsorted(keys[order], query), 0, len(keys) - 1)
    found = keys[order][pos] == query
    dtype = object if values.dtype.kind in "OUS" else np.float64
    result = np.full(len(query), fill, dtype=dtype)
    result[found] = values[order][pos[found]]
    return result


# ============================================================
# Plotting
# ============================================================
PEAK_COLORS = ["gray", "red", "blue", "purple", "green"]


def plot_spectrum_fit(x, y, y_err, result, model, n_peaks, title="", ylabel="",
                      peak_labels=None, x_min=None, show_correlation=False):
    """Spectrum, total fit, single peaks and residuals (optionally the correlation matrix)."""
    # Layout: main panel + residuals (+ correlation matrix on the right)
    fig = plt.figure(figsize=(16 if show_correlation else 10, 8))
    n_cols = 3 if show_correlation else 1
    gs = fig.add_gridspec(5, n_cols, hspace=0.05, wspace=0.35)
    ax = fig.add_subplot(gs[:4, :2] if show_correlation else gs[:4, 0])
    ax_res = fig.add_subplot(gs[4:, :2] if show_correlation else gs[4:, 0], sharex=ax)

    # Bins shown: above threshold and with a defined error
    x, y, y_err = (np.asarray(v, dtype=float) for v in (x, y, y_err))
    sel = (y_err > 0) if x_min is None else (x >= x_min) & (y_err > 0)

    # Spectrum and total fit on a fine grid
    ax.step(x[sel], y[sel], where="mid", color="k", lw=1, label="Spectrum")
    xf = np.linspace(x[sel].min(), x[sel].max(), 1000)
    gof = "chi2" if result.cost_type == "lsq" else "D"
    ax.plot(xf,
            model(xf, **result.values),
            color="k",
            lw=1.5,
            label=f"Fit ({gof}/ndof = {result.gof_ndof:.2f})",
            )
    # Single components, with the matched peaks labelled
    peak_labels = peak_labels or {}
    for i, comp in enumerate(peak_components(xf, result.values, n_peaks), start=1):
        name = f"mu{i}"
        # Peaks removed from the fit (zero amplitude) are not drawn
        if name in result.dropped:
            continue
        value, err = peak_value(result, name)
        label = f"{peak_labels.get(name, name)}: {value:.2f} $\\pm$ {err:.2f} PE"
        ax.plot(xf, comp, ls="--", color=PEAK_COLORS[(i - 1) % len(PEAK_COLORS)], label=label)

    # Axes of the main panel
    ax.set_yscale("log")
    positive = y[sel][y[sel] > 0]
    if len(positive):
        ax.set_ylim(0.5 * positive.min(), 3 * positive.max())
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    # x tick labels only on the residual panel (avoids overlapping labels)
    ax.tick_params(labelbottom=False)

    # Normalised residuals with 1 and 2 sigma bands
    residuals = (y[sel] - model(x[sel], **result.values)) / y_err[sel]
    ax_res.plot(x[sel], residuals, ".", color="k")
    ax_res.axhline(0, color="k")
    ax_res.fill_between(ax.get_xlim(), -1, 1, color="gray", alpha=0.3)
    ax_res.fill_between(ax.get_xlim(), -2, 2, color="gray", alpha=0.2)
    ax_res.set_ylim(-5, 5)
    ax_res.set_xlabel("Area [PE]")
    ax_res.set_ylabel("Residuals")

    # Correlation matrix: failed fits show up as +/-1 blocks or empty matrices
    if show_correlation:
        ax_corr = fig.add_subplot(gs[:, 2])
        if result.correlation is not None:
            names = list(result.values)
            im = ax_corr.imshow(result.correlation, vmin=-1, vmax=1, cmap="RdBu_r")
            ax_corr.set_xticks(range(len(names)))
            ax_corr.set_xticklabels(names, rotation=90, fontsize=7)
            ax_corr.set_yticks(range(len(names)))
            ax_corr.set_yticklabels(names, fontsize=7)
            fig.colorbar(im, ax=ax_corr, fraction=0.046)
        ax_corr.set_title("Correlation")
    return fig


def plot_peak_vs_ce(ax, entry, label, use="linear"):
    """Peak position vs CE (MC), data value and CE_best for one peak."""
    # MC points used in the matching
    ce, q, q_err = (np.asarray(entry[k], dtype=float) for k in ("ce", "q", "q_err"))
    ax.errorbar(ce, q, yerr=q_err, fmt="o", capsize=3, color="C0", label="MC fit")

    # Data value with its uncertainty band
    ax.axhline(entry["q_data"], color="k", ls=":", label=f"Data: {entry['q_data']:.2f} PE")
    ax.axhspan(entry["q_data"] - entry["q_data_err"],
               entry["q_data"] + entry["q_data_err"],
               color="k",
               alpha=0.1,
               )

    # Linear trend and CE_best
    match = entry.get(use)
    if match is not None:
        grid = np.linspace(min(ce.min(), match["ce_best"]) - 0.02,
                           max(ce.max(), match["ce_best"]) + 0.02,
                           100,
                           )
        ax.plot(grid, match["coef"]["a"] + match["coef"]["b"] * grid, color="C0", lw=1,
                label=f"Linear fit (chi2/ndof = {match['chi2']:.1f}/{match['ndof']})")
        ax.axvline(match["ce_best"], color="C3", ls="--",
                   label=f"CE_best = {match['ce_best']:.4f} $\\pm$ {match['ce_err']:.4f}")
        ax.axvspan(match["ce_best"] - match["ce_err"],
                   match["ce_best"] + match["ce_err"],
                   color="C3",
                   alpha=0.15,
                   )

    ax.set_xlabel("Collection efficiency (CE)")
    ax.set_ylabel("Charge [PE]")
    ax.set_title(f"{label} peak")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)


def plot_data_vs_mc(x_data, y_data, y_err_data, mc_curves, x_min, title=""):
    """
    Data spectrum (black) with several MC spectra overlaid, each scaled to the data.

    The MC is a histogram of weighted events per simulated primary, the data a rate [Hz];
    the absolute MC normalisation would need the source activity and the live time, so
    each MC spectrum is scaled to the same integral as the data for area >= x_min
    (shape comparison). mc_curves: list of dict(x, sum_w, sum_w2, label, color).
    Returns (figure, {label: scale factor}).
    """
    fig = plt.figure(figsize=(11, 8))
    gs = fig.add_gridspec(5, 1, hspace=0.05)
    ax = fig.add_subplot(gs[:4, 0])
    ax_res = fig.add_subplot(gs[4:, 0], sharex=ax)

    # Data above threshold
    sel_d = x_data >= x_min
    data_sum = y_data[sel_d].sum()
    ax.errorbar(x_data[sel_d], y_data[sel_d], yerr=y_err_data[sel_d], fmt=".", color="k", ms=3,
                label="Data")

    norms = {}
    for curve in mc_curves:
        # Same bins as the data are required for the residuals
        sel = curve["x"] >= x_min
        if not np.allclose(curve["x"][sel], x_data[sel_d]):
            raise ValueError("Data and MC must have the same binning")
        # Scale factor: equal integrals above threshold
        norm = data_sum / curve["sum_w"][sel].sum()
        norms[curve["label"]] = float(norm)
        y_mc = norm * curve["sum_w"][sel]
        y_mc_err = norm * np.sqrt(curve["sum_w2"][sel])
        ax.step(curve["x"][sel], y_mc, where="mid", color=curve["color"], label=curve["label"])

        # Residuals (data - MC) / combined error
        err = np.sqrt(y_err_data[sel_d]**2 + y_mc_err**2)
        ok = err > 0
        ax_res.plot(x_data[sel_d][ok], (y_data[sel_d][ok] - y_mc[ok]) / err[ok], ".",
                    color=curve["color"], ms=4)

    ax.set_yscale("log")
    positive = y_data[sel_d][y_data[sel_d] > 0]
    if len(positive):
        ax.set_ylim(0.5 * positive.min(), 3 * positive.max())
    ax.set_ylabel("Rate per bin [Hz] (MC scaled to the data integral)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    ax.tick_params(labelbottom=False)

    ax_res.axhline(0, color="k")
    ax_res.fill_between(ax.get_xlim(), -2, 2, color="gray", alpha=0.2)
    ax_res.set_ylim(-6, 6)
    ax_res.set_xlabel("Area [PE]")
    ax_res.set_ylabel("(Data - MC) / err")
    ax_res.grid(alpha=0.3)
    return fig, norms


def plot_observable_windows(data_2d, mc_2d, observables, area_edges, windows, mc_label,
                            min_contributing_pmt):
    """
    Unit-normalised distributions of every observable (rows) in every area window (columns),
    data vs MC. Returns (figure, {"<observable> | <window>": dict(chi2, ndof)}).
    """
    chi2_table = {}
    fig, axes = plt.subplots(len(observables), len(windows),
                             figsize=(6 * len(windows), 4.5 * len(observables)), squeeze=False)
    for row, (key, obs) in enumerate(observables.items()):
        centers = 0.5 * (obs["edges"][1:] + obs["edges"][:-1])
        for col, (win_name, win) in enumerate(windows.items()):
            ax = axes[row, col]
            # Unit-normalised distributions in this area window and their shape chi2
            d, d_err = slice_distribution(*data_2d[key], area_edges, win)
            m, m_err = slice_distribution(*mc_2d[key], area_edges, win)
            chi2, ndof = shape_chi2(d, d_err, m, m_err)
            chi2_table[f"{key} | {win_name}"] = dict(chi2=chi2, ndof=ndof)

            # Data points and MC histogram
            ax.errorbar(centers, d, yerr=d_err, fmt=".", color="k", ms=3, label="Data")
            ax.step(centers, m, where="mid", color="C3", label=mc_label)
            # Analysis cut on the number of PMTs
            if key == "n_pmt":
                ax.axvline(min_contributing_pmt - 0.5, color="gray", ls="--", label="PMT cut")
            # Show only the populated range
            filled = np.flatnonzero((d > 0) | (m > 0))
            if len(filled):
                ax.set_xlim(centers[filled[0]] - 1, centers[filled[-1]] + 1)
            ax.set_xlabel(obs["label"])
            ax.set_ylabel("Fraction of events")
            ax.set_title(f"{win_name} ({win[0]:.0f}-{win[1]:.0f} PE): chi2/ndof = {chi2:.0f}/{ndof}")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
    fig.tight_layout()
    return fig, chi2_table


def plot_observables_vs_area(data_2d, mc_2d, observables, area_edges, mc_label,
                             min_area_pe, min_contributing_pmt):
    """PMT-cut efficiency vs area and mean of every observable vs area, data vs MC."""
    area_centers = 0.5 * (area_edges[1:] + area_edges[:-1])
    fig, axes = plt.subplots(1, 1 + len(observables), figsize=(6.5 * (1 + len(observables)), 5))
    styles = (("Data", dict(fmt=".", color="k")),
              (mc_label, dict(fmt="s", color="C3", ms=3)),
              )

    # Fraction of events passing n_pmt >= min_contributing_pmt, per area bin
    for (h, var), (label, style) in zip((data_2d["n_pmt"], mc_2d["n_pmt"]), styles):
        eps, eps_err = cut_efficiency(h, var, observables["n_pmt"]["edges"], min_contributing_pmt)
        axes[0].errorbar(area_centers, eps, yerr=eps_err, label=label, **style)
    axes[0].set_xlim(min_area_pe, 40)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_xlabel("Area [PE]")
    axes[0].set_ylabel(f"Fraction with n_pmt >= {min_contributing_pmt}")
    axes[0].set_title("PMT-cut efficiency")

    # Mean of each observable per area bin
    for ax, key in zip(axes[1:], observables):
        for (h, var), (label, style) in zip((data_2d[key], mc_2d[key]), styles):
            mean, mean_err = mean_profile(h, var, observables[key]["edges"])
            ax.errorbar(area_centers, mean, yerr=mean_err, label=label, **style)
        ax.set_xlabel("Area [PE]")
        ax.set_ylabel(f"Mean {observables[key]['label']}")
        ax.set_title(f"Mean {key} vs area")

    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    return fig


# ============================================================
# Helpers moved from the notebooks
# ============================================================
def save_json(obj, path):
    """Write a JSON file (numpy scalars converted to Python floats)."""
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def check_fraction(current, used):
    """Stop if FRACTION_WITH_GAMMA (current) changed after the MC fits of section 4 (used): they would be stale."""
    if current != used:
        raise RuntimeError(f"FRACTION_WITH_GAMMA = {current}, but the MC fits of section 4 "
                           f"used {used}: rerun section 4 first")


def area_window(result, mu_name, n_sigma=1.0):
    """Area window mu +/- n_sigma * sigma of a fitted peak (sigma^2 = s * mu + o)."""
    mu = result.values[mu_name]
    sigma = np.sqrt(result.values["s"] * mu + result.values["o"])
    return (mu - n_sigma * sigma, mu + n_sigma * sigma)


def closest_key(value, available):
    """Key of 'available' closest to value (float keys read from json / npz)."""
    return min(available, key=lambda c: abs(c - value))


# ============================================================
# Dataset registry (AmBe data / MC configurations)
# ============================================================
# Every entry describes one data/MC configuration (source position, medium, Gd concentration, ...).
# To add a new configuration, copy an entry, change the fields and select it with DATASET_NAME
# in the notebook.
#   medium              : "water" (4-peak model) or "gd" (5-peak model); selects the fit model
#   sim_without_gamma / sim_with_gamma : names of the two Geant4 productions (files <name>_<n>.root)
#   primaries_per_file  : Geant4 primaries per .root file (eventid offset and normalisation)
#   separate_ids        : True if eventid restarts from 0 in every .root file (Pietro/Virginia productions),
#                         False for a single continuous id (Pavel productions)
#   spectrum_without_gamma / spectrum_with_gamma, source_position_mm : neutron spectra (/xe/gun/energyspectrum)
#                         and source position (/xe/gun/center) of the two Geant4 macros (check 2.2 only)
#   comparison_tag      : suffix of the data arrays saved in spectra_comparison/ (x_<tag>.npy, ...)
_SPECTRA = "/home/vmazza/simulations/mc/macros/spectra/neutron"
_SIM_BASE = "/project2/lgrandi/vmazza/simulations/NeutronVeto"

DATASETS = {
    # AmBe at the bottom calibration position CW6d0, pure water
    "AmBe_BottomCW6d0_Water": dict(label="AmBe BottomCW6d0m - Pure water (SR3)",
                                   medium="water",
                                   sim_base_dir=_SIM_BASE,
                                   sim_without_gamma="Water_neutron_AmBe_CW6d0_without_coincidence",
                                   sim_with_gamma="Water_neutron_AmBe_CW6d0_with_coincidence",
                                   primaries_per_file=1_000,
                                   separate_ids=True,
                                   ambe_runs=["080294"],
                                   background_runs="auto",  # background_runs=["080292"]
                                   spectrum_without_gamma=f"{_SPECTRA}/AmBe_wo_gamma.dat",
                                   spectrum_with_gamma=f"{_SPECTRA}/AmBe_gamma_coincidence.dat",
                                   source_position_mm=(383.1, -1186.3, -822.2),
                                   ),

    # AmBe at the bottom calibration position CW6d8, pure water
    "AmBe_BottomCW6d8_Water": dict(label="AmBe BottomCW6d8m - Pure water (SR3)",
                                   medium="water",
                                   sim_base_dir=_SIM_BASE,
                                   sim_without_gamma="Water_neutron_AmBe_CW6d8_without_coincidence",
                                   sim_with_gamma="Water_neutron_AmBe_CW6d8_with_coincidence",
                                   primaries_per_file=1_000,
                                   separate_ids=True,
                                   ambe_runs=[],
                                   background_runs="auto",  # background_runs=["080292"]
                                   spectrum_without_gamma=f"{_SPECTRA}/AmBe_wo_gamma.dat",
                                   spectrum_with_gamma=f"{_SPECTRA}/AmBe_gamma_coincidence.dat",
                                   source_position_mm=(-253.4, -852.1, -1063.0),
                                   ),

    # AmBe at the bottom calibration position CW6d0, Gd 2500 ppm
    "AmBe_BottomCW6d0_GdWater0_1": dict(label="AmBe BottomCW6d0m - Gd 2500 ppm (SR3)",
                                        medium="gd",
                                        sim_base_dir=_SIM_BASE,
                                        sim_without_gamma="GdWater0_1_neutron_AmBe_CW6d0_without_coincidence",
                                        sim_with_gamma="GdWater0_1_neutron_AmBe_CW6d0_with_coincidence",
                                        primaries_per_file=1_000,
                                        separate_ids=True,
                                        ambe_runs=["090525"],
                                        background_runs="auto",  # background_runs=["080292"]
                                        spectrum_without_gamma=f"{_SPECTRA}/AmBe_wo_gamma.dat",
                                        spectrum_with_gamma=f"{_SPECTRA}/AmBe_gamma_coincidence.dat",
                                        source_position_mm=(383.1, -1186.3, -822.2),
                                        ),

    # AmBe at the bottom calibration position CW6d8, Gd 2500 ppm
    "AmBe_BottomCW6d8_GdWater0_1": dict(label="AmBe BottomCW6d8m - Gd 2500 ppm (SR3)",
                                        medium="gd",
                                        sim_base_dir=_SIM_BASE,
                                        sim_without_gamma="GdWater0_1_neutron_AmBe_CW6d8_without_coincidence",
                                        sim_with_gamma="GdWater0_1_neutron_AmBe_CW6d8_with_coincidence",
                                        primaries_per_file=1_000,
                                        separate_ids=True,
                                        ambe_runs=["087881"],
                                        background_runs="auto",  # background_runs=["080292"]
                                        spectrum_without_gamma=f"{_SPECTRA}/AmBe_wo_gamma.dat",
                                        spectrum_with_gamma=f"{_SPECTRA}/AmBe_gamma_coincidence.dat",
                                        source_position_mm=(-253.4, -852.1, -1063.0),
                                        ),
}

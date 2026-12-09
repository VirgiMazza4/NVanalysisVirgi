"""
NV tagging efficiency analysis - v2 (with the v3 capture model, Dec 2026).

Differences with respect to v1 (nv_tagging_efficiency_analysis.py):

1. TPC-NR / NV coincidence re-implemented in numpy (`coincident_nv_dt`): it reproduces
   exactly the strax plugins `coincidence_regions_nv_tagging_gps` + `events_nv_nr_tagged`,
   so the efficiency of any TPC sub-selection is computed directly from the saved pkl files.

2. Capture-time model used for the time-window correction (MODEL):
     'gd_rise' (default): capture rate lambda(t) = lambda_H + lambda_Gd * (1 - exp(-t/tau_th)).
         Capture on H (1/v cross section: sigma*v constant) proceeds at the same rate during the slowing
         down, capture on Gd (resonances at ~0.03 eV) only reaches its full rate once the neutron is thermal.
         tau    : capture time at late times (Gd dependent, ~165 µs at 0 ppm, ~77 µs at 500 ppm GdSO)
         tau_th : thermalisation time (property of the water, same at all concentrations)
         g      : fraction of the capture rate on Gd, g = 1 - tau/TAU_H (TAU_H = capture time without Gd)
         pdf f(t) = lambda(t) exp(-Lambda(t)),  Lambda(t) = t/tau - g*(tau_th/tau)*(1 - exp(-t/tau_th))
         For g = 1 it is (to O(tau_th/tau)) the product form exp(-t/tau)(1 - exp(-t/tau_mod)) of
         ntageff_2sigma with tau_mod = tau_th; for g = 0 (no Gd) it is a pure exponential.
     'convolution' (v2 of Nov 2026): thermalisation (exp, tau_th) convolved with capture (exp, tau),
         f(t) = [exp(-t/tau) - exp(-t/tau_th)] / (tau - tau_th). Its tau_th is ~ g x the gd_rise one.
   tau_th -> 0 gives back the pure exponential of v1 in both cases.
   The fit starts at T_START: |dt| < 0.1 µs is the prompt C-12 gamma that defines the trigger,
   (0.1, 0.5) µs is NV dead time after it. The region (0, T_START) is extrapolated.

3. Background: NV events in the sideband(s) chosen by BKG_NOMINAL ('before' (-1000, -400) µs,
   'after' (1500, 2000) µs, or 'mean' = both pooled). The higher rate after the NR seen in Nov 2026
   comes from TPC triggers failing cut_daq_veto: APPLY_MINIMAL_CUTS adds the minimal cuts to every
   named selection (except 'no_selection').

4. Three estimates are stored for every selection:
     'nv_tagging_efficiency_old'    : v1 method (same legacy fit, pure exponential), corrected error
     'nv_tagging_efficiency'        : NEW, raw efficiency in ROI x eps(tau, tau_th)
     'nv_tagging_efficiency_direct' : direct count in [T_START, 250] µs, model only for [0, T_START]

5. Fixed: statistical error of the corrected efficiency, error of the capture spectrum.
"""

import datetime
import os
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import PercentFormatter
from scipy.stats import expon, uniform, binom
from scipy.special import factorial
from iminuit import Minuit, cost

try:
    from xenonnt_plot_style import XENONPlotStyle as xps
except ImportError:
    xps = None


def silence_warnings():
    """Hide deprecation warnings (pyparsing/matplotlib mathtext, ...) and harmless numeric warnings."""
    warnings.filterwarnings('ignore', category=DeprecationWarning)
    warnings.filterwarnings('ignore', category=PendingDeprecationWarning)
    warnings.filterwarnings('ignore', message='.*deprecated.*')
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    warnings.filterwarnings('ignore', message='.*layout.*', category=UserWarning)
    try:
        from pyparsing.warnings import PyparsingDeprecationWarning
        warnings.filterwarnings('ignore', category=PyparsingDeprecationWarning)
    except ImportError:
        pass


silence_warnings()

LOCAL_TIMEZONE = datetime.datetime.now(datetime.timezone.utc).astimezone().tzinfo

# ---------------------------------------------------------------------------
# Analysis configuration (times in µs). Can be changed from the notebook (nv.T_START = ...).
# ---------------------------------------------------------------------------
OFFSET = -1000                  # start of the long coincidence window wrt NR S1
WINDOW_LENGTH = 3000            # length of the long coincidence window
ROI = (30, 630)                 # signal region used for the raw efficiency
REF = (1500, 2000)              # background sideband AFTER the NR (signal negligible)
REF_V1 = (-1000, -400)          # background sideband BEFORE the NR (v1 choice)
BKG_NOMINAL = 'mean'            # background used: 'after' (REF), 'before' (REF_V1), 'mean' (both pooled)
SCIENCE_VETO = (0, 250)         # NV veto window used in science data
AREA_THRESHOLDS = np.arange(5, 26, 1)
DEAD_TIME = (0.1, 0.5)          # NV dead time after the prompt C-12 gamma event (for plots)
APPLY_MINIMAL_CUTS = True       # add minimal_cuts (cut_daq_veto, ...) to every named selection but 'no_selection'

MODEL = 'gd_rise'               # capture-time model: 'gd_rise' or 'convolution' (see module docstring)
TAU_H = 165.0                   # µs, capture time without Gd (0 ppm), used for g = 1 - tau/TAU_H (gd_rise)
T_START = 0.5                   # start of the capture-time fit (nominal: lowest t_start with a good fit)
FIT_FULL_WINDOW = True          # fit the whole window: PRE_WINDOW + [T_START, T_END) with a free background constant
PRE_WINDOW = (-1000, -10)       # part of the window before the NR used in the fit (prompt gamma region excluded)
T_END = 2000.0                  # end of the capture-time fit (end of the data window)
FIT_AREA_THRESHOLD = 5          # NV area threshold of the events used in the fit [PE]
TAU_LIMITS = (60, 220)          # capture time limits (0 ppm ~ 165 µs, 500 ppm ~ 77 µs)
TAU_TH_LIMITS = (0.5, 10)       # thermalisation time limits
TAU_TH_COMMON = None            # tau_th used when it is not constrained by a dataset (low Gd); None = keep free
G_MIN_FREE = 0.2                # below this Gd fraction g the rise is not measurable: tau_th = TAU_TH_COMMON
TAU_TH_PURE_EXP = 1e-3          # tau_th used to get the pure exponential
TAU_TH_SR3_2500PPM = 3.36       # ntageff_2sigma, BottomCW6d8m 2500 ppm: tau = 25.03, tau_mod = 3.88 µs
T_START_SCAN = (0.5, 1, 2, 3, 5)  # t_start values for the systematic (set by t_start_range in the notebook)
N_EPS_SAMPLES = 100_000
CS1_BINS = (0, 10, 30, 80, 150, 250, 300)

minimal_cuts = ['cut_daq_veto',
                'cut_interaction_exists',
                'cut_run_boundaries',
                'cut_s1_tightcoin_3fold']
basic_cuts = minimal_cuts + ['cut_s1_max_pmt',
                             'cut_s1_single_scatter',
                             'cut_s1_width',
                             'cut_s1_area_fraction_top',
                             'cut_s2_single_scatter',
                             'cut_s2_width',
                             'cut_s1_pattern_top',
                             'cut_s1_pattern_bottom']


# ---------------------------------------------------------------------------
# Plot helpers (XENON style puts legends above the axes: titles must go above them)
# ---------------------------------------------------------------------------
def set_rcparams():
    matplotlib.rcParams['figure.dpi'] = 100
    matplotlib.rcParams['lines.linewidth'] = 2
    matplotlib.rcParams['axes.labelsize'] = 11
    matplotlib.rcParams['xtick.labelsize'] = 11
    matplotlib.rcParams['ytick.labelsize'] = 11
    matplotlib.rcParams['legend.fontsize'] = 11
    matplotlib.rcParams['axes.prop_cycle'] = matplotlib.cycler('color', ["4067b1","B9123E","39a974","ffc74e","6ccef5","8A1859","000000","bfc2c7"])
    #matplotlib.rcParams['patch.linewidth'] = 1.5


def save_figure(name, fig=None, base_path="./figures", dpi=600):

    if fig is None:
        fig = plt.gcf()

    # Ensure base directory exists
    os.makedirs(base_path, exist_ok=True)

    # Create subdirectories
    png_dir = os.path.join(base_path, "png")
    pdf_dir = os.path.join(base_path, "pdf")

    os.makedirs(png_dir, exist_ok=True)
    os.makedirs(pdf_dir, exist_ok=True)

    # Build file paths
    png_path = os.path.join(png_dir, f"{name}.png")
    pdf_path = os.path.join(pdf_dir, f"{name}.pdf")

    # Save files
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")

    if VERBOSE_SAVE:
        print(f"Figure saved to:\n- {png_path}\n- {pdf_path}")


SAVE_FIGURES = True             # every plot of this module is saved with save_figure
VERBOSE_SAVE = False            # print the paths of the saved figures
FIG_DIR = './figures'


def show(fig, name=None):
    """Save (if SAVE_FIGURES and a name is given) and show a figure."""
    if SAVE_FIGURES and name:
        save_figure(re.sub(r'[^A-Za-z0-9_.-]+', '_', name).strip('_'), fig, base_path=FIG_DIR)
    plt.show()


# Colours (note style): v2 fit = purple, v1 = gray, pure exponential = C1, alternatives = C2
COLOR_V2 = 'purple'
COLOR_V1 = 'gray'
COLOR_PURE = 'C1'
COLOR_ALT = 'C2'


def new_figure(rescale=None, dpi=100, figsize=None):
    """figsize (inches) if given, else the XENON rescale. No layout engine: the XENON style switches one on, and it
    moves the axes after legends and titles have been placed above them (overlaps, squashed panels)."""
    if figsize is None:
        w, h = plt.rcParams['figure.figsize']
        figsize = (w, h) if rescale is None else (w * rescale[0], h * rescale[1])
    fig = plt.figure(figsize=figsize, dpi=dpi)
    fig.set_layout_engine('none')
    return fig


def set_title(ax, title, fontsize=13):
    """Axes title placed above the legend when the legend sits on top of the axes."""
    pad = 6
    leg = ax.get_legend()
    if leg is not None:
        fig = ax.figure
        fig.canvas.draw()
        lb, ab = leg.get_window_extent(), ax.get_window_extent()
        if lb.y0 >= ab.y1 - 2:
            pad += (lb.y1 - ab.y1) * 72 / fig.dpi
    ax.set_title(title, pad=pad, fontsize=fontsize)


def legend_top(ax, *args, ncol=1, fontsize=9, **kw):
    """Legend above the axes (centered, no frame); use set_title afterwards to put the title above it."""
    kw.pop('loc', None)
    return ax.legend(*args, loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=ncol, fontsize=fontsize,
                     frameon=False, **kw)


def suptitle_above(fig, text, fontsize=13):
    """Figure title placed above all axes and their (top) legends."""
    fig.canvas.draw()
    h = fig.get_window_extent().height
    top = max([ax.get_window_extent().y1 for ax in fig.axes]
              + [ax.get_legend().get_window_extent().y1 for ax in fig.axes if ax.get_legend() is not None]
              + [ax.title.get_window_extent().y1 for ax in fig.axes if ax.get_title()]
              + [leg.get_window_extent().y1 for leg in fig.legends])
    fig.suptitle(text, fontsize=fontsize, y=top / h + 0.01, va='bottom')


def fig_legend_top(fig, handles, labels, ncol=1, fontsize=9, **kw):
    """Figure legend above all axes, their legends and titles (use before suptitle_above)."""
    fig.canvas.draw()
    h = fig.get_window_extent().height
    top = max([ax.get_window_extent().y1 for ax in fig.axes if ax.axison]
              + [ax.title.get_window_extent().y1 for ax in fig.axes if ax.get_title()]
              + [ax.get_legend().get_window_extent().y1 for ax in fig.axes if ax.get_legend() is not None])
    return fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, top / h + 0.005), ncol=ncol,
                      fontsize=fontsize, frameon=False, **kw)


def mask_cuts_list(data, cuts_list):
    mask = np.ones(len(data), dtype=bool)
    for cut in cuts_list:
        mask &= data[cut]
    return mask


def select_tpc(tpc, name):
    """Named TPC trigger selections (v1 definitions). With APPLY_MINIMAL_CUTS the minimal cuts
    (cut_daq_veto, cut_interaction_exists, cut_run_boundaries, cut_s1_tightcoin_3fold) are added to all
    of them except 'no_selection'."""
    name = name.replace('inf_time_window_', '')
    if name == 'no_selection':
        return tpc
    fv = tpc['cut_fiducial_volume_ambe']
    thr = (tpc['cs1'] >= 10) & (tpc['cs1'] <= 250)
    masks = {
        'fid_vol': fv,
        'cs1_thres': thr,
        'fid_vol_cs1_thres': thr & fv,
        'fid_vol_cs1_thres_single_scatter': thr & fv & tpc['cut_s1_single_scatter'] & tpc['cut_s2_single_scatter'],
        'fid_vol_and_cuts': thr & mask_cuts_list(tpc, basic_cuts + ['cut_fiducial_volume_ambe']),
    }
    mask = masks[name] & (mask_cuts_list(tpc, minimal_cuts) if APPLY_MINIMAL_CUTS else True)
    return tpc[mask]


# ---------------------------------------------------------------------------
# Coincidence (numpy replacement of the strax plugins)
# ---------------------------------------------------------------------------
def coincident_nv_dt(tpc, events_nv, offset_ns=OFFSET * 1000, length_ns=WINDOW_LENGTH * 1000):
    """Associate NV events to the coincidence windows opened by the TPC triggers.

    Window start = S1 center time (GPS) + offset, window = [start, start + length).
    Each NV event (GPS time + center_time) goes with the latest window started before it.
    Returns: bool mask on events_nv, dt [µs] = T_NV - T_S1 of the coincident events.
    """
    start = np.sort(tpc['s1_center_time'] - tpc['time'] + tpc['t_gps'] + offset_ns)
    t_nv = events_nv['time_sync_gps'] + events_nv['center_time'].astype(np.int64)
    idx = np.searchsorted(start, t_nv, side='right') - 1
    time_diff = t_nv - start[np.clip(idx, 0, None)]
    is_coincident = (idx >= 0) & (time_diff < length_ns)
    return is_coincident, time_diff[is_coincident] / 1000 + offset_ns / 1000


def check_coincidence(tpc, events_nv):
    """Fraction of stored NV events whose time difference is reproduced by `coincident_nv_dt`."""
    is_coincident, dt = coincident_nv_dt(tpc, events_nv)
    if not is_coincident.all():
        return np.mean(is_coincident)
    stored = events_nv['time_difference_tpc_nr'] / 1000 + OFFSET
    return np.mean(np.isclose(dt, stored, atol=1e-6))


def get_dt(tpc, events_nv, thr=None):
    """dt [µs] and NV area of the coincident NV events with area >= thr."""
    thr = FIT_AREA_THRESHOLD if thr is None else thr
    is_coinc, dt = coincident_nv_dt(tpc, events_nv)
    area = events_nv['area'][is_coinc]
    return dt[area >= thr], area[area >= thr]


# ---------------------------------------------------------------------------
# Capture-time model (x0 = 0)
# ---------------------------------------------------------------------------
def gd_fraction(tau):
    """Fraction of the (late-time) capture rate on Gd, g = 1 - tau/TAU_H (gd_rise model)."""
    return np.clip(1 - np.asarray(tau, float) / TAU_H, 0, 1)


def _gd_rise_integral(u, tau, tau_th):
    """Lambda(t) = integral of the capture rate in [0, u] (gd_rise model)."""
    return u / tau - gd_fraction(tau) * (tau_th / tau) * (1 - np.exp(-u / tau_th))


def capture_cdf(t, tau, tau_th):
    """Fraction of captures in [0, t] (model MODEL); tau_th -> 0 gives the pure exponential."""
    u = np.clip(t, 0, None)
    tau_th = np.maximum(tau_th, 1e-12)
    if MODEL == 'gd_rise':
        return 1 - np.exp(-_gd_rise_integral(u, tau, tau_th))
    return ((1 - np.exp(-u / tau)) - (tau_th / tau) * (1 - np.exp(-u / tau_th))) / (1 - tau_th / tau)


def capture_pdf(t, tau, tau_th):
    t = np.asarray(t, dtype=float)
    u = np.clip(t, 0, None)
    tau_th = np.maximum(tau_th, 1e-12)
    if MODEL == 'gd_rise':
        pdf = (1 - gd_fraction(tau) * np.exp(-u / tau_th)) / tau * np.exp(-_gd_rise_integral(u, tau, tau_th))
    else:
        pdf = (np.exp(-u / tau) - np.exp(-u / tau_th)) / (tau - tau_th)
    return np.where(t >= 0, pdf, 0.0)


def epsilon_time_window(tau, tau_th, window=None, roi=None):
    """Captures in `window` (default SCIENCE_VETO) / captures in `roi` (default ROI)."""
    window = SCIENCE_VETO if window is None else window
    roi = ROI if roi is None else roi
    return ((capture_cdf(window[1], tau, tau_th) - capture_cdf(window[0], tau, tau_th))
            / (capture_cdf(roi[1], tau, tau_th) - capture_cdf(roi[0], tau, tau_th)))


def tau_mod_from_tau_th(tau, tau_th):
    """tau_mod of the ntageff_2sigma parametrisation exp(-t/tau)(1 - exp(-t/tau_mod)):
    tau*tau_th/(tau - tau_th) for the convolution model, ~tau_th for gd_rise (exact for g = 1 up to O(tau_th/tau))."""
    return tau_th if MODEL == 'gd_rise' else tau * tau_th / (tau - tau_th)


# ---------------------------------------------------------------------------
# Background sidebands
# ---------------------------------------------------------------------------
def nominal_ref():
    """Background sideband(s) selected by BKG_NOMINAL."""
    return {'after': [REF], 'before': [REF_V1], 'mean': [REF_V1, REF]}[BKG_NOMINAL]


def _regions(ref):
    """None -> nominal sidebands; one (lo, hi) tuple or a list of them."""
    if ref is None:
        return nominal_ref()
    return [tuple(ref)] if np.ndim(ref) == 1 else [tuple(r) for r in ref]


def bkg_counts(dt, ref=None, mask=True):
    """Events in the background sideband(s) and their total length [µs]."""
    regs = _regions(ref)
    return sum(np.sum((dt >= lo) & (dt < hi) & mask) for lo, hi in regs), sum(hi - lo for lo, hi in regs)


def bkg_rate(dt, ref=None):
    n, length = bkg_counts(dt, ref)
    return n / length


# ---------------------------------------------------------------------------
# NEW capture-time fit
# ---------------------------------------------------------------------------
def fit_segments(t_start, t_end):
    """Time ranges used in the fit: [t_start, t_end) after the NR, plus PRE_WINDOW before it if FIT_FULL_WINDOW
    (the region of the prompt gamma, PRE_WINDOW[1] <= dt < t_start, is excluded)."""
    return ([tuple(PRE_WINDOW)] if FIT_FULL_WINDOW else []) + [(t_start, t_end)]


def _fit_data(dt, t_start, t_end):
    segs = fit_segments(t_start, t_end)
    mask = np.zeros(len(dt), bool)
    for lo, hi in segs:
        mask |= (dt >= lo) & (dt < hi)
    return dt[mask], segs


def _ext_nll(x, segs, nsig, G, f, b, b_post):
    """Extended unbinned -lnL: signal nsig*f(t) (zero before the NR) + flat background, b before the NR and
    b_post after it (b_post = b for a single constant)."""
    lo, hi = segs[-1]
    mu = nsig * (G(hi) - G(lo)) + sum((h - l) * (b if h <= 0 else b_post) for l, h in segs)
    dens = nsig * f(x) + np.where(x < 0, b, b_post)
    return mu - np.sum(np.log(np.clip(dens, 1e-300, None)))


def _run_minuit(fcn, start, names, limits, fixed):
    m = Minuit(fcn, np.array(start, float), name=names)
    m.errordef = Minuit.LIKELIHOOD
    for k, v in limits.items():
        m.limits[k] = v
    for k in fixed:
        m.fixed[k] = True
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m.migrad()
        m.hesse()
    return m


def _bkg_start(dt, x, segs, ref):
    """Background rate: fitted (start value from the data) if FIT_FULL_WINDOW, else fixed from the sidebands."""
    return bkg_rate(dt, PRE_WINDOW if FIT_FULL_WINDOW else ref)


def fit_capture_time(dt, t_start=None, t_end=None, ref=None, tau_limits=None, tau_th_limits=None,
                     tau_th_fixed=None, use_common=False, split_bkg=False):
    """Extended unbinned fit of the dt distribution: signal f(t; tau, tau_th) for t >= t_start + flat background.
    FIT_FULL_WINDOW: fit range PRE_WINDOW + [t_start, t_end) (default t_end = end of the data window, 2000 µs) with the
    background constant free (one constant before and after the NR; split_bkg=True: two constants, for the check);
    otherwise [t_start, t_end) with the background fixed from the sideband(s) `ref` (None -> BKG_NOMINAL).
    tau_th_fixed: fix tau_th (TAU_TH_PURE_EXP -> pure exponential). use_common: if the rise is not constrained
    (tau_th at a limit, or gd_rise with g < G_MIN_FREE) and TAU_TH_COMMON is set, refit with tau_th = TAU_TH_COMMON."""
    t_start = T_START if t_start is None else t_start
    t_end = T_END if t_end is None else t_end
    tau_limits = TAU_LIMITS if tau_limits is None else tau_limits
    tau_th_limits = TAU_TH_LIMITS if tau_th_limits is None else tau_th_limits
    x, segs = _fit_data(dt, t_start, t_end)
    b0 = _bkg_start(dt, x, segs, ref)

    def nll(p):
        nsig, tau, tau_th, b, db = p
        return _ext_nll(x, segs, nsig, lambda t: capture_cdf(t, tau, tau_th), lambda t: capture_pdf(t, tau, tau_th),
                        b, b + db)

    n_after = np.sum(x >= 0)
    fixed = ([] if tau_th_fixed is None else ['tau_th']) + ([] if FIT_FULL_WINDOW else ['b']) + \
            ([] if (split_bkg and FIT_FULL_WINDOW) else ['db'])
    limits = dict(nsig=(0, None), tau=tau_limits, b=(0, None), db=(-b0, 5 * b0 + 1))
    if tau_th_fixed is None:      # no limits on a fixed tau_th: iminuit would move it inside them
        limits['tau_th'] = tau_th_limits
    m = None
    for th0 in ((3.0, 1.0, 6.0) if tau_th_fixed is None else (tau_th_fixed,)):   # several starts: avoid local minima
        mi = _run_minuit(nll, [max(n_after - b0 * (t_end - t_start), 1.0), np.mean(tau_limits), th0, b0, 0.0],
                         ['nsig', 'tau', 'tau_th', 'b', 'db'], limits, fixed)
        if m is None or (mi.valid and mi.fval < m.fval) or not m.valid:
            m = mi

    lims = [('tau', tau_limits)] + ([('tau_th', tau_th_limits)] if tau_th_fixed is None else [])
    at_limit = [p for p, lim in lims if np.isclose(m.values[p], lim, rtol=1e-3).any()]
    low_gd = MODEL == 'gd_rise' and gd_fraction(m.values['tau']) < G_MIN_FREE
    if use_common and tau_th_fixed is None and TAU_TH_COMMON is not None and ('tau_th' in at_limit or low_gd):
        return fit_capture_time(dt, t_start, t_end, ref, tau_limits, tau_th_limits, tau_th_fixed=TAU_TH_COMMON,
                                split_bkg=split_bkg)
    v = m.values
    c = m.covariance     # None if Hesse failed (e.g. tau_th not constrained at 0 ppm, g = 0)
    cov = (np.full((2, 2), np.nan) if c is None else
           np.array([[c['tau', 'tau'], c['tau', 'tau_th']], [c['tau_th', 'tau'], c['tau_th', 'tau_th']]]))
    return dict(nsig=v['nsig'], tau=v['tau'], tau_th=v['tau_th'],
                dtau=m.errors['tau'], dtau_th=0.0 if tau_th_fixed is not None else m.errors['tau_th'],
                cov=cov, tau_mod=tau_mod_from_tau_th(v['tau'], v['tau_th']),
                nll=nll(np.array(list(v))), bkg=v['b'], bkg_post=v['b'] + v['db'],
                dbkg=m.errors['b'], dbkg_post=m.errors['db'],   # dbkg_post: error of (after - before)
                t_start=t_start, t_end=t_end, segs=segs, tau_th_fixed=tau_th_fixed,
                valid=bool(m.valid), at_limit=at_limit)


def sample_epsilon(fit, window, roi, n=N_EPS_SAMPLES, seed=0):
    """Mean and std of eps, propagating the (tau, tau_th) covariance with toys."""
    rng = np.random.default_rng(seed)
    cov = np.nan_to_num(fit['cov'])
    for i, p in enumerate(('tau', 'tau_th')):   # fixed or at limit: no spread
        if p in fit['at_limit'] or (p == 'tau_th' and fit['tau_th_fixed'] is not None):
            cov[i, :] = cov[:, i] = 0
    s = rng.multivariate_normal([fit['tau'], fit['tau_th']], cov, n, check_valid='ignore')
    s = s[(s[:, 0] > 1) & (s[:, 1] > 0) & (s[:, 1] < s[:, 0])]
    eps = epsilon_time_window(s[:, 0], s[:, 1], window, roi)
    return np.mean(eps), np.std(eps)


def profile_tau_th(dt, grid=None, t_start=None):
    """-2 Delta lnL as a function of tau_th (tau and nsig refitted at each point)."""
    grid = np.arange(0.1, 10.01, 0.1) if grid is None else np.asarray(grid)
    nll = np.array([fit_capture_time(dt, t_start=t_start, tau_th_fixed=g)['nll'] for g in grid])
    return grid, 2 * (nll - nll.min())


def profile_interval(grid, prof):
    """Best value, 1 and 2 sigma intervals (-2 Delta lnL = 1, 4) and 95% CL upper limit (2.71) of a profile,
    crossings linearly interpolated. at_edge: the profile at the lower grid edge is below 1 (upper limits only).
    hi = nan if the profile does not cross the level inside the grid."""
    grid, prof = np.asarray(grid, float), np.asarray(prof, float) - np.min(prof)
    i = int(np.argmin(prof))
    left, gl, right, gr = prof[:i + 1][::-1], grid[:i + 1][::-1], prof[i:], grid[i:]
    cross = lambda p, g, lev: np.interp(lev, p, g) if p.max() >= lev else np.nan
    r = dict(best=grid[i], at_edge=bool(prof[0] < 1), ul95=cross(right, gr, 2.71))
    for k, lev in (('1', 1.0), ('2', 4.0)):
        lo = cross(left, gl, lev)
        r[f'lo{k}'], r[f'hi{k}'] = (grid[0] if np.isnan(lo) else lo), cross(right, gr, lev)
    return r


def profile_label(r, unit='µs'):
    if r['at_edge'] and np.isnan(r['hi1']):
        return 'not constrained'
    if r['at_edge']:
        return rf'< {r["hi1"]:.2f} {unit} (1$\sigma$), < {r["ul95"]:.2f} {unit} (95% CL)'
    if np.isnan(r['hi1']):
        return rf'> {r["lo1"]:.2f} {unit} (1$\sigma$, not constrained above)'
    return (rf'{r["best"]:.2f}$^{{+{r["hi1"] - r["best"]:.2f}}}_{{-{r["best"] - r["lo1"]:.2f}}}$ {unit}, '
            rf'2$\sigma$: [{r["lo2"]:.2f}, {r["hi2"]:.2f}]')


def draw_profile(ax, grid, prof, color, label=''):
    """Profile curve with the 1 sigma (dark) and 2 sigma (light) bands; result in the legend."""
    r = profile_interval(grid, prof)
    edge = lambda x: grid[-1] if np.isnan(x) else x
    ax.plot(grid, prof - np.min(prof), color=color, label=f'{label}: {profile_label(r)}' if label else profile_label(r))
    if not (r['at_edge'] and np.isnan(r['hi1'])):      # no bands if not constrained
        ax.axvspan(r['lo2'], edge(r['hi2']), color=color, alpha=0.10, ec=None)
        ax.axvspan(r['lo1'], edge(r['hi1']), color=color, alpha=0.25, ec=None)
    return r


def _profile_axes(ax):
    ax.axhline(1, color='gray', ls='--', lw=1, label=r'$-2\Delta\ln L$ = 1 (1$\sigma$)')
    ax.axhline(4, color='gray', ls=':', lw=1, label=r'$-2\Delta\ln L$ = 4 (2$\sigma$)')
    ax.set_xlabel(r'$\tau_{th}$ [µs]')
    ax.set_ylabel(r'$-2\Delta\ln L$')
    ax.grid(alpha=0.3)


def t_start_range(dts, grid=(0.5, 1, 2, 3, 5, 7, 10), min_dnll=4.0):
    """Lowest t_start with a good fit in all datasets (valid, tau_th not at a limit) and highest t_start for
    which the modified exponential is still preferred over the pure one (-2 Delta lnL summed over the
    datasets >= min_dnll). Returns (t_lo, t_hi) and prints the scan."""
    good = []
    for ts in grid:
        fits = [fit_capture_time(dt, t_start=ts) for dt in dts]
        pure = [fit_capture_time(dt, t_start=ts, tau_th_fixed=TAU_TH_PURE_EXP) for dt in dts]
        ok = all(f['valid'] and not f['at_limit'] for f in fits)
        dnll = sum(2 * (p['nll'] - f['nll']) for f, p in zip(fits, pure))
        print(f't_start = {ts:4.1f} µs   good fits: {ok!s:5s}   -2DlnL(pure - modified) = {dnll:6.1f}   tau_th = '
              + ', '.join(f'{f["tau_th"]:.2f}' for f in fits))
        if ok and dnll >= min_dnll:
            good.append(ts)
    return (min(good), max(good)) if good else (None, None)


def fit_fast_component(dt, t_start=None, t_end=None, ref=None):
    """Fit of model + a fast exponential component (fraction a of the signal, time tau_f), tau_th fixed to
    TAU_TH_COMMON (or pure exponential if None). Returns a, tau_f, their errors and -2 Delta lnL wrt no fast
    component. Used to quantify the early excess (1-6 µs) at 0 and 50 ppm."""
    t_start = T_START if t_start is None else t_start
    t_end = T_END if t_end is None else t_end
    x, segs = _fit_data(dt, t_start, t_end)
    tau_th = TAU_TH_PURE_EXP if TAU_TH_COMMON is None else TAU_TH_COMMON
    base = fit_capture_time(dt, t_start, t_end, ref, tau_th_fixed=tau_th)

    def nll(p):
        nsig, tau, a, tf, b = p
        G = lambda t: (1 - a) * capture_cdf(t, tau, tau_th) + a * (1 - np.exp(-np.clip(t, 0, None) / tf))
        f = lambda t: (1 - a) * capture_pdf(t, tau, tau_th) + a * np.where(t >= 0, np.exp(-np.clip(t, 0, None) / tf) / tf, 0)
        return _ext_nll(x, segs, nsig, G, f, b, b)

    m = _run_minuit(nll, [base['nsig'], base['tau'], 0.02, 5.0, base['bkg']], ['nsig', 'tau', 'a', 'tf', 'b'],
                    dict(nsig=(0, None), tau=TAU_LIMITS, a=(0, 0.3), tf=(0.5, 50), b=(0, None)),
                    [] if FIT_FULL_WINDOW else ['b'])
    v = m.values
    return dict(a=v['a'], da=m.errors['a'], tf=v['tf'], dtf=m.errors['tf'], tau=v['tau'],
                dnll=2 * (base['nll'] - nll(np.array(list(v)))), valid=bool(m.valid))


def joint_fit_tau_th(dts, t_start=None, t_end=None, ref=None):
    """Simultaneous fit of several datasets with a common tau_th (own tau, nsig and background each)."""
    t_start = T_START if t_start is None else t_start
    t_end = T_END if t_end is None else t_end
    inputs = [_fit_data(dt, t_start, t_end) for dt in dts]

    def nll(par):
        tau_th, tot = par[0], 0.0
        for i, (x, segs) in enumerate(inputs):
            nsig, tau, b = par[1 + 3 * i: 4 + 3 * i]
            tot += _ext_nll(x, segs, nsig, lambda t: capture_cdf(t, tau, tau_th),
                            lambda t: capture_pdf(t, tau, tau_th), b, b)
        return tot

    names, start, limits, fixed = ['tau_th'], [3.0], dict(tau_th=(0.01, 20)), []
    for i, dt in enumerate(dts):
        f = fit_capture_time(dt, t_start, t_end, ref)
        names += [f'nsig_{i}', f'tau_{i}', f'b_{i}']
        start += [f['nsig'], f['tau'], f['bkg']]
        limits.update({f'nsig_{i}': (0, None), f'tau_{i}': TAU_LIMITS, f'b_{i}': (0, None)})
        fixed += [] if FIT_FULL_WINDOW else [f'b_{i}']
    m = _run_minuit(nll, start, names, limits, fixed)
    return dict(tau_th=m.values['tau_th'], dtau_th=m.errors['tau_th'],
                taus=[m.values[f'tau_{i}'] for i in range(len(dts))], valid=bool(m.valid))


def check_single_background(dts):
    """Full-window fit with one background constant before and after the NR vs two separate constants.
    Prints the two rates, their ratio and -2 Delta lnL (1 extra parameter)."""
    print(f'{"dataset":28s} {"b one [1/µs]":>13s} {"b before":>15s} {"b after":>15s} {"after/before":>14s} {"-2DlnL":>7s}')
    for name, dt in dts.items():
        one = fit_capture_time(dt)
        two = fit_capture_time(dt, split_bkg=True)
        r, dr = two['bkg_post'] / two['bkg'], two['dbkg_post'] / two['bkg']   # dbkg_post = error of (after - before)
        print(f'{name:28s} {one["bkg"]:13.3f} {two["bkg"]:8.3f}±{two["dbkg"]:5.3f} {two["bkg_post"]:15.3f} '
              f'{r:8.3f}±{dr:5.3f} {2 * (one["nll"] - two["nll"]):7.1f}')
    print(f'fit range {PRE_WINDOW} and [t_start, {T_END:g}) µs; -2DlnL ~ chi2 with 1 dof (1 = 1 sigma, 4 = 2 sigma)')


# ---------------------------------------------------------------------------
# OLD (v1) capture-time fit - unchanged to reproduce the v1 numbers
# ---------------------------------------------------------------------------
def legacy_fit_model(x, nsig, nbkg, x0, tau, tau_mod, a1, b1, a2, b2):
    normalization = 1 - 1 / (tau + tau_mod)    # v1 normalisation (kept as is)
    signal = nsig / normalization * expon.pdf(x, x0, tau) * expon.cdf(x, x0, tau_mod)
    background = (nbkg * b1 / (b1 + b2) * uniform.pdf(x, a1, b1)
                  + nbkg * b2 / (b1 + b2) * uniform.pdf(x, a2, b2))
    return nsig + nbkg, signal + background


def fit_capture_time_legacy(dt, offset=OFFSET, window_length=WINDOW_LENGTH, exclusion=(-10, 30)):
    """Identical to CalibrateNVTaggingEfficiency.fit_time_distribution of v1."""
    lower_limit, upper_limit = exclusion
    dt = dt[(dt >= offset) & (dt < offset + window_length)
            & ((dt < lower_limit) | (dt > upper_limit))]

    ml_unbinned = cost.ExtendedUnbinnedNLL(dt, legacy_fit_model)
    negative_bkg_range = lower_limit - offset
    positive_bkg_range = window_length - upper_limit + offset
    m = Minuit(ml_unbinned, x0=30, tau=200, tau_mod=0.001,
               a1=offset, b1=negative_bkg_range, a2=upper_limit, b2=positive_bkg_range,
               nsig=0, nbkg=len(dt))
    m.limits['nsig', 'nbkg'] = (0, None)
    m.limits['tau_mod'] = (10**-6, 20)
    m.limits['tau'] = (60, 220)
    m.limits['x0'] = (-250, 1000)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m.fixed[:] = True
        ml_unbinned.mask = (dt < lower_limit) | (dt >= 1000)
        m.fixed['nbkg'] = False
        m.migrad()
        m.fixed['nbkg'] = True
        scaling = ((window_length - (upper_limit - lower_limit))
                   / (negative_bkg_range + positive_bkg_range - 1000))
        m.values['nbkg'] = m.values['nbkg'] * scaling
        ml_unbinned.mask = None
        m.values['nsig'] = np.sum(dt > upper_limit) - m.values['nbkg']
        m.values['tau'] = 200
        m.fixed['nsig', 'nbkg'] = False
        m.migrad()
        m.fixed['nbkg'] = True
        m.fixed['tau'] = False
        m.migrad()
        m.fixed['tau_mod'] = False
        m.migrad()
        m.fixed['nbkg'] = False
        m.migrad()
    return m


def sample_epsilon_pure_exp(tau, dtau, window, roi, n=N_EPS_SAMPLES, seed=0):
    taus = np.random.default_rng(seed).normal(tau, dtau, n)
    eps = epsilon_time_window(taus, 0.0, window, roi)
    return np.mean(eps), np.std(eps)


# ---------------------------------------------------------------------------
# Efficiency vs NV area threshold
# ---------------------------------------------------------------------------
def raw_efficiency(dt, area, n_nr, thr, roi=None, ref=None):
    """Background-subtracted fraction of NRs with an NV event in `roi`; background from the sideband(s)
    `ref` (None -> BKG_NOMINAL)."""
    roi = ROI if roi is None else roi
    a = area >= thr
    n_ref, length = bkg_counts(dt, ref, a)
    s = (roi[1] - roi[0]) / length
    n_roi = np.sum((dt >= roi[0]) & (dt < roi[1]) & a)
    eff = (n_roi - s * n_ref) / n_nr
    err = np.sqrt((n_roi + s**2 * n_ref) / n_nr**2 + eff**2 / n_nr)
    return eff, err


def corrected_efficiency(dt, area, n_nr, roi, eps, deps, thresholds=AREA_THRESHOLDS, ref=None):
    """eff = raw(roi) x eps, errors added in quadrature (fixed w.r.t. v1)."""
    eff, err, raw, raw_err = [], [], [], []
    for thr in thresholds:
        e, de = raw_efficiency(dt, area, n_nr, thr, roi, ref)
        raw.append(e)
        raw_err.append(de)
        eff.append(e * eps)
        err.append(np.hypot(eps * de, e * deps))
    thresholds = list(thresholds)
    return (thresholds, eff, err), (thresholds, raw, raw_err)


def efficiency_for_tau_th(dt, area, n_nr, tau_th, science_veto=None, thr=5):
    """Efficiency at one threshold with tau_th fixed (tau refitted)."""
    f = fit_capture_time(dt[area >= FIT_AREA_THRESHOLD], tau_th_fixed=tau_th)
    e, _ = raw_efficiency(dt, area, n_nr, thr)
    return e * epsilon_time_window(f['tau'], f['tau_th'], science_veto), f


# ---------------------------------------------------------------------------
# One selection
# ---------------------------------------------------------------------------
def capture_spectrum(dt, area, roi=None, ref=None, bins=200, area_range=(0, 200)):
    """Background-subtracted NV area spectrum of the captures (ROI - scaled sideband(s))."""
    roi = ROI if roi is None else roi
    regs = _regions(ref)
    s = (roi[1] - roi[0]) / sum(hi - lo for lo, hi in regs)
    in_ref = np.zeros(len(dt), bool)
    for lo, hi in regs:
        in_ref |= (dt >= lo) & (dt < hi)
    n_roi, edges = np.histogram(area[(dt >= roi[0]) & (dt < roi[1])], bins=bins, range=area_range)
    n_ref, _ = np.histogram(area[in_ref], bins=bins, range=area_range)
    center = 0.5 * (edges[1:] + edges[:-1])
    return center, n_roi - s * n_ref, np.sqrt(n_roi + s**2 * n_ref)


def compute_efficiency(tpc_sel, events_nv, science_veto=None,
                       t_start=None, t_start_scan=None, show=False, title=''):
    """Old, new and direct tagging efficiency for one TPC trigger selection.
    t_start / t_start_scan = None -> module defaults; t_start_scan = () disables the scan.
    Systematics (first threshold): sys(t0) = largest deviation from the nominal (t_start = T_START) over the
    t_start scan; sys(bkg) = half difference between background after (REF) and before (REF_V1) the NR."""
    science_veto = SCIENCE_VETO if science_veto is None else science_veto
    t_start = T_START if t_start is None else t_start
    t_start_scan = T_START_SCAN if t_start_scan is None else t_start_scan
    n_nr = len(tpc_sel)
    is_coinc, dt = coincident_nv_dt(tpc_sel, events_nv)
    area = events_nv['area'][is_coinc]
    dt_fit = dt[area >= FIT_AREA_THRESHOLD]

    # OLD: legacy fit + pure exponential
    m_old = fit_capture_time_legacy(dt)
    tau_old, dtau_old = m_old.values['tau'], m_old.errors['tau']
    eps_old, deps_old = sample_epsilon_pure_exp(tau_old, dtau_old, science_veto, ROI)
    eff_old, _ = corrected_efficiency(dt, area, n_nr, ROI, eps_old, deps_old, ref=REF_V1)

    # NEW: capture model MODEL, raw efficiency in ROI, background BKG_NOMINAL
    fit = fit_capture_time(dt_fit, t_start=t_start, use_common=True)
    eps_new, deps_new = sample_epsilon(fit, science_veto, ROI)
    eff_new, eff_raw = corrected_efficiency(dt, area, n_nr, ROI, eps_new, deps_new)

    # Pure exponential fitted in the same range (for comparison only)
    fit_pure = fit_capture_time(dt_fit, t_start=t_start, tau_th_fixed=TAU_TH_PURE_EXP)

    # DIRECT: count in [t_start, min(veto end, end of data window)), model only extrapolates the rest
    count_window = (max(science_veto[0], t_start), min(science_veto[1], OFFSET + WINDOW_LENGTH))
    eps_dir, deps_dir = sample_epsilon(fit, science_veto, count_window)
    eff_dir, _ = corrected_efficiency(dt, area, n_nr, count_window, eps_dir, deps_dir)

    # Systematic t_start: largest deviation of the efficiency (first threshold) from the nominal
    eff0 = eff_raw[1][0] * epsilon_time_window(fit['tau'], fit['tau_th'], science_veto)
    scan = []
    for ts in t_start_scan:
        f = fit_capture_time(dt_fit, t_start=ts, use_common=True)
        e = eff_raw[1][0] * epsilon_time_window(f['tau'], f['tau_th'], science_veto)
        scan.append(dict(t_start=ts, tau=f['tau'], tau_th=f['tau_th'], eff=e, valid=f['valid'],
                         at_limit=f['at_limit'], tau_th_fixed=f['tau_th_fixed']))
    err_sys = max((abs(sc['eff'] - eff0) for sc in scan if sc['valid']), default=0.0)

    # Systematic background: half difference between the sideband after and before the NR
    eff_bkg_after, _ = corrected_efficiency(dt, area, n_nr, ROI, eps_new, deps_new, ref=REF)
    eff_bkg_before, eff_raw_bkg_before = corrected_efficiency(dt, area, n_nr, ROI, eps_new, deps_new, ref=REF_V1)
    err_sys_bkg = 0.5 * abs(eff_bkg_after[1][0] - eff_bkg_before[1][0])
    bkg_after, bkg_before = bkg_rate(dt_fit, REF), bkg_rate(dt_fit, REF_V1)

    spectrum = capture_spectrum(dt, area)
    if show:
        plot_time_fit(dt_fit, fit, fit_pure, m_old, title=title, name=f'time_fit_{title}',
                      bkg_levels=(bkg_after, bkg_before))
        plot_capture_spectrum(dt, area, title=title, name=f'ncapt_{title}')

    return {'n_events_nr_tpc': n_nr,
            'nv_tagging_efficiency': eff_new,
            'nv_tagging_efficiency_old': eff_old,
            'nv_tagging_efficiency_direct': eff_dir,
            'nv_tagging_efficiency_raw': eff_raw,
            'nv_tagging_efficiency_bkg_after': eff_bkg_after,
            'nv_tagging_efficiency_bkg_before': eff_bkg_before,
            'nv_tagging_efficiency_raw_bkg_before': eff_raw_bkg_before,
            'eps_new': (eps_new, deps_new),
            'eps_old': (eps_old, deps_old),
            'eps_direct': (eps_dir, deps_dir),
            'fit_new': fit,
            'fit_pure_exp': fit_pure,
            'fit_old': dict({p: m_old.values[p] for p in m_old.parameters}, dtau=dtau_old),
            't_start_scan': scan,
            'err_sys_t_start': err_sys,
            'err_sys_bkg': err_sys_bkg,
            'err_sys': np.hypot(err_sys, err_sys_bkg),
            'bkg_rate': (fit['bkg'], bkg_after, bkg_before),
            'model': MODEL, 'bkg_nominal': BKG_NOMINAL,
            'x_ncapt_spectrum': spectrum[0],
            'y_ncapt_spectrum': spectrum[1],
            'y_err_ncapt_spectrum': spectrum[2]}


# ---------------------------------------------------------------------------
# All selections for one dataset (same keys as v1)
# ---------------------------------------------------------------------------
def evaluate_neutron_tagging_efficiency(events_nv, tpc_trigger, science_veto=SCIENCE_VETO,
                                        t_start=None, t_start_scan=None,
                                        show=('fid_vol_cs1_thres',), label=''):
    """Same selections as v1. `show`: selections for which the plots are drawn."""

    def run(name, sel, window=science_veto):
        return compute_efficiency(sel, events_nv, window, t_start, t_start_scan,
                                  show=name in show, title=f'{label} - {name}')

    fv = 'cut_fiducial_volume_ambe'
    results = {'no_selection': run('no_selection', tpc_trigger),
               'fid_vol': run('fid_vol', select_tpc(tpc_trigger, 'fid_vol')),
               'cs1_bins_fid_vol_and_cuts': {},
               'cs1_bins_fid_vol': {}}
    for lo, hi in zip(CS1_BINS[:-1], CS1_BINS[1:]):
        sel = tpc_trigger[(tpc_trigger['cs1'] >= lo) & (tpc_trigger['cs1'] < hi)]
        results['cs1_bins_fid_vol_and_cuts'][f'{lo}_{hi}'] = run(
            'cs1_bins', sel[mask_cuts_list(sel, basic_cuts + [fv])])
        fv_mask = sel[fv] & (mask_cuts_list(sel, minimal_cuts) if APPLY_MINIMAL_CUTS else True)
        results['cs1_bins_fid_vol'][f'{lo}_{hi}'] = run('cs1_bins', sel[fv_mask])

    for name in ['cs1_thres', 'fid_vol_cs1_thres', 'inf_time_window_fid_vol_cs1_thres',
                 'fid_vol_cs1_thres_single_scatter', 'fid_vol_and_cuts',
                 'inf_time_window_fid_vol_and_cuts']:
        window = (0, 1e9) if name.startswith('inf_time_window') else science_veto
        results[name] = run(name, select_tpc(tpc_trigger, name), window)
    print(f'{label}: done')
    return results


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------
def eff_at(eff_tuple, thr=5):
    thresholds, eff, err = eff_tuple
    i = list(thresholds).index(thr)
    return eff[i], err[i]


def print_comparison(results, selection, thr=5):
    """Old vs new vs direct efficiency for one selection, all datasets."""
    print(f'\nSelection: {selection}   (NV area >= {thr} PE)')
    hdr = (f'{"dataset":34s} {"N_NR":>6s} {"tau_v1":>6s} {"tau":>12s} {"tau_th":>12s} '
           f'{"eff_v1":>13s} {"eff_v2":>13s} {"sys(t0)":>7s} {"sys(bkg)":>8s} '
           f'{"eff_direct":>13s} {"v2-v1":>7s}')
    print(hdr)
    print('-' * len(hdr))
    for key, res in results.items():
        r = res[selection]
        f = r['fit_new']
        e_o, d_o = eff_at(r['nv_tagging_efficiency_old'], thr)
        e_n, d_n = eff_at(r['nv_tagging_efficiency'], thr)
        e_d, d_d = eff_at(r['nv_tagging_efficiency_direct'], thr)
        flag = '*' if f['at_limit'] else ' '
        print(f'{key.replace("0_250_us_", ""):34s} {r["n_events_nr_tpc"]:6d} {r["fit_old"]["tau"]:6.1f} '
              f'{f["tau"]:5.1f}±{f["dtau"]:4.1f} {f["tau_th"]:5.2f}±{f["dtau_th"]:4.2f}{flag} '
              f'{e_o:.4f}±{d_o:.4f} {e_n:.4f}±{d_n:.4f} {r["err_sys_t_start"]:7.4f} {r["err_sys_bkg"]:8.4f} '
              f'{e_d:.4f}±{d_d:.4f} {100 * (e_n - e_o) / e_o:+6.2f}%')
    print(f'times in µs;  * = parameter at fit limit;  model {MODEL}, background {BKG_NOMINAL};  sys(t0) = largest '
          f'deviation of eff_v2 from the nominal (t_start = {T_START} µs) over the scan;  sys(bkg) = half difference '
          f'background after / before the NR')


def print_t_start_scan(results, selection):
    """Efficiency (first threshold) for each t_start of the scan, one line per dataset."""
    first = next(iter(results.values()))[selection]['t_start_scan']
    print(f'{selection}:  eff_v2 for t_start = ' + ', '.join(f'{s["t_start"]:g}' for s in first) + ' µs')
    for key, res in results.items():
        r = res[selection]
        print(f'  {key.replace("0_250_us_", ""):28s} ' + ' '.join(f'{s["eff"]:.4f}' for s in r['t_start_scan'])
              + f'   nominal {eff_at(r["nv_tagging_efficiency"])[0]:.4f}, sys(t0) = {r["err_sys_t_start"]:.4f}')


def print_background_check(dts, n_nrs, regions=None):
    """NV event rate in regions before and after the NR, relative to the rate before (REF_V1).
    Signal (captures) is not subtracted: regions > 1000 µs are signal-free also at 0 ppm."""
    regions = [REF_V1, (-400, -10), (600, 1000), (1000, 1500), REF] if regions is None else regions
    print(f'{"dataset":28s} {"rate before [Hz/NR]":>20s} ' + ' '.join(f'{str(r):>15s}' for r in regions[1:]))
    for name, dt in dts.items():
        rate = [np.sum((dt >= a) & (dt < b)) / (b - a) for a, b in regions]
        err = [np.sqrt(np.sum((dt >= a) & (dt < b))) / (b - a) for a, b in regions]
        rel = [f'{r / rate[0]:6.3f}±{np.hypot(e / rate[0], r * err[0] / rate[0] ** 2):5.3f}' for r, e in zip(rate[1:], err[1:])]
        print(f'{name:28s} {1e6 * rate[0] / n_nrs[name]:20.0f} ' + ' '.join(f'{x:>15s}' for x in rel))
    print(f'rates relative to the background before the NR {REF_V1} µs; NV events with area >= {FIT_AREA_THRESHOLD} PE')


def print_moderation_time(fits, joint=None, joint_label=''):
    """Thermalisation time per dataset, weighted mean of the constrained ones, joint fit."""
    print(f'{"dataset":30s} {"tau [µs]":>13s} {"tau_th [µs]":>13s} {"g (Gd)":>7s}  note')
    print('-' * 80)
    vals, errs = [], []
    for name, f in fits.items():
        note = 'tau_th at limit -> not constrained' if 'tau_th' in f['at_limit'] else ''
        g = gd_fraction(f['tau']) if MODEL == 'gd_rise' else np.nan
        print(f'{name:30s} {f["tau"]:6.1f} ± {f["dtau"]:4.1f} {f["tau_th"]:6.2f} ± {f["dtau_th"]:4.2f} '
              f'{g:7.2f}  {note}')
        if not note and f['dtau_th'] > 0:
            vals.append(f['tau_th'])
            errs.append(f['dtau_th'])
    if vals:
        w = 1 / np.array(errs) ** 2
        mean, err = np.sum(w * np.array(vals)) / w.sum(), w.sum() ** -0.5
        chi2 = np.sum(w * (np.array(vals) - mean) ** 2)
        print(f'\nWeighted mean tau_th (constrained datasets): {mean:.2f} ± {err:.2f} µs   '
              f'(chi2/ndf = {chi2:.1f}/{len(vals) - 1})')
    if joint is not None:
        print(f'Joint fit, common tau_th {joint_label}: {joint["tau_th"]:.2f} ± {joint["dtau_th"]:.2f} µs '
              f'(valid: {joint["valid"]})')
    print(f'Reference SR3 2500 ppm (ntageff_2sigma): tau_mod = 3.88 µs (product form = gd_rise with g = 1), '
          f'tau_th (convolution) = {TAU_TH_SR3_2500PPM:.2f} µs.  Model: {MODEL}, g = 1 - tau/{TAU_H:g} µs')


# ---------------------------------------------------------------------------
# Moderation: per-concentration estimate, v1 -> v2 decomposition, explanatory plot
# ---------------------------------------------------------------------------
def moderation_per_concentration(dts_by_group, grid=None, t_start=None):
    """tau_th per group of datasets from the summed profile likelihoods. Datasets are independent and each
    has its own tau and N_sig, so the joint profile of the common tau_th is the sum of the single-dataset
    profiles. Returns the profile and `profile_interval` (best, 1/2 sigma, 95% CL upper limit)."""
    grid = np.arange(0.1, 10.01, 0.1) if grid is None else grid
    out = {}
    for group, dts in dts_by_group.items():
        prof = np.zeros(len(grid))
        taus = []
        for dt in dts:
            nll = np.array([fit_capture_time(dt, t_start=t_start, tau_th_fixed=g)['nll'] for g in grid])
            prof += 2 * (nll - nll.min())
            taus.append(fit_capture_time(dt, t_start=t_start)['tau'])
        r = dict(grid=grid, profile=prof - prof.min(), tau=np.mean(taus), **profile_interval(grid, prof))
        r['g'] = gd_fraction(r['tau']) if MODEL == 'gd_rise' else np.nan
        out[group] = r
    return out


def print_moderation_per_concentration(mods):
    print(f'{"group":14s} {"<tau> [µs]":>10s} {"g (Gd)":>7s} {"tau_th [µs] (1 sigma)":>24s} {"2 sigma":>16s} '
          f'{"95% UL":>7s}')
    print('-' * 84)
    for gname, r in mods.items():
        if r['at_edge'] and np.isnan(r['hi1']):
            th, s2 = 'not constrained', ''
        elif r['at_edge']:
            th, s2 = f'< {r["hi1"]:.2f}', f'< {r["hi2"]:.2f}'
        elif np.isnan(r['hi1']):
            th, s2 = f'> {r["lo1"]:.2f}', f'> {r["lo2"]:.2f}'
        else:
            th = f'{r["best"]:.2f} +{r["hi1"] - r["best"]:.2f} -{r["best"] - r["lo1"]:.2f}'
            s2 = f'[{r["lo2"]:.2f}, {r["hi2"]:.2f}]'
        print(f'{gname:14s} {r["tau"]:10.1f} {r["g"]:7.2f} {th:>24s} {s2:>16s} {r["ul95"]:7.2f}')
    print(f'{"2500 ppm (SR3)":14s} {25.0:10.1f} {"":7s} {"tau_mod = 3.88 (product form)":>24s}')
    print(f'Model {MODEL}: tau_th = thermalisation time; g = fraction of the capture rate on Gd = 1 - tau/{TAU_H:g} µs. '
          'Upper limits at 0/50 ppm are expected: the rise is proportional to g.')


def plot_moderation_profiles(mods, name='tau_th_profiles_per_concentration', selection=''):
    fig = new_figure(figsize=(6.5, 4))
    ax = fig.add_subplot(111)
    for i, (g, r) in enumerate(mods.items()):
        draw_profile(ax, r['grid'], r['profile'], f'C{i}', g)
    sr3 = sr3_equivalent_tau_th()
    ax.axvline(sr3, color='k', ls='-.', lw=1.2, label=rf'SR3 2500 ppm (equivalent): $\tau_{{th}}$ = {sr3:.1f} µs')
    _profile_axes(ax)
    ax.set_ylim(0, 30)
    ax.set_xlim(0, max(r['grid'].max() for r in mods.values()))
    ax.set_ylabel(r'$-2\Delta\ln L$ (sum over datasets)')
    legend_top(ax, ncol=1, fontsize=9)
    set_title(ax, rf'Profile likelihood of $\tau_{{th}}$ per Gd concentration ({selection})', fontsize=12)
    show(fig, name)


def plot_tau_th_summary(profiles, mods, name='tau_th_summary'):
    """Thermalisation time per dataset (source position) and per Gd concentration, one panel per selection.
    profiles: {selection: {dataset: (grid, profile)}}; mods: {selection: moderation_per_concentration output}.
    Points: per-dataset best value and 1 sigma interval of its profile likelihood; open marker with arrow: only an
    upper limit is possible (the rise is too small at 0/50 ppm), drawn at the 95% CL limit. Band: value of the
    concentration from the summed profiles (1 sigma). Dash-dot: SR3 2500 ppm equivalent."""
    sels = list(profiles)
    order = [(c, [k for k in next(iter(profiles.values())) if tag in k]) for c, tag in
             [('500 ppm', '500ppm'), ('50 ppm', '_50ppm'), ('0 ppm', '_0ppm')]]
    sr3 = sr3_equivalent_tau_th()
    fig = new_figure(figsize=(11, 4))
    axes = np.atleast_1d(fig.subplots(1, len(sels), sharey=True, gridspec_kw=dict(wspace=0.08)))
    for ax, sel in zip(axes, sels):
        x, labels = 0, []
        for conc, keys in order:
            x0 = x
            for k in keys:
                r = profile_interval(*profiles[sel][k])
                color, mk = ('C0', 'o') if 'Top' in k else ('C1', '^')
                if r['at_edge']:
                    if not np.isnan(r['ul95']):
                        ax.errorbar(x, r['ul95'], yerr=0.4, uplims=True, fmt=mk, color=color, ms=5, mfc='none', capsize=3)
                else:
                    ax.errorbar(x, r['best'], yerr=[[r['best'] - r['lo1']], [r['hi1'] - r['best']]], fmt=mk,
                                color=color, ms=5, capsize=3)
                labels.append(k.replace('CW7d8m', '').replace('CW10d3m', '').replace('_', ' '))
                x += 1
            rc = mods[sel][conc]
            if not rc['at_edge']:
                ax.fill_between([x0 - 0.4, x - 0.6], rc['lo1'], rc['hi1'], color=COLOR_V2, alpha=0.25, ec=None)
                ax.hlines(rc['best'], x0 - 0.4, x - 0.6, color=COLOR_V2, lw=1.5)
                ax.text(0.02, 0.97, f'{conc}: ' + r'$\tau_{th}$' + f' = {rc["best"]:.2f}$^{{+{rc["hi1"] - rc["best"]:.2f}}}'
                        f'_{{-{rc["best"] - rc["lo1"]:.2f}}}$ µs', transform=ax.transAxes, ha='left', va='top',
                        fontsize=10, color=COLOR_V2)
            elif np.isnan(rc['hi1']):
                ax.text((x0 + x - 1) / 2, 1.5, 'not\nconstrained', ha='center', va='bottom', fontsize=8, color='gray')
            if x0 > 0:
                ax.axvline(x0 - 0.5, color='gray', lw=0.8)
        ax.axhline(sr3, color='k', ls='-.', lw=1)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=40, ha='right', fontsize=8)
        ax.set_xlim(-0.6, len(labels) - 0.4)
        ax.set_ylim(0, 7)
        ax.grid(alpha=0.3, axis='y')
    axes[0].set_ylabel(r'$\tau_{th}$ [µs]')
    for ax, sel in zip(axes, sels):
        ax.set_title(f'selection: {sel}', fontsize=10)
    from matplotlib.legend_handler import HandlerTuple
    band = (plt.Rectangle((0, 0), 1, 1, color=COLOR_V2, alpha=0.25), plt.Line2D([], [], color=COLOR_V2, lw=1.5))
    handles = [plt.Line2D([], [], color='C0', marker='o', ls=''), plt.Line2D([], [], color='C1', marker='^', ls=''),
               (plt.Line2D([], [], color='C0', marker='o', mfc='none', ls=''),
                plt.Line2D([], [], color='C1', marker='^', mfc='none', ls='')),
               band, plt.Line2D([], [], color='k', ls='-.')]
    labels = [r'TopCW7d8m: fit of one dataset, $\pm 1\sigma$', r'BottomCW10d3m: fit of one dataset, $\pm 1\sigma$',
              'open marker + arrow: 95% CL upper limit (rise too small to measure)',
              r'500 ppm, all datasets in one fit: best value $\pm 1\sigma$',
              f'SR3 (2500 ppm) result converted to this model: {sr3:.1f} µs']
    fig_legend_top(fig, handles, labels, ncol=2, fontsize=9, handler_map={tuple: HandlerTuple(ndivide=None)})
    suptitle_above(fig, r'Thermalisation time $\tau_{th}$ per dataset and per Gd concentration', fontsize=12)
    show(fig, name)


def sr3_equivalent_tau_th(tau=25.03, tau_mod=3.88, t_max=150.0):
    """tau_th of the gd_rise model (g = 1 - tau/TAU_H) whose shape best matches the product form
    exp(-t/tau)(1 - exp(-t/tau_mod)) fitted in SR3 at 2500 ppm (ntageff_2sigma). Shape matching only:
    the proper comparison is a refit of the SR3 data with this model."""
    from scipy.optimize import minimize_scalar
    integ = getattr(np, 'trapezoid', None) or np.trapz
    t = np.linspace(0, t_max, 3000)
    ref = np.exp(-t / tau) * (1 - np.exp(-t / tau_mod))
    ref /= integ(ref, t)

    def dist(th):
        f = capture_pdf(t, tau, th)
        return np.sum((f / integ(f, t) - ref) ** 2)
    return minimize_scalar(dist, bounds=(0.5, 15), method='bounded').x


def print_thermalisation_summary(mods_by_sel, group='500 ppm'):
    """The single thermalisation time per selection (joint profile of the 500 ppm datasets) vs SR3."""
    sr3 = sr3_equivalent_tau_th()
    print(f'{"selection":28s} {"tau_th [µs]":>18s} {"2 sigma":>16s} {"vs SR3 equiv.":>14s}')
    for sel, mods in mods_by_sel.items():
        r = mods[group]
        err = (r['hi1'] - r['best']) if sr3 > r['best'] else (r['best'] - r['lo1'])
        print(f'{sel:28s} {r["best"]:6.2f} +{r["hi1"] - r["best"]:.2f} -{r["best"] - r["lo1"]:.2f}    '
              f'[{r["lo2"]:.2f}, {r["hi2"]:.2f}] {(sr3 - r["best"]) / err:+10.1f} sigma')
    print(f'SR3 2500 ppm: product form tau_mod = 3.88 µs (g = 1) -> gd_rise equivalent with g = '
          f'{float(gd_fraction(25.03)):.2f}: tau_th = {sr3:.2f} µs (shape matching, SR3 error not included)')


def eps_shift_theory(tau, tau_th, window=None, roi=None):
    """Relative change of eps from the moderation: exact, and first-order approximation
    -k (tau_th / tau) / (1 - exp(-T_veto / tau)), k = g for gd_rise and 1 for the convolution model,
    valid for tau_th << tau and roi[0] >> tau_th."""
    window = SCIENCE_VETO if window is None else window
    roi = ROI if roi is None else roi
    exact = epsilon_time_window(tau, tau_th, window, roi) / epsilon_time_window(tau, 0.0, window, roi) - 1
    k = gd_fraction(tau) if MODEL == 'gd_rise' else 1.0
    approx = -k * (tau_th / tau) / (1 - np.exp(-(window[1] - window[0]) / tau))
    return exact, approx


def print_v1_v2_decomposition(results, selection, thr=5):
    """Step-by-step change from v1 to v2 at one threshold:
       v1                  : v1 fit (pure exp., tau_v1), background before the NR
       (a) tau             : pure exponential with the v2 tau, background before the NR
       (b) moderation      : modified exponential (v2 tau, tau_th), background before the NR
       (c) background = v2 : modified exponential, nominal background (BKG_NOMINAL)."""
    print(f'\nSelection: {selection} ({thr} PE)')
    print(f'{"dataset":28s} {"v1":>7s} {"(a) tau":>8s} {"(b) mod":>8s} {"(c) bkg=v2":>10s} '
          f'{"d tau":>7s} {"d mod":>7s} {"d bkg":>7s} {"total":>7s}   {"theory d mod (exact/approx)":>27s}')
    print('-' * 140)
    for k, res in results.items():
        r = res[selection]
        f = r['fit_new']
        i = list(r['nv_tagging_efficiency'][0]).index(thr)
        raw_pre = r['nv_tagging_efficiency_raw_bkg_before'][1][i]
        v1 = r['nv_tagging_efficiency_old'][1][i]
        a = raw_pre * epsilon_time_window(f['tau'], 0.0, SCIENCE_VETO, ROI)
        b = r['nv_tagging_efficiency_bkg_before'][1][i]
        c = r['nv_tagging_efficiency'][1][i]
        ex, ap = eps_shift_theory(f['tau'], f['tau_th'])
        rel = lambda x, y: 100 * (y - x) / x
        print(f'{k.replace("0_250_us_", ""):28s} {v1:7.4f} {a:8.4f} {b:8.4f} {c:10.4f} '
              f'{rel(v1, a):+6.2f}% {rel(a, b):+6.2f}% {rel(b, c):+6.2f}% {rel(v1, c):+6.2f}%   '
              f'{100 * ex:+12.2f}% / {100 * ap:+6.2f}%')
    print('theory d mod = eps(tau, tau_th) / eps(tau, 0) - 1 with the fitted tau, tau_th; '
          'approx = -k (tau_th/tau) / (1 - exp(-250/tau)), k = g (gd_rise) or 1 (convolution)')


def plot_model_explanation(tau_th=2.6, taus=(('0 ppm', None), ('50 ppm', 155.0), ('500 ppm', 78.0)), roi=None,
                           window=None, t_zoom=20, name='capture_model_explanation'):
    """Explanatory plot of the gd_rise model, one column per Gd concentration (tau None -> TAU_H, i.e. g = 0).
    Top: lambda(t), capture rate per still-free neutron [1/µs]: on H (constant), on Gd (rises with tau_th), total.
    Bottom: captures per µs of v1 (pure exponential) and v2 (gd_rise), both normalised to the same captures in the ROI
    (as the efficiency correction does), with the difference of their areas in 0-250 µs in % of v1."""
    roi = ROI if roi is None else roi
    window = SCIENCE_VETO if window is None else window
    t = np.linspace(0.01, t_zoom, 2000)
    fig = new_figure(figsize=(12, 7))
    axes = fig.subplots(2, len(taus), gridspec_kw=dict(hspace=0.95, wspace=0.38, top=0.80, bottom=0.08))
    for k, (lab, tau) in enumerate(taus):
        tau = TAU_H if tau is None else tau
        g = float(gd_fraction(tau))
        ax, bx = axes[0, k], axes[1, k]
        lam_h, lam_gd = (1 - g) / tau * np.ones_like(t), g / tau * (1 - np.exp(-t / tau_th))
        ax.plot(t, lam_h, color=COLOR_PURE, ls='--')
        ax.plot(t, lam_gd, color=COLOR_ALT, ls=':')
        ax.plot(t, lam_h + lam_gd, color=COLOR_V2)
        ax.set_ylim(0, 1.25 / tau)
        ax.set_ylabel(r'$\lambda(t)$ [1/µs]')
        ax.set_title(rf'{lab}: $\tau$ = {tau:.0f} µs, g = {g:.2f}', fontsize=10)
        area = {}
        for th, color, ls in [(1e-9, COLOR_V1, '--'), (tau_th, COLOR_V2, '-')]:
            norm = 1 / (capture_cdf(roi[1], tau, th) - capture_cdf(roi[0], tau, th))
            area[th] = epsilon_time_window(tau, th, window, roi)
            bx.plot(t, norm * capture_pdf(t, tau, th), color=color, ls=ls)
        bx.text(0.97, 0.05, f'area in 0-250 µs\nv2 vs v1: {100 * (area[tau_th] / area[1e-9] - 1):+.1f}%',
                transform=bx.transAxes, ha='right', va='bottom', fontsize=9,
                bbox=dict(facecolor='white', alpha=0.85, edgecolor='none'))
        bx.set_ylim(0, None)
        bx.set_ylabel('captures per µs')
        for x in (ax, bx):
            x.set_xlim(0, t_zoom)
            x.set_xlabel('$t$ [µs]')
            x.grid(alpha=0.3)
    h = lambda c, ls: plt.Line2D([], [], color=c, ls=ls)
    top = [h(COLOR_PURE, '--'), h(COLOR_ALT, ':'), h(COLOR_V2, '-')]
    fig.legend(top, [r'on H: $(1-g)/\tau$, constant', r'on Gd: $g\,(1-e^{-t/\tau_{th}})/\tau$, rises with $\tau_{th}$',
                     r'total $\lambda(t)$'], loc='lower center', bbox_to_anchor=(0.5, 0.855), ncol=3, fontsize=9,
               frameon=False)
    fig.text(0.5, 0.93, 'Capture rate per neutron not yet captured', ha='center', fontsize=11)
    y_b = axes[1, 0].get_position().y1
    fig.legend([h(COLOR_V1, '--'), h(COLOR_V2, '-')], ['v1: pure exponential', r'v2: with thermalisation'],
               loc='lower center', bbox_to_anchor=(0.5, y_b + 0.01), ncol=2, fontsize=9, frameon=False)
    fig.text(0.5, y_b + 0.06, r'Captures per µs: $f(t) = \lambda(t)\,S(t)$, v1 and v2 normalised to the same counts '
             f'in the ROI {roi} µs', ha='center', fontsize=11)
    fig.suptitle(rf'gd_rise model with $\tau_{{th}}$ = {tau_th:.1f} µs', fontsize=12, y=0.99)
    show(fig, name)


def plot_thermalisation_effect(tau, tau_th, roi=None, window=None, t_zoom=20, label='500 ppm',
                               name='thermalisation_effect'):
    """Best-fit model (v2) vs pure exponential with the same tau (v1), both normalised to the same captures in the ROI
    (what the efficiency correction does). Shaded: area of v2 in the veto window 0-250 µs; hatched: area that v1 adds
    in the first µs. Box: areas in 0-250 µs in units of the ROI counts and their difference in % of v1."""
    roi = ROI if roi is None else roi
    window = SCIENCE_VETO if window is None else window
    models = {'v1': (1e-9, COLOR_PURE, '--'), 'v2': (tau_th, COLOR_V2, '-')}
    norm = {k: 1 / (capture_cdf(roi[1], tau, th) - capture_cdf(roi[0], tau, th)) for k, (th, _, _) in models.items()}
    area = {k: epsilon_time_window(tau, th, window, roi) for k, (th, _, _) in models.items()}
    fig = new_figure(figsize=(11, 4))
    axes = fig.subplots(1, 2, gridspec_kw=dict(wspace=0.25, top=0.72))
    for ax, (lo, hi) in zip(axes, [(0, roi[1] + 20), (0, t_zoom)]):
        x = np.linspace(lo + 0.01, hi, 4000)
        y = {k: norm[k] * capture_pdf(x, tau, th) for k, (th, _, _) in models.items()}
        for k, (th, color, ls) in models.items():
            ax.plot(x, y[k], color=color, ls=ls)
        sv = (x >= window[0]) & (x <= window[1])
        ax.fill_between(x[sv], 0, y['v2'][sv], color=COLOR_V2, alpha=0.15, ec=None)
        ax.fill_between(x[sv], y['v2'][sv], y['v1'][sv], facecolor='none', edgecolor=COLOR_PURE, hatch='///', lw=0)
        ax.axvspan(*roi, color='gray', alpha=0.08, ec=None)
        ax.set_xlim(lo, hi)
        ax.set_ylim(0, None)
        ax.set_xlabel('$t$ [µs]')
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('captures per µs\n(1 capture in the ROI)')
    axes[0].set_title(f'full range (ROI {roi[0]}-{roi[1]} µs in gray)', fontsize=10)
    axes[1].set_title('zoom on the first µs', fontsize=10)
    a1, a2 = area['v1'], area['v2']
    axes[1].text(0.97, 0.05, f'area in 0-250 µs (ROI = 1):\nv1 {a1:.3f}, v2 {a2:.3f}\n'
                 f'v2 vs v1: {a2 - a1:+.3f} = {100 * (a2 / a1 - 1):+.1f}% of v1',
                 transform=axes[1].transAxes, ha='right', va='bottom', fontsize=9,
                 bbox=dict(facecolor='white', alpha=0.85, edgecolor='none'))
    handles = [plt.Line2D([], [], color=COLOR_PURE, ls='--'), plt.Line2D([], [], color=COLOR_V2),
               plt.Rectangle((0, 0), 1, 1, color=COLOR_V2, alpha=0.15),
               plt.Rectangle((0, 0), 1, 1, facecolor='none', edgecolor=COLOR_PURE, hatch='///', lw=0)]
    fig_legend_top(fig, handles, ['v1: pure exponential (same $\\tau$)', 'v2: with thermalisation',
                                  'area of v2 in 0-250 µs', 'extra area of v1 (first µs)'], ncol=2, fontsize=9)
    suptitle_above(fig, rf'{label}, best fit: $\tau$ = {tau:.1f} µs, $\tau_{{th}}$ = {tau_th:.2f} µs, '
                        f'g = {float(gd_fraction(tau)):.2f}', fontsize=12)
    show(fig, name)


def capture_components(t, tau, tau_th):
    """Captures per µs on H and on Gd for one neutron (gd_rise): lambda_H S(t) and lambda_Gd(t) S(t)."""
    g = gd_fraction(tau)
    S = np.exp(-_gd_rise_integral(np.clip(t, 0, None), tau, np.maximum(tau_th, 1e-12)))
    return (1 - g) / tau * S, g / tau * (1 - np.exp(-t / tau_th)) * S


def plot_capture_components(dts, areas, n_nrs, fit, label, area_cut=60, t_max=40, bw=1.0, scale=(10, 100), name=None):
    """Early NV events split by area: < area_cut (mostly H captures, 2.2 MeV gamma) and >= area_cut (mostly Gd
    captures, ~8 MeV cascade), datasets of a group summed. Data: background-subtracted NV events per µs per NR.
    Lines: expected time shape of captures on H, lambda_H S(t) (no rise), and on Gd, lambda_Gd(t) S(t) (rise with
    tau_th), from the fit (tau, tau_th), each scaled to the data in `scale` µs, where the rise is over."""
    edges = np.arange(DEAD_TIME[1], t_max + bw / 2, bw)
    c, w = 0.5 * (edges[1:] + edges[:-1]), np.diff(edges)
    tau, tau_th = fit['tau'], fit['tau_th']
    n_nr = sum(n_nrs.values())
    tt = np.linspace(0.01, max(t_max, scale[1]), 2000)
    shapes = dict(zip(('H', 'Gd'), capture_components(tt, tau, tau_th)))
    in_scale = (tt >= scale[0]) & (tt < scale[1])
    fig = new_figure(figsize=(11, 4))
    axes = fig.subplots(1, 2, gridspec_kw=dict(wspace=0.25, top=0.74))
    for ax, (title, sel, color) in zip(axes, [(f'area < {area_cut} PE: mostly captures on H', lambda a: a < area_cut, 'C0'),
                                              (f'area $\\geq$ {area_cut} PE: mostly captures on Gd',
                                               lambda a: a >= area_cut, 'C1')]):
        cnt, bkg_n = np.zeros(len(c)), np.zeros(len(c))
        late, late_bkg = 0.0, 0.0
        for key, dt in dts.items():
            m = sel(areas[key])
            cnt += np.histogram(dt[m], bins=edges)[0]
            b = bkg_rate(dt[m])
            bkg_n += b * w
            late += np.sum((dt[m] >= scale[0]) & (dt[m] < scale[1]))
            late_bkg += b * (scale[1] - scale[0])
        ax.errorbar(c, (cnt - bkg_n) / w / n_nr, np.sqrt(cnt) / w / n_nr, fmt='o', ms=3, color=color, elinewidth=1)
        late = (late - late_bkg) / n_nr
        for k, ls, lc in [('H', '--', COLOR_PURE), ('Gd', ':', COLOR_ALT)]:
            integ = getattr(np, 'trapezoid', None) or np.trapz
            ax.plot(tt, shapes[k] * late / integ(shapes[k][in_scale], tt[in_scale]), color=lc, ls=ls, lw=1.8)
        ax.axvspan(-0.1, DEAD_TIME[1], color='gray', alpha=0.4, ec=None)
        ax.set_xlim(0, t_max)
        ax.set_ylim(0, None)
        ax.set_xlabel('$T_{NV} - T_{S1}$ [µs]')
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('NV events per µs per NR\n(background subtracted)')
    handles = [plt.Line2D([], [], color='k', marker='o', ls='', ms=4), plt.Line2D([], [], color=COLOR_PURE, ls='--'),
               plt.Line2D([], [], color=COLOR_ALT, ls=':')]
    fig_legend_top(fig, handles, ['data', 'expected shape of captures on H: no rise',
                                  r'expected shape of captures on Gd: rise with $\tau_{th}$'], ncol=3, fontsize=9)
    suptitle_above(fig, rf'{label}: early NV events by area ($\tau$ = {tau:.0f} µs, $\tau_{{th}}$ = {tau_th:.1f} µs; '
                        f'lines scaled to the data in {scale[0]}-{scale[1]} µs)', fontsize=11)
    show(fig, name or f'capture_components_{label}')


def print_efficiency_by_cut(groups, cuts=None, thr=5):
    """Raw efficiency (ROI, nominal background) of the TPC triggers passing / failing each cut.
    groups: {label: [(tpc_selected, events_nv), ...]}; the datasets of a group are summed."""
    cuts = basic_cuts[len(minimal_cuts):] if cuts is None else cuts

    def eff(pairs, cut, value):
        dts, areas, n = [], [], 0
        for tpc, ev in pairs:
            sel = tpc[tpc[cut] == value]
            dt, a = get_dt(sel, ev, thr=0)
            dts.append(dt)
            areas.append(a)
            n += len(sel)
        return raw_efficiency(np.concatenate(dts), np.concatenate(areas), n, thr) + (n,) if n > 50 else (np.nan, np.nan, n)

    print(f'{"cut":26s} ' + ' '.join(f'{g:>36s}' for g in groups))
    for cut in cuts:
        row = []
        for pairs in groups.values():
            (ep, dp, _), (ef, df, nf) = eff(pairs, cut, True), eff(pairs, cut, False)
            row.append(f'{ep:.3f} / {ef:.3f}±{df:.3f} ({nf:5d}) {(ep - ef) / np.hypot(dp, df):+5.1f}σ')
        print(f'{cut:26s} ' + ' '.join(f'{x:>36s}' for x in row))
    print(f'raw efficiency in the ROI ({thr} PE): triggers passing / failing the cut (number failing), '
          'pull = (pass - fail)/error')


def plot_bkg_spectra(dt, area, label, regions=None, bins=None, name=None):
    """NV area spectrum (per µs) before the NR (REF_V1) and in the late sideband after it (REF),
    with their ratio: shows which kind of events make the higher background after the NR."""
    regions = [(REF_V1, 'before NR', 'C0'), (REF, 'after NR', 'C1')] if regions is None else regions
    bins = np.concatenate([np.arange(5, 30, 2.5), np.arange(30, 150, 10), [150, 200, 300]]) if bins is None else bins
    c = 0.5 * (bins[1:] + bins[:-1])
    fig = new_figure(figsize=(6, 4.5))
    ax, rax = fig.subplots(2, 1, sharex=True, gridspec_kw=dict(height_ratios=[3, 1.3]))
    h = []
    for (lo, hi), lab, color in regions:
        cnt, _ = np.histogram(area[(dt >= lo) & (dt < hi)], bins=bins)
        y, e = cnt / (hi - lo) / np.diff(bins), np.sqrt(cnt) / (hi - lo) / np.diff(bins)
        ax.errorbar(c, y, e, drawstyle='steps-mid', color=color, lw=1.5, elinewidth=1,
                    label=f'{lab} {(lo, hi)} µs: {cnt.sum() / (hi - lo):.2f} /µs')
        h.append((y, e))
    (y0, e0), (y1, e1) = h
    with np.errstate(all='ignore'):
        r = y1 / y0
        re = r * np.hypot(e1 / y1, e0 / y0)
    rax.errorbar(c, r, re, fmt='o', ms=3, color='k', elinewidth=1)
    rax.axhline(1, color='gray', lw=1)
    rax.set_ylim(0.6, 1.6)
    rax.set_ylabel('after / before')
    rax.set_xlabel('NV event area [PE]')
    rax.grid(alpha=0.3)
    ax.set_yscale('log')
    ax.set_ylabel('Events / µs / PE')
    ax.grid(alpha=0.3)
    legend_top(ax, ncol=1, fontsize=9)
    set_title(ax, label, fontsize=11)
    show(fig, name or f'bkg_spectra_{label}')


# ---------------------------------------------------------------------------
# Plots: capture-time distribution (note style)
# ---------------------------------------------------------------------------
def _model_counts(fit, edges):
    return fit['nsig'] * (capture_cdf(edges[1:], fit['tau'], fit['tau_th'])
                          - capture_cdf(edges[:-1], fit['tau'], fit['tau_th']))


def _fit_label(name, fit):
    if fit['tau_th_fixed'] is not None and fit['tau_th_fixed'] <= TAU_TH_PURE_EXP:
        return rf'{name}: $\tau$ = {fit["tau"]:.1f} µs'
    return rf'{name}: $\tau$ = {fit["tau"]:.1f} µs, $\tau_{{th}}$ = {fit["tau_th"]:.2f} µs'


def _residual_axis(rax):
    rax.fill_between((-1e4, 1e4), -2, 2, alpha=0.3, color=COLOR_V2, ec=None)
    rax.fill_between((-1e4, 1e4), -1, 1, alpha=0.3, color=COLOR_V2, ec=None)
    rax.axhline(0, color=COLOR_V2, lw=1.5)
    rax.set_ylim(-3, 3)
    rax.set_yticks([-2, 0, 2])
    rax.set_ylabel(r'Res [$\sigma$]')
    rax.set_xlabel('$T_{NV} - T_{S1}$ [µs]')


def _roi_from_v1(dt, bkg, tau_v1):
    """Normalisation of a pure exponential (v1 tau) to the bkg-subtracted ROI counts (v1 correction)."""
    n_roi = np.sum((dt >= ROI[0]) & (dt < ROI[1])) - bkg * (ROI[1] - ROI[0])
    return n_roi / (capture_cdf(ROI[1], tau_v1, 0.0) - capture_cdf(ROI[0], tau_v1, 0.0))


def mark_prompt_and_t_start(ax, t_start):
    """Gray band: prompt 4.4 MeV gamma NV event and NV dead time after it (|dt| < 0.5 µs); dashed line and text:
    start of the capture-time fit."""
    ax.axvspan(-0.1, DEAD_TIME[1], color='gray', alpha=0.4, ec=None)
    ax.axvline(t_start, color='gray', ls='--', lw=1)
    ax.text(t_start + 0.3, 0.97, rf'$t_{{start}}$ = {t_start:g} µs', transform=ax.get_xaxis_transform(),
            ha='left', va='top', fontsize=8, color='gray')


def v1_v2_text(ax, area_v1, area_v2, x=0.97, y=0.05):
    """Box with the difference of the area of the v2 and v1 curves in the veto window 0-250 µs, in % of v1, for the
    same counts in the ROI (area_v* = captures(0-250 µs) / captures(ROI), as from epsilon_time_window)."""
    ax.text(x, y, f'area in 0-250 µs (same counts in the ROI):\nv2 vs v1: {100 * (area_v2 / area_v1 - 1):+.1f}%',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=9,
            bbox=dict(facecolor='white', alpha=0.85, edgecolor='none'))


def plot_time_fit(dt, fit, fit_pure, m_old=None, title='', nbins=250, bw_zoom=0.5, zoom=(-1, 30), name=None,
                  bkg_levels=None):
    """Left: full window as in the note (log, residuals of the v2 fit). Right: zoom on the rise.
    Curves: v2 (model MODEL, purple) and v1 (gray, pure exponential): legacy fit on the left, v1 correction
    (pure exp. with v1 tau normalised to the ROI) on the right.
    bkg_levels: (after, before) background rates, drawn as reference lines."""
    fig = new_figure(figsize=(12, 5))
    gs = fig.add_gridspec(5, 2)
    axes = [fig.add_subplot(gs[:4, i]) for i in range(2)]
    res_axes = [fig.add_subplot(gs[4, i], sharex=axes[i]) for i in range(2)]
    bkg, tau_v1 = fit['bkg'], (m_old.values['tau'] if m_old is not None else None)

    for k, (ax, rax) in enumerate(zip(axes, res_axes)):
        lo, hi = (OFFSET, OFFSET + WINDOW_LENGTH) if k == 0 else zoom
        nb = nbins if k == 0 else int(round((hi - lo) / bw_zoom))
        edges = np.linspace(lo, hi, nb + 1)
        bw = edges[1] - edges[0]
        c = 0.5 * (edges[1:] + edges[:-1])
        cnt, _ = np.histogram(dt, bins=edges)
        if k == 0:
            ax.hist(dt, bins=edges, histtype='step', color='k', lw=1, label='data')
        else:
            ok = edges[:-1] >= DEAD_TIME[1]     # prompt-peak bins are off scale: not drawn
            ax.errorbar(c[ok], cnt[ok], np.sqrt(cnt[ok]), fmt='.', color='k', ms=4, elinewidth=1, label='data')
        # fitted range: [t_start, end) and, with FIT_FULL_WINDOW, also PRE_WINDOW before the NR
        in_fit = (c >= fit['t_start']) | ((c < PRE_WINDOW[1]) if FIT_FULL_WINDOW else False)
        for f, lab, color, ls, lw in [(fit, 'v2: with thermalisation', COLOR_V2, '-', 2)]:
            pred = _model_counts(f, edges) + np.where(c < 0, f['bkg'], f['bkg_post']) * bw
            ax.step(c, np.where(in_fit, pred, np.nan), where='mid', color=color, ls=ls, lw=lw,
                    label=_fit_label(lab, f) if k == 0 else None)
            if f is fit:
                with np.errstate(all='ignore'):
                    res = np.where(in_fit & (cnt > 0), (cnt - pred) / np.sqrt(cnt), np.nan)
                rax.plot(c, res, '.', color='k', ms=3)
        if m_old is not None:
            if k == 0:
                x = np.linspace(lo, hi, 4000)
                ax.plot(x, legacy_fit_model(x, *m_old.values)[1] * bw, color=COLOR_V1, ls=':', lw=1.5,
                        label=rf'v1 fit: $\tau$ = {tau_v1:.1f} µs')
            else:
                x = np.linspace(0, hi, 1000)
                ax.plot(x, _roi_from_v1(dt, bkg, tau_v1) * capture_pdf(x, tau_v1, 1e-9) * bw + bkg * bw,
                        color=COLOR_V1, ls='-.', lw=1.5, label=r'v1 correction: pure exp., v1 $\tau$, normalised to ROI')
        ax.axvspan(*ROI, color=COLOR_V2, alpha=0.2, ec=None)
        ax.axvspan(*REF, color='orange', alpha=0.2, ec=None)
        ax.axvspan(*REF_V1, color='orange', alpha=0.2, ec=None)
        if k == 1:
            mark_prompt_and_t_start(ax, fit['t_start'])
        if k == 0:
            lab = 'bkg fitted (one constant)' if FIT_FULL_WINDOW else f'bkg ({BKG_NOMINAL} sidebands)'
            ax.hlines(bkg * bw, lo, hi, color='orange', lw=1.5, label=f'{lab}: {bkg:.2f}/µs')
            if bkg_levels is not None:
                ax.hlines(bkg_levels[0] * bw, 0, hi, color='orange', lw=1, ls='--', label=f'sideband after NR: {bkg_levels[0]:.2f}/µs')
                ax.hlines(bkg_levels[1] * bw, lo, 0, color='orange', lw=1, ls=':', label=f'sideband before NR: {bkg_levels[1]:.2f}/µs')
        ax.set_xlim(lo, hi)
        ax.tick_params(axis='x', labelbottom=False)
        ax.grid(alpha=0.3)
        _residual_axis(rax)
        rax.set_xlim(lo, hi)

    axes[0].set_yscale('log')
    axes[0].set_ylim(1, 10 ** 4)
    axes[0].set_ylabel('#Entries per bin')
    axes[1].set_ylabel(f'#Entries / {bw_zoom:g} µs')
    edges = np.arange(zoom[0], zoom[1] + bw_zoom / 2, bw_zoom)
    cnt, _ = np.histogram(dt, bins=edges)
    axes[1].set_ylim(0, 1.3 * cnt[edges[:-1] >= DEAD_TIME[1]].max())
    if m_old is not None:
        v1_v2_text(axes[1], epsilon_time_window(tau_v1, 0.0), epsilon_time_window(fit['tau'], fit['tau_th']))
    axes[0].text(0.97, 0.62, rf'$\tau$ = {fit["tau"]:.1f} $\pm$ {fit["dtau"]:.1f} µs' '\n'
                 rf'$\tau_{{th}}$ = {fit["tau_th"]:.2f} $\pm$ {fit["dtau_th"]:.2f} µs',
                 transform=axes[0].transAxes, fontsize=10, va='top', ha='right',
                 bbox=dict(facecolor='white', alpha=0.6, edgecolor='none'))
    legend_top(axes[0], fontsize=9, ncol=2)
    legend_top(axes[1], fontsize=9, ncol=1)
    suptitle_above(fig, title, fontsize=13)
    show(fig, name)


def plot_moderation(dt, n_nr, label, t_start=None, bw=0.5, t_max=30, tau_th_ref=None, name=None):
    """Bkg-subtracted capture rate per NR in [0, t_max] µs (linear) with the v2 fit, the pure exponential
    and the model with tau_th fixed to `tau_th_ref` (default: SR3 2500 ppm); right: profile likelihood of tau_th
    with 1 and 2 sigma bands."""
    tau_th_ref = (sr3_equivalent_tau_th() if MODEL == 'gd_rise' else TAU_TH_SR3_2500PPM) if tau_th_ref is None else tau_th_ref
    fits = [(fit_capture_time(dt, t_start), 'v2: with thermalisation (free)', COLOR_V2, '-'),
            (fit_capture_time(dt, t_start, tau_th_fixed=TAU_TH_PURE_EXP), 'v1 model: pure exp.', COLOR_PURE, '--'),
            (fit_capture_time(dt, t_start, tau_th_fixed=tau_th_ref), r'$\tau_{th}$ fixed to SR3 equivalent', COLOR_ALT, ':')]
    grid, prof = profile_tau_th(dt, t_start=t_start)

    fig = new_figure(figsize=(11, 4.2))
    ax, axp = fig.subplots(1, 2, gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.25))
    edges = np.arange(0, t_max + bw / 2, bw)
    c = 0.5 * (edges[1:] + edges[:-1])
    cnt, _ = np.histogram(dt, bins=edges)
    bkg = fits[0][0]['bkg']
    ok = edges[:-1] >= DEAD_TIME[1]          # drop prompt peak / dead-time bins
    rate, rate_err = (cnt - bkg * bw) / (n_nr * bw), np.sqrt(cnt) / (n_nr * bw)
    ax.errorbar(c[ok], rate[ok], rate_err[ok], fmt='.', color='k', ms=4, elinewidth=1, label='data (bkg subtracted)')
    x = np.linspace(DEAD_TIME[1], t_max, 1000)
    for f, lab, color, ls in fits:
        dnll = 2 * (f['nll'] - fits[0][0]['nll'])
        ax.plot(x, f['nsig'] * capture_pdf(x, f['tau'], f['tau_th']) / n_nr, color=color, ls=ls,
                label=f'{_fit_label(lab, f)}  ($-2\\Delta\\ln L$ = {dnll:.1f})')
    mark_prompt_and_t_start(ax, fits[0][0]['t_start'])
    v1_v2_text(ax, epsilon_time_window(fits[1][0]['tau'], 0.0), epsilon_time_window(fits[0][0]['tau'], fits[0][0]['tau_th']))
    ax.set_xlim(0, t_max)
    ax.set_ylim(0, 1.3 * np.max(rate[ok]))
    ax.set_xlabel('$T_{NV} - T_{S1}$ [µs]')
    ax.set_ylabel('Captures per NR [1/µs]')
    ax.grid(alpha=0.3)
    legend_top(ax, fontsize=9, ncol=1)

    draw_profile(axp, grid, prof, COLOR_V2)
    axp.axvline(tau_th_ref, color=COLOR_ALT, ls=':', lw=1.5, label=rf'SR3 equivalent: $\tau_{{th}}$ = {tau_th_ref:.2f} µs')
    _profile_axes(axp)
    axp.set_ylim(0, 15)
    axp.set_xlim(0, grid.max())
    legend_top(axp, fontsize=8, ncol=1)
    suptitle_above(fig, label, fontsize=13)
    show(fig, name or f'moderation_{label}')
    return fits[0][0], grid, prof


def gd_like_fraction(dt, area, edges=(0.5, 2, 4, 6, 10, 20, 30, 60, 100, 200, 630), area_cut=60, ref=None):
    """Background-subtracted fraction of NV events with area >= area_cut (Gd-capture-like, 8 MeV cascade)
    in bins of dt. H captures (2.2 MeV) are mostly below area_cut."""
    regs = _regions(ref)
    in_ref = np.zeros(len(dt), bool)
    for lo, hi in regs:
        in_ref |= (dt >= lo) & (dt < hi)
    length = sum(hi - lo for lo, hi in regs)
    rate_b, frac_b = in_ref.sum() / length, np.mean(area[in_ref] >= area_cut)
    edges = np.asarray(edges, float)
    frac, err = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (dt >= lo) & (dt < hi)
        nb = rate_b * (hi - lo)
        sig = s.sum() - nb
        f = (np.sum(area[s] >= area_cut) - nb * frac_b) / sig
        frac.append(f)
        err.append(np.sqrt(max(f * (1 - f), 0) / sig) if sig > 0 else np.nan)
    return edges, np.array(frac), np.array(err)


def plot_gd_like_fraction(dts, areas, area_cut=60, name='gd_like_fraction_vs_time', title=''):
    """Fraction of Gd-like (high area) captures vs time for several datasets (log time axis)."""
    fig = new_figure(figsize=(6.5, 4))
    ax = fig.add_subplot(111)
    for i, lab in enumerate(dts):
        edges, f, e = gd_like_fraction(dts[lab], areas[lab], area_cut=area_cut)
        c = np.sqrt(edges[1:] * edges[:-1])
        ax.errorbar(c * (1 + 0.03 * (i - len(dts) / 2)), f, e, xerr=None, marker='o', ms=4, ls='-', lw=1,
                    capsize=2, color=f'C{i}', label=lab)
    ax.set_xscale('log')
    ax.set_xlabel('$T_{NV} - T_{S1}$ [µs]')
    ax.set_ylabel(f'fraction of captures with area $\\geq$ {area_cut} PE')
    ax.grid(alpha=0.3)
    legend_top(ax, fontsize=8, ncol=2, loc='upper left')
    set_title(ax, title or 'High-area (Gd-like) fraction of the captures vs time (bkg subtracted)', fontsize=12)
    show(fig, name)


def print_background_by_cut(data_sel, cuts=None):
    """Ratio of the NV event rate after (REF) / before (REF_V1) the NR, for TPC triggers passing or failing
    each cut. data_sel: {name: (tpc_selected, events_nv)}."""
    cuts = (minimal_cuts + basic_cuts[len(minimal_cuts):]) if cuts is None else cuts
    print(f'{"cut":28s} ' + ' '.join(f'{n[:22]:>23s}' for n in data_sel))
    for cut in cuts:
        row = []
        for tpc, ev in data_sel.values():
            vals = []
            for v in (True, False):
                sel = tpc[tpc[cut] == v]
                if len(sel) < 300:
                    vals.append('  -  ')
                    continue
                dt, _ = get_dt(sel, ev)
                vals.append(f'{bkg_rate(dt, REF) / bkg_rate(dt, REF_V1):.2f}')
            row.append(f'{vals[0]:>5s} / {vals[1]:>5s} ({np.mean(~tpc[cut]):4.0%})')
        print(f'{cut:28s} ' + ' '.join(f'{x:>23s}' for x in row))
    print('after/before NR background ratio for triggers passing / failing the cut (fraction failing in brackets)')


def early_capture_test(dt, n_nr, tau_v1, fit, fit_pure, window=None, bw=1.0):
    """How well each model predicts the captures at early times, i.e. the region the time-window
    correction extrapolates from the ROI. Every model is normalised to the background-subtracted
    counts in the ROI (as in the efficiency correction) and compared with the observed captures in
    `window` (default [T_START, 30] µs):
      v1   : pure exponential with the v1 capture time (what v1 assumed)
      pure : pure exponential fitted in [t_start, T_END)
      v2   : modified exponential (tau, tau_th) fitted in [t_start, T_END)
    Returns observed / predicted captures per NR, binned chi2 in the window and -2 Delta lnL (pure vs v2)."""
    a, b = (fit['t_start'], 30.0) if window is None else window
    bkg = fit['bkg']
    n_win = np.sum((dt >= a) & (dt < b))
    n_roi = np.sum((dt >= ROI[0]) & (dt < ROI[1])) - bkg * (ROI[1] - ROI[0])
    edges = np.arange(a, b + bw / 2, bw)
    cnt, _ = np.histogram(dt, bins=edges)
    out = dict(obs=(n_win - bkg * (b - a)) / n_nr, obs_err=np.sqrt(n_win) / n_nr, window=(a, b),
               dnll_pure=2 * (fit_pure['nll'] - fit['nll']))
    for m, (tau, tau_th) in [('v1', (tau_v1, 0.0)), ('pure', (fit_pure['tau'], 0.0)),
                             ('v2', (fit['tau'], fit['tau_th']))]:
        norm = n_roi / (capture_cdf(ROI[1], tau, tau_th) - capture_cdf(ROI[0], tau, tau_th))
        mu = norm * (capture_cdf(edges[1:], tau, tau_th) - capture_cdf(edges[:-1], tau, tau_th)) + bkg * bw
        out[f'pred_{m}'] = norm * (capture_cdf(b, tau, tau_th) - capture_cdf(a, tau, tau_th)) / n_nr
        out[f'chi2_{m}'] = np.sum((cnt - mu) ** 2 / mu)
        out[f'cum_{m}'] = (tau, tau_th, norm)
    out['ndf'] = len(cnt)
    return out


def print_early_capture_test(tests):
    print(f'{"dataset":28s} {"obs/NR":>15s} {"pred v1":>8s} {"pred pure":>9s} {"pred v2":>8s} '
          f'{"v1/obs":>7s} {"pure/obs":>8s} {"v2/obs":>7s}  {"chi2/ndf v1":>11s} {"pure":>7s} {"v2":>7s} {"-2dlnL":>7s}')
    print('-' * 132)
    tot = 0.0
    for lab, t in tests.items():
        r = {m: t[f'pred_{m}'] / t['obs'] for m in ('v1', 'pure', 'v2')}
        print(f'{lab:28s} {t["obs"]:.4f}±{t["obs_err"]:.4f} {t["pred_v1"]:8.4f} {t["pred_pure"]:9.4f} {t["pred_v2"]:8.4f} '
              f'{r["v1"]:7.3f} {r["pure"]:8.3f} {r["v2"]:7.3f}  {t["chi2_v1"]:6.1f}/{t["ndf"]:<4d} '
              f'{t["chi2_pure"]:7.1f} {t["chi2_v2"]:7.1f} {t["dnll_pure"]:7.1f}')
        if '500ppm' in lab:
            tot += t['dnll_pure']
    a, b = next(iter(tests.values()))['window']
    print(f'captures per NR in [{a:g}, {b:g}) µs, background subtracted; models normalised to the ROI counts '
          f'(as in the efficiency correction); obs. relative error = obs_err/obs')
    print(f'-2 Delta lnL (pure exp. vs modified, 1 extra parameter): sum over 500 ppm datasets = {tot:.1f} '
          f'-> ~{np.sqrt(max(tot, 0)):.1f} sigma')


def plot_capture_spectrum(dt, area, title='', name=None):
    """v1 style: NV area in ROI (purple) and REF (orange)."""
    fig = new_figure(figsize=(6, 4))
    ax = fig.add_subplot(111)
    for (lo, hi), color in [(ROI, COLOR_V2), (REF, 'orange')]:
        cnt, edges, _ = ax.hist(area[(dt >= lo) & (dt < hi)], bins=200, range=(0, 200), histtype='step',
                                color=color, label=f'${lo}$ µs < $T_{{NV}} - T_{{S1}}$ < ${hi}$ µs')
        ax.errorbar(0.5 * (edges[1:] + edges[:-1]), cnt, np.sqrt(cnt), ls='', color=color)
    ax.set_xlim(0, 150)
    ax.set_ylabel('Counts [PE$^{-1}$]')
    ax.set_xlabel('Area [PE]')
    ax.grid(alpha=0.3)
    legend_top(ax, ncol=1, fontsize=10)
    set_title(ax, title, fontsize=11)
    show(fig, name)


# ---------------------------------------------------------------------------
# Plots: efficiency (note style)
# ---------------------------------------------------------------------------
SERIES = [
    ("0_250_us_TopCW7d8m_500ppm_2025", "TopCW7d8m, 500 ppm (2025)", "o"),
    ("0_250_us_BottomCW10d3m_500ppm_2025", "BottomCW10d3m, 500 ppm (2025)", "o"),
    ("0_250_us_TopCW7d8m_500ppm_2024", "TopCW7d8m, 500 ppm (2024)", "o"),
    ("0_250_us_BottomCW10d3m_500ppm_2024", "BottomCW10d3m, 500 ppm (2024)", "o"),
    ("0_250_us_TopCW7d8m_50ppm_2023", "TopCW7d8m, 50 ppm (2023)", "^"),
    ("0_250_us_BottomCW10d3m_50ppm_2023", "BottomCW10d3m, 50 ppm (2023)", "^"),
    ("0_250_us_TopCW7d8m_0ppm_2023", "TopCW7d8m, 0 ppm (2023)", "s"),
]
KEY_LABEL = {'nv_tagging_efficiency': 'v2', 'nv_tagging_efficiency_old': 'v1',
             'nv_tagging_efficiency_direct': 'direct count'}


def plot_nv_tagging_efficiency(results, selection, title, key='nv_tagging_efficiency', x_ref=5):
    """Efficiency vs NV area threshold; values at x_ref in the legend (as in the note)."""
    fig = new_figure(figsize=(8, 5))
    ax = fig.add_subplot(111)
    for j, (k, label, marker) in enumerate(SERIES):
        if k not in results:
            continue
        x, y, yerr = results[k][selection][key]
        e, d = eff_at((x, y, yerr), x_ref)
        ax.errorbar(x, y, yerr, ls='', marker=marker, ms=4, capsize=2, elinewidth=1, color=f'C{j}',
                    label=f'{label}: {100 * e:.1f} ± {100 * d:.1f}%')
    ax.set_ylim(0, 1.0)
    ax.set_xlabel('Events NV area threshold [PE]')
    ax.set_ylabel('Neutron tagging efficiency')
    ax.set_xticks(np.arange(5, 26, 5))
    ax.grid(alpha=0.3)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    legend_top(ax, ncol=2, fontsize=8, title=f'efficiency at {x_ref} PE', title_fontsize=8)
    set_title(ax, f'{title} [{KEY_LABEL.get(key, key)}]', fontsize=12)
    show(fig, f'eff_vs_threshold_{selection}_{KEY_LABEL.get(key, key)}')


def plot_old_vs_new(results, selection, thr=5):
    """Efficiency at one threshold for each dataset: v1, v2, direct count."""
    keys = [k for k, _, _ in SERIES if k in results]
    x = np.arange(len(keys))
    fig = new_figure(figsize=(8, 4))
    ax = fig.add_subplot(111)
    for i, (key, label, color) in enumerate([('nv_tagging_efficiency_old', 'v1: pure exponential', COLOR_V1),
                                             ('nv_tagging_efficiency', 'v2: modified exponential', 'C0'),
                                             ('nv_tagging_efficiency_direct', 'v2: direct count', COLOR_ALT)]):
        val = np.array([eff_at(results[k][selection][key], thr) for k in keys])
        ax.errorbar(x + (i - 1) * 0.15, val[:, 0], val[:, 1], ls='', marker='o', ms=6, capsize=3,
                    color=color, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([k.replace('0_250_us_', '') for k in keys], rotation=30, ha='right', fontsize=9)
    ax.set_ylabel(f'Tagging efficiency (area $\\geq$ {thr} PE)')
    ax.grid(alpha=0.3)
    legend_top(ax, fontsize=10, ncol=3)
    set_title(ax, f'Selection: {selection}', fontsize=12)
    show(fig, f'v1_vs_v2_{selection}')


def _panels(fig, n):
    axes = fig.subplots(4, 2, gridspec_kw=dict(hspace=0.9, wspace=0.25, top=0.9, bottom=0.07)).flatten()
    for ax in axes[n:]:
        ax.axis('off')
    return axes


def plot_selection_comparison(results, keys, thr=5, ylims=None):
    """Efficiency for each NR selection (note Fig. 9), v2 (C0) and v1 (gray)."""
    sels = ['no_selection', 'fid_vol', 'cs1_thres', 'fid_vol_cs1_thres', 'fid_vol_and_cuts',
            'fid_vol_cs1_thres_single_scatter', 'inf_time_window_fid_vol_cs1_thres', 'inf_time_window_fid_vol_and_cuts']
    fig = new_figure(figsize=(11, 12))
    styles = [('nv_tagging_efficiency_old', 'v1', COLOR_V1), ('nv_tagging_efficiency', 'v2', 'C0')]
    handles = [plt.Line2D([], [], color=c, marker='o', ls='') for _, _, c in styles]
    axes = _panels(fig, len(keys))
    x = np.arange(len(sels))
    for i, k in enumerate(keys):
        ax = axes[i]
        for j, (key, lab, color) in enumerate(styles):
            val = np.array([eff_at(results[k][s][key], thr) for s in sels])
            ax.errorbar(x + (j - 0.5) * 0.2, val[:, 0], val[:, 1], ls='', marker='o', ms=5, capsize=2, color=color)
        if ylims is not None:
            ax.set_ylim(*ylims[i])
        ax.set_xticks(x)
        ax.set_xticklabels(sels, rotation=30, ha='right', fontsize=7)
        ax.set_title(k.replace('0_250_us_', ''), fontsize=9)
        ax.grid(alpha=0.3)
    fig_legend_top(fig, handles, [lab for _, lab, _ in styles], ncol=len(styles), fontsize=10)
    suptitle_above(fig, f'NV tagging efficiency per NR selection (area $\\geq$ {thr} PE)', fontsize=13)
    show(fig, 'eff_per_selection')


def plot_cs1_bins(results, keys, key='nv_tagging_efficiency', thr=5):
    """Efficiency in cS1 bins (note Fig. 10): FV (C0, X) and FV + basic cuts (C1, o)."""
    fig = new_figure(figsize=(11, 12))
    styles = [('cs1_bins_fid_vol', 'FV', 'X', 'C0'), ('cs1_bins_fid_vol_and_cuts', 'FV + basic cuts', 'o', 'C1')]
    handles = [plt.Line2D([], [], color=c, marker=m, ls='', ms=8) for _, _, m, c in styles]
    axes = _panels(fig, len(keys))
    for i, k in enumerate(keys):
        ax = axes[i]
        bins = list(results[k]['cs1_bins_fid_vol'].keys())
        x = np.arange(len(bins))
        for j, (sel, lab, marker, color) in enumerate(styles):
            val = np.array([eff_at(results[k][sel][b][key], thr) for b in bins])
            ax.errorbar(x + (j - 0.5) * 0.16, val[:, 0], val[:, 1], ls='', marker=marker, ms=6, capsize=3, color=color)
        ax.set_xticks(x)
        ax.set_xticklabels([f'{b} PE' for b in bins], rotation=30, ha='right', fontsize=8)
        ax.set_ylabel('NV tagging efficiency', fontsize=9)
        ax.set_title(k.replace("0_250_us_", ""), fontsize=9)
        ax.grid(alpha=0.3)
    fig_legend_top(fig, handles, [lab for _, lab, _, _ in styles], ncol=len(styles), fontsize=10)
    suptitle_above(fig, f'NV tagging efficiency in cS1 bins [{KEY_LABEL.get(key, key)}]', fontsize=13)
    show(fig, f'eff_cs1_bins_{KEY_LABEL.get(key, key)}')


def plot_capture_spectra(results, keys, selection, title, rebin=4):
    """Bkg-subtracted capture spectra normalised to the number of NRs (note Fig. 7)."""
    fig = new_figure(figsize=(6.5, 4))
    ax = fig.add_subplot(111)
    for i, k in enumerate(keys):
        d = results[k][selection]
        x, y, yerr = rebin_histogram(d['x_ncapt_spectrum'], d['y_ncapt_spectrum'], d['y_err_ncapt_spectrum'], rebin)
        n = d['n_events_nr_tpc']
        ax.errorbar(x, y / n, yerr / n, marker='', ls='-', lw=1.5, elinewidth=1, drawstyle='steps-mid',
                    color=f'C{i}', label=k)
    ax.set_xlim(0, 200)
    ax.grid(alpha=0.3)
    ax.set_ylabel('Fraction of NR tagged per NV area bin')
    ax.set_xlabel('NV event area [PE]')
    legend_top(ax, ncol=1, fontsize=9)
    set_title(ax, f'{title}, selection: {selection}', fontsize=11)
    show(fig, f'ncapt_spectra_{title}_{selection}')


def rebin_histogram(x, y, y_err, rebin_factor):

    if rebin_factor < 1:
        raise ValueError("Rebin factor must be >= 1")

    new_bins = len(y) // rebin_factor

    new_x = np.zeros(new_bins)
    new_y = np.zeros(new_bins)
    new_y_err = np.zeros(new_bins)

    for i in range(new_bins):
        start = i * rebin_factor
        end = start + rebin_factor
        new_x[i] = np.mean(x[start:end])
        new_y[i] = np.sum(y[start:end])
        new_y_err[i] = np.sqrt(np.sum(y_err[start:end] ** 2))

    return new_x, new_y, new_y_err


def print_nested_keys_pretty(d, level=0):
    for k, v in d.items():
        print("  " * level + f"- {k}")
        if isinstance(v, dict):
            print_nested_keys_pretty(v, level + 1)


# ---------------------------------------------------------------------------
# Time evolution in SR2
# ---------------------------------------------------------------------------
def gd_insertion_colors(ax, y_text=0.6, size_text=10):
    """Gd insertion periods; y_text in axes fraction (text never leaves the axes)."""
    steps = [
        (datetime.datetime(2023, 10, 5), datetime.datetime(2023, 10, 18, 17, 0), "red", 0.10, "1.5 kg GdSO", datetime.datetime(2023, 10, 7)),
        (datetime.datetime(2023, 10, 18, 17, 0), datetime.datetime(2023, 10, 26, 13, 55), "orange", 0.1, "2.5 kg GdSO", datetime.datetime(2023, 10, 20)),
        (datetime.datetime(2023, 10, 26, 13, 55), datetime.datetime(2023, 11, 7, 13, 55), "yellow", 0.15, "12.5 kg GdSO", datetime.datetime(2023, 10, 28)),
        (datetime.datetime(2023, 11, 7, 13, 55), datetime.datetime(2023, 11, 29, 15, 10), "green", 0.2, "32.5 kg GdSO", datetime.datetime(2023, 11, 9)),
        (datetime.datetime(2023, 11, 29, 15, 10), datetime.datetime(2023, 12, 14, 11, 36), "turquoise", 0.2, "152.5 kg GdSO", datetime.datetime(2023, 12, 1)),
        (datetime.datetime(2023, 12, 14, 11, 36), datetime.datetime(2023, 12, 15, 11, 0), "royalblue", 0.2, "352.5 kg GdSO", datetime.datetime(2023, 12, 17)),
        (datetime.datetime(2023, 12, 15, 11, 0), datetime.datetime(2025, 3, 25, 14, 50), "darkviolet", 0.2, "Water draining", datetime.datetime(2025, 4, 15)),
        (datetime.datetime(2025, 3, 25, 14, 50), datetime.datetime(2025, 5, 1), "gray", 0.2, None, None),
    ]
    ax.axvline(datetime.datetime(2023, 10, 5), color="red", lw=1, ls="--")
    for t0, t1, color, alpha, text, t_text in steps:
        ax.axvspan(t0, t1, facecolor=color, alpha=alpha, zorder=-1)
        if text:
            ax.text(t_text, y_text, text, rotation="vertical", fontsize=size_text, zorder=5, va="bottom",
                    transform=ax.get_xaxis_transform())


class EvaluateTaggingEfficiencyEvolution:
    """Step + linear model of the NV tagging efficiency vs time in SR2 and its livetime-weighted average.

    key: 'nv_tagging_efficiency' (v2), 'nv_tagging_efficiency_old' (v1) or 'nv_tagging_efficiency_direct'.
    runlist: path to sr2_runlist.h5 or a DataFrame with columns 'start', 'livetime'.
    error_mode: 'conservative' (default): statistical errors treated as fully correlated between periods
                (linear sum) + systematics in quadrature; 'uncorrelated': stat. errors independent.
    """

    def __init__(self, selection, results, key='nv_tagging_efficiency',
                 runlist="./data_ambe_linked/sr2_runlist.h5", error_mode='conservative'):
        self.selection, self.results, self.key, self.error_mode = selection, results, key, error_mode
        self.dsets_sr2_nv = pd.read_hdf(runlist, key="df") if isinstance(runlist, str) else runlist.copy()

        self.gd_insertion_times = [
            datetime.datetime(2023, 10, 5),          # 1.5 kg Gd
            datetime.datetime(2023, 10, 18, 17, 0),  # 2.5 kg
            datetime.datetime(2023, 10, 26, 13, 55), # 12.5 kg
            datetime.datetime(2023, 11, 7, 13, 55),  # 32.5 kg
            datetime.datetime(2023, 11, 29, 15, 10), # 152.5 kg
            datetime.datetime(2023, 12, 14, 11, 36), # 252.5 kg
            datetime.datetime(2023, 12, 15, 11, 0),  # 352.5 kg
            datetime.datetime(2024, 1, 1),           # 352.5 kg uniform
        ]
        self.x_top = [datetime.datetime(2023, 10, 1), datetime.datetime(2023, 11, 14, 9, 39),
                      datetime.datetime(2024, 2, 14, 10, 29), datetime.datetime(2025, 1, 29, 14, 43)]
        self.x_bottom = [datetime.datetime(2023, 11, 23, 9, 49), datetime.datetime(2024, 2, 1, 10, 21),
                         datetime.datetime(2025, 1, 27, 9, 56)]
        self.t_2024 = datetime.datetime(2024, 2, 14, 10, 29).timestamp()
        self.t_2025 = datetime.datetime(2025, 1, 29, 14, 43).timestamp()

        # MC simulation
        self.mc_inf = dict(ppm=[0, 50, 218, 500], eff=np.array([0.679, 0.685, 0.725, 0.772]),
                           err=np.array([0.009] * 4))
        self.mc_0_250 = dict(eff=[0.56, 0.582, 0.679, 0.781], err=[0.01] * 4)

        def get(name, i):
            return results[name][selection][key][i][0]

        def sys_v2(name, what):   # per-point systematics, only defined for the v2 efficiency
            return results[name][selection].get(what, 0.0) if key == 'nv_tagging_efficiency' else 0.0

        top = ["0_250_us_TopCW7d8m_0ppm_2023", "0_250_us_TopCW7d8m_50ppm_2023",
               "0_250_us_TopCW7d8m_500ppm_2024", "0_250_us_TopCW7d8m_500ppm_2025"]
        bottom = ["0_250_us_BottomCW10d3m_50ppm_2023", "0_250_us_BottomCW10d3m_500ppm_2024",
                  "0_250_us_BottomCW10d3m_500ppm_2025"]
        self.y_top = np.array([get(k, 1) for k in top])
        self.y_top_err = np.array([get(k, 2) for k in top])
        self.y_bottom = np.array([get(k, 1) for k in bottom])
        self.y_bottom_err = np.array([get(k, 2) for k in bottom])

        # All inputs of the time model: 4 Top, 3 Bottom, MC (218 ppm step)
        self.inputs = np.concatenate([self.y_top, self.y_bottom, [self.mc_0_250['eff'][2]]])
        self.inputs_err = np.concatenate([self.y_top_err, self.y_bottom_err, [self.mc_0_250['err'][2]]])
        self.inputs_sys_t0 = np.array([sys_v2(k, 'err_sys_t_start') for k in top + bottom] + [0.0])
        self.inputs_sys_bkg = np.array([sys_v2(k, 'err_sys_bkg') for k in top + bottom] + [0.0])
        has_direct = key == 'nv_tagging_efficiency' and 'nv_tagging_efficiency_direct' in results[top[0]][selection]
        self.inputs_direct = (np.array([results[k][selection]['nv_tagging_efficiency_direct'][1][0] for k in top + bottom]
                                       + [self.mc_0_250['eff'][2]]) if has_direct else None)
        self._set_model(self.inputs)

        # Uncertainty band of the model per period: error of the top/bottom mean (+) half top-bottom difference
        def comb_err(i_top, i_bot):
            return np.hypot(0.5 * np.hypot(self.y_top_err[i_top], self.y_bottom_err[i_bot]),
                            0.5 * abs(self.y_top[i_top] - self.y_bottom[i_bot]))
        self.step_err = [self.y_top_err[0]] * 3 + [comb_err(1, 0)] + [self.mc_0_250['err'][2]] * 3
        self.linear_err = max(comb_err(2, 1), comb_err(3, 2))

        self.avg_tagging_eff = self.avg_tagging_eff_err = None
        self.avg_breakdown = None
        self.livetime_periods = None

    def _set_model(self, p):
        """Step values + linear interpolation from the input vector p (4 Top, 3 Bottom, MC)."""
        top, bot, mc = p[:4], p[4:7], p[7]
        self.eff_2024 = 0.5 * (top[2] + bot[1])
        self.eff_2025 = 0.5 * (top[3] + bot[2])
        self.slope = (self.eff_2025 - self.eff_2024) / (self.t_2025 - self.t_2024)
        self.step_eff = [top[0]] * 3 + [0.5 * (top[1] + bot[0])] + [mc] * 3

    def efficiency_at(self, t):
        """Step model before 2024-01-01, linear interpolation 2024 -> 2025 after."""
        t = np.atleast_1d(np.array(t, dtype=object))
        edges = np.array(self.gd_insertion_times, dtype=object)
        ts = np.array([ti.timestamp() for ti in t])
        eff, err = np.zeros(len(t)), np.zeros(len(t))
        step = t < edges[-1]
        idx = np.clip(np.searchsorted(edges, t[step], side="right") - 1, 0, len(self.step_eff) - 1)
        eff[step] = np.array(self.step_eff)[idx]
        err[step] = np.array(self.step_err)[idx]
        eff[~step] = self.eff_2024 + self.slope * (ts[~step] - self.t_2024)
        err[~step] = self.linear_err
        return eff, err

    def _average(self, p):
        """Livetime-weighted average for the input vector p."""
        self._set_model(p)
        eff, _ = self.efficiency_at(self._run_starts)
        self._set_model(self.inputs)
        return np.sum(eff * self._livetime) / self._livetime.sum()

    def average_tagging_efficiency(self, verbose=True):
        """Livetime-weighted SR2 average and its uncertainty. Components:
          stat     : statistical errors of all calibration points and of the MC 218 ppm value, propagated
                     through the step + linear model. 'conservative': fully correlated (linear sum of
                     |weight| x error, i.e. no reduction from combining positions/years);
                     'uncorrelated': quadratic sum.
          position : half difference between the Top-only and Bottom-only averages (fully correlated)
          t_start  : all v2 points shifted by their t_start systematic (fully correlated)
          bkg      : all v2 points shifted by their background systematic (fully correlated)
          model    : average with the direct-count efficiencies instead of the v2 ones (fully correlated)
        The systematics are added in quadrature to the statistical part."""
        df = self.dsets_sr2_nv
        self._run_starts = list(pd.to_datetime(df.start))
        lt = df["livetime"].dt.total_seconds() if np.issubdtype(df["livetime"].dtype, np.timedelta64) else df["livetime"]
        self._livetime = np.asarray(lt, dtype=float)
        df["nv_eff_per_run"], df["nv_eff_per_run_err"] = self.efficiency_at(self._run_starts)

        p = self.inputs
        avg = self._average(p)
        grad = np.array([(self._average(p + 1e-4 * np.eye(len(p))[i]) - avg) / 1e-4 for i in range(len(p))])
        stat_unc = np.sqrt(np.sum((grad * self.inputs_err) ** 2))
        stat_corr = np.sum(np.abs(grad) * self.inputs_err)
        p_top, p_bot = p.copy(), p.copy()
        p_top[4:7] = p[1:4]
        p_bot[1:4] = p[4:7]
        position = 0.5 * abs(self._average(p_top) - self._average(p_bot))
        t_start = abs(self._average(p + self.inputs_sys_t0) - avg)
        bkg = abs(self._average(p + self.inputs_sys_bkg) - avg)
        model = abs(self._average(self.inputs_direct) - avg) if self.inputs_direct is not None else 0.0
        syst = np.sqrt(position ** 2 + t_start ** 2 + bkg ** 2 + model ** 2)
        stat = stat_corr if self.error_mode == 'conservative' else stat_unc

        self.avg_tagging_eff = avg
        self.avg_tagging_eff_err = np.hypot(stat, syst)
        self.avg_breakdown = dict(stat=stat, stat_uncorrelated=stat_unc, stat_fully_correlated=stat_corr,
                                  position=position, t_start=t_start, bkg=bkg, model=model, syst=syst,
                                  weights=dict(zip(['top_0ppm', 'top_50ppm', 'top_2024', 'top_2025', 'bottom_50ppm',
                                                    'bottom_2024', 'bottom_2025', 'mc_218ppm'], grad)))

        # Livetime per Gd period (days)
        t = np.array(self._run_starts, dtype=object)
        g = self.gd_insertion_times
        days = lambda m: self._livetime[m].sum() / 86400
        self.livetime_periods = {
            'Total SR2 livetime:': days(np.ones(len(t), bool)),
            'Livetime 352.5 kg Gd:': days(t >= g[7]),
            'Livetime 152.5 kg Gd:': days((t >= g[4]) & (t < g[7])),
            'Livetime 32.5 kg Gd:': days((t >= g[3]) & (t < g[4])),
            'Livetime 1.5-12.5 kg Gd:': days(t < g[3]),
        }
        if verbose:
            print(f"{self.selection} [{KEY_LABEL.get(self.key, self.key)}]: average = ({100 * avg:.2f} ± "
                  f"{100 * self.avg_tagging_eff_err:.2f}) %   [{self.error_mode}]")
            print(f"    stat: {100 * stat_corr:.2f} (fully correlated) / {100 * stat_unc:.2f} (uncorrelated)   "
                  f"syst: position {100 * position:.2f}, t_start {100 * t_start:.2f}, background {100 * bkg:.2f}, "
                  f"model {100 * model:.2f}")
        return self.avg_tagging_eff, self.avg_tagging_eff_err

    def _plot_points(self, ax):
        ax.errorbar(self.x_top, self.y_top, self.y_top_err, marker="o", markersize=6, ls="", label="TopCW7d8m", color="C0")
        ax.errorbar(self.x_bottom, self.y_bottom, self.y_bottom_err, marker="^", markersize=6, ls="",
                    label="BottomCW10d3m", color="C1")
        ax.errorbar(datetime.datetime(2023, 12, 5), self.mc_0_250['eff'][2], self.mc_0_250['err'][2],
                    marker="X", markersize=6, ls="", label="MC simulation", color="C2")

    def _format(self, ax, ylim, y_text):
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=28))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m/%y", tz=LOCAL_TIMEZONE))
        plt.setp(ax.get_xticklabels(), rotation=90, ha="center")
        ax.set_xlabel("Date")
        ax.set_ylabel("Efficiency")
        ax.grid(alpha=0.3)
        gd_insertion_colors(ax, y_text=y_text, size_text=7)
        ax.axvline(datetime.datetime(2024, 1, 1), ls="--", color="black")
        ax.set_ylim(*ylim)
        legend_top(ax, ncol=1, fontsize=10)
        set_title(ax, f"Neutron tagging efficiency in SR2 (selection: {self.selection}) "
                      f"[{KEY_LABEL.get(self.key, self.key)}]", fontsize=12)

    def plot_efficiency_evolution(self):
        t0, t1 = datetime.datetime(2023, 10, 5), datetime.datetime(2025, 3, 22)
        t = [t0 + datetime.timedelta(days=i) for i in range((t1 - t0).days + 1)]
        eff, err = self.efficiency_at(t)
        fig = new_figure(figsize=(10, 4.5))
        ax = fig.add_subplot(111)
        ax.plot(t, eff, label="Step + Linear interpolation", color="black", ls=":")
        ax.fill_between(t, eff - err, eff + err, alpha=0.1, color="black")
        self._plot_points(ax)
        self._format(ax, (0.5, 0.86), 0.6)
        show(fig, f'evolution_{self.selection}_{KEY_LABEL.get(self.key, self.key)}')

    def plot_efficiency_per_run(self):
        if self.avg_tagging_eff is None:
            self.average_tagging_efficiency(verbose=False)
        df = self.dsets_sr2_nv
        fig = new_figure(figsize=(10, 4.5))
        ax = fig.add_subplot(111)
        ax.hlines(self.avg_tagging_eff, df.start.iloc[0], df.start.iloc[-1], ls="--", color="orange",
                  label="Average SR2 value")
        ax.fill_between(df.start, self.avg_tagging_eff - self.avg_tagging_eff_err,
                        self.avg_tagging_eff + self.avg_tagging_eff_err, color="orange", alpha=0.3)
        self._plot_points(ax)
        ax.errorbar(df.start, df["nv_eff_per_run"], df["nv_eff_per_run_err"], label="NV tagging efficiency per run",
                    color="black", marker=".", linestyle="", elinewidth=0.1, capthick=0.1, capsize=0, alpha=0.2)
        b = self.avg_breakdown
        lines = [(f"Time-weighted average efficiency: ({100 * self.avg_tagging_eff:.2f}"
                  f"$\\pm${100 * self.avg_tagging_eff_err:.2f})%", None),
                 (f"  stat {100 * b['stat']:.2f}, position {100 * b['position']:.2f}, t_start {100 * b['t_start']:.2f},", None),
                 (f"  background {100 * b['bkg']:.2f}, model {100 * b['model']:.2f}", None)]
        lines += [(lab, d) for lab, d in self.livetime_periods.items()]
        width = max(len(lab) for lab, d in lines if d is not None)
        for i, (lab, d) in enumerate(lines):
            text = lab if d is None else f"{lab.ljust(width)} {d:10.1f} days"
            ax.text(datetime.datetime(2024, 6, 1), 0.42 - 0.045 * i, text, fontsize=9, fontfamily="DejaVu Sans Mono",
                    transform=ax.get_xaxis_transform())
        self._format(ax, (0.5, 0.90), 0.66)
        show(fig, f'efficiency_per_run_{self.selection}_{KEY_LABEL.get(self.key, self.key)}')

    def plot_simulation_vs_calibration(self):
        fig = new_figure(figsize=(7, 5.5))
        ax, ax_res = fig.subplots(2, 1, sharex=True, gridspec_kw=dict(height_ratios=[3, 2]))
        x_top, x_bot, x_mc = [0, 1, 2.8, 3.2], [1, 2.8, 3.2], [0, 1, 2, 3]
        mc, mc_err = self.mc_inf['eff'], self.mc_inf['err']
        ax.errorbar(x_top, self.y_top, self.y_top_err, marker="o", markersize=8, ls="", label="TopCW7d8m", color="C0")
        ax.errorbar(x_bot, self.y_bottom, self.y_bottom_err, marker="^", markersize=8, ls="", label="BottomCW10d3m", color="C1")
        ax.errorbar(x_mc, mc, mc_err, marker="X", markersize=8, ls="", label="MC simulation (infinite time window)", color="C2")
        ax.set_ylabel("Efficiency")
        ax.grid(alpha=0.3)
        legend_top(ax, ncol=1, fontsize=10)
        base = self.y_top[0]
        ax_res.errorbar(x_top, (self.y_top - base) / base, self.y_top_err / base, marker="o", markersize=8, ls="", color="C0")
        ax_res.errorbar(x_bot, (self.y_bottom - base) / base, self.y_bottom_err / base, marker="^", markersize=8, ls="", color="C1")
        ax_res.errorbar(x_mc, (mc - mc[0]) / mc[0], mc_err / mc[0], marker="X", markersize=8, ls="", color="C2")
        ax_res.set_xlabel("Gd concentration [ppm]")
        ax_res.set_ylabel("Relative difference\nwrt 0 ppm")
        ax_res.set_xticks(x_mc)
        ax_res.set_xticklabels(["0", "50", "218", "500"])
        ax_res.grid(alpha=0.3)
        set_title(ax, f"Neutron tagging efficiency in SR2 (selection: {self.selection}) "
                      f"[{KEY_LABEL.get(self.key, self.key)}]", fontsize=12)
        show(fig, f'mc_vs_calibration_{self.selection}_{KEY_LABEL.get(self.key, self.key)}')


# ---------------------------------------------------------------------------
# v1 plots kept for the full notebook (TPC events, NV cut, toy MC)
# ---------------------------------------------------------------------------
def calculate_bin_quantiles(x, y, num_bins, low_quantile, high_quantile, x_range=None):
    data = pd.DataFrame({'x': x, 'y': y})
    if x_range is not None:
        data = data[(data['x'] >= x_range[0]) & (data['x'] <= x_range[1])]
    bins = np.linspace(data['x'].min(), data['x'].max(), num_bins + 1)
    data['bin'] = pd.cut(data['x'], bins=bins, labels=False, include_lowest=True)
    centers, q_lo, q_hi = [], [], []
    for b in range(num_bins):
        d = data[data['bin'] == b]
        if d.empty:
            q_lo.append(np.nan)
            q_hi.append(np.nan)
            centers.append(0.5 * (bins[b] + bins[b + 1]))
        else:
            q_lo.append(np.percentile(d['y'], low_quantile))
            q_hi.append(np.percentile(d['y'], high_quantile))
            centers.append(d['x'].mean())
    return np.array(centers), np.array(q_lo), np.array(q_hi)


def plot_tpc_comparison(data, key_all, key_sel, *, title="",
                        label_all="TPC events - no selection (only NV coincidence)",
                        label_sel="TPC events - selection", sel_edgecolor="darkblue", sel_facecolor="C4",
                        q_low=5, q_high=95, num_bins=32, x_range=(-10, 310), vlines=(10, 250), zlim=(-150, 0),
                        name=None):
    d_all, d_sel = data[key_all], data[key_sel]
    style_all = dict(s=20, edgecolor="black", facecolor="white", linewidths=0.5)
    style_sel = dict(s=15, edgecolor=sel_edgecolor, facecolor=sel_facecolor, linewidths=0.3)
    name = name or f'tpc_{title}_{key_sel}'

    fig = new_figure(rescale=(1.8, 1.2), dpi=120)
    ax = fig.add_subplot(111)
    cs2log_sel = np.log10(d_sel["cs2"])
    ax.scatter(d_all["cs1"], np.log10(d_all["cs2"]), label=label_all, **style_all)
    ax.scatter(d_sel["cs1"], cs2log_sel, label=label_sel, **style_sel)
    for x in vlines:
        ax.axvline(x, ls="--", color="black")
    centers, qlo, qhi = calculate_bin_quantiles(d_sel["cs1"], cs2log_sel, num_bins, q_low, q_high, list(x_range))
    ax.plot(centers, qlo, drawstyle="steps-mid", lw=1.5, color="black",
            label=f"{label_sel} {q_low:g}% - {q_high:g}% quantile")
    ax.plot(centers, qhi, drawstyle="steps-mid", lw=1.5, color="black")
    ax.set_xlabel("cS1 [PE]")
    ax.set_ylabel(r"$\log_{10}$(cS2 [PE])")
    legend_top(ax, fontsize=8, ncol=1)
    set_title(ax, title, fontsize=12)
    show(fig, f'{name}_cs1_cs2')

    fig = new_figure(rescale=(1.8, 1), dpi=120)
    ax1, ax2 = fig.subplots(1, 2)
    ax1.scatter(d_all["x"], d_all["y"], label=label_all, **style_all)
    ax1.scatter(d_sel["x"], d_sel["y"], label=label_sel, **style_sel)
    ax1.set_xlabel("x [cm]")
    ax1.set_ylabel("y [cm]")
    ax2.scatter(d_all["r"] ** 2, d_all["z"], **style_all)
    ax2.scatter(d_sel["r"] ** 2, d_sel["z"], **style_sel)
    ax2.set_ylim(*zlim)
    ax2.set_xlabel(r"r$^2$ [cm$^2$]")
    ax2.set_ylabel("z [cm]")
    legend_top(ax1, fontsize=8, ncol=1)
    suptitle_above(fig, title, fontsize=12)
    show(fig, f'{name}_position')

    acc = len(d_sel) / len(d_all) if len(d_all) else float("nan")
    print(f"Acceptance:\n{len(d_sel)} / {len(d_all)} = {acc:.6g}")
    return acc


def _survival_ratio(all_vals, surv_vals, bins):
    all_counts, _ = np.histogram(all_vals, bins=bins)
    surv_counts, _ = np.histogram(surv_vals, bins=bins)
    ratio = np.divide(surv_counts, all_counts, out=np.zeros_like(surv_counts, float), where=all_counts > 0)
    err = np.sqrt(np.divide(ratio * (1 - ratio), all_counts, out=np.zeros_like(ratio), where=all_counts > 0))
    return 0.5 * (bins[1:] + bins[:-1]), ratio * 100, err * 100


def plot_nv_cut_summary(events_all, events_surv, *, title="", rescale=(2.2, 2.0), cs1_bins=None, logs2_bins=None,
                        nbins_cs1=20, nbins_logs2=20, survival_xlim=(0, 50), survival_ylim=(0, 30),
                        text_pos=(0.4, 0.05), band_color="red", band_alpha=0.15, panel="both", name=None):
    """v1 NV cut summary (scatter + survival fraction vs cS1 and/or log10 cS2)."""
    style_all = dict(s=40, edgecolor="black", facecolor="white", linewidths=0.5, label="TPC events")
    style_surv = dict(s=30, edgecolor="darkred", facecolor="C1", linewidths=0.3, label="TPC events surviving NV cut")
    show_s1, show_s2 = panel in ("both", "s1"), panel in ("both", "s2")
    cs1_all, cs1_surv = np.asarray(events_all["cs1"]), np.asarray(events_surv["cs1"])
    y_all, y_surv = np.log10(np.asarray(events_all["cs2"])), np.log10(np.asarray(events_surv["cs2"]))
    n_all, n_surv = len(events_all), len(events_surv)
    p = n_surv / n_all
    p_err = np.sqrt(p * (1 - p) / n_all) * 100
    p *= 100
    cs1_bins = np.linspace(np.nanmin(cs1_all), np.nanmax(cs1_all), nbins_cs1) if cs1_bins is None else np.asarray(cs1_bins)
    logs2_bins = np.linspace(np.nanmin(y_all), np.nanmax(y_all), nbins_logs2) if logs2_bins is None else np.asarray(logs2_bins)

    fig = new_figure(rescale=rescale)
    if show_s1 and show_s2:
        gs = fig.add_gridspec(5, 2, width_ratios=[4.5, 1.6])
        ax = fig.add_subplot(gs[0:3, 0])
        ax_s1, ax_s2 = fig.add_subplot(gs[3:5, 0], sharex=ax), fig.add_subplot(gs[0:3, 1], sharey=ax)
    elif show_s1:
        gs = fig.add_gridspec(5, 1)
        ax = fig.add_subplot(gs[0:3, 0])
        ax_s1, ax_s2 = fig.add_subplot(gs[3:5, 0], sharex=ax), None
    else:
        gs = fig.add_gridspec(1, 2, width_ratios=[4.5, 1.6])
        ax = fig.add_subplot(gs[0, 0])
        ax_s1, ax_s2 = None, fig.add_subplot(gs[0, 1], sharey=ax)
    color = style_surv["facecolor"]

    ax.scatter(cs1_all, y_all, **style_all)
    ax.scatter(cs1_surv, y_surv, **style_surv)
    ax.set_ylabel(r"$\log_{10}$(cS2 [PE])")
    ax.grid(True, alpha=0.3)
    ax.text(*text_pos, f"Events surviving NV cut: {p:.1f} ± {p_err:.1f} %\nNV tagged events = {100 - p:.1f} ± {p_err:.1f} %",
            transform=ax.transAxes, color=color,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", boxstyle="round,pad=0.4"))
    if ax_s2 is not None:
        yc, r, e = _survival_ratio(y_all, y_surv, logs2_bins)
        ax_s2.step(np.repeat(r, 2), np.repeat(logs2_bins, 2)[1:-1], color=color, lw=1.5)
        ax_s2.errorbar(r, yc, xerr=e, fmt="o", color=color, ms=1, capsize=2, lw=1)
        ax_s2.axvline(p, color=color, lw=1.5)
        ax_s2.fill_betweenx([logs2_bins[0], logs2_bins[-1]], p - p_err, p + p_err, color=band_color, alpha=band_alpha)
        ax_s2.set_xlabel("Surviving events [%]")
        ax_s2.set_xlim(*survival_xlim)
        ax_s2.grid(True, alpha=0.3)
        ax_s2.tick_params(labelleft=False)
    if ax_s1 is not None:
        xc, r, e = _survival_ratio(cs1_all, cs1_surv, cs1_bins)
        ax_s1.step(xc, r, where="mid", color=color, lw=1.5)
        ax_s1.errorbar(xc, r, yerr=e, fmt="o", color=color, ms=1, capsize=2, lw=1)
        ax_s1.axhline(p, color=color, lw=1.5)
        ax_s1.fill_between([cs1_bins[0], cs1_bins[-1]], p - p_err, p + p_err, color=band_color, alpha=band_alpha)
        ax_s1.set_ylim(*survival_ylim)
        ax_s1.set_ylabel("Surviving events [%]")
        ax_s1.set_xlabel("cS1 [PE]")
        ax_s1.grid(True, alpha=0.3)
        ax.tick_params(labelbottom=False)
    legend_top(ax, fontsize=10)
    set_title(ax, title, fontsize=14)
    show(fig, name or f'nv_cut_{title}')
    return {"p": p, "p_err": p_err, "N_all": n_all, "N_surv": n_surv}


def poisson_thinned_pmf(k, lam_poisson, prob_binomial):
    lam = lam_poisson * prob_binomial
    return np.exp(-lam) * lam ** k / factorial(k)


def simulate_survived_neutrons(*, n_expected_neutrons=20, frac_a=0.25, mean_tag_eff_a=0.5, mean_tag_eff_b=0.8,
                               n_toys=10_000, poisson_on=True, seed=0, make_plot=True, verbose=True):
    """v1 toy MC: survived neutrons with two periods (A, B) vs a single global efficiency."""
    n_a = int(frac_a * n_expected_neutrons)
    n_b = n_expected_neutrons - n_a
    eff_global = (n_a * mean_tag_eff_a + n_b * mean_tag_eff_b) / n_expected_neutrons
    if verbose:
        print(f"Period A: eff = {mean_tag_eff_a}, mean survived = {n_a * (1 - mean_tag_eff_a):.3f}")
        print(f"Period B: eff = {mean_tag_eff_b}, mean survived = {n_b * (1 - mean_tag_eff_b):.3f}")
        print(f"Global:   eff = {eff_global:.4f}, mean survived = {n_expected_neutrons * (1 - eff_global):.3f}")

    rng = np.random.default_rng(seed)
    n_tot = rng.poisson(n_expected_neutrons, n_toys) if poisson_on else np.full(n_toys, n_expected_neutrons)
    n_ga = rng.poisson(n_a, n_toys) if poisson_on else np.full(n_toys, n_a)
    n_gb = rng.poisson(n_b, n_toys) if poisson_on else np.full(n_toys, n_b)
    surv_tot = rng.binomial(n_tot, 1 - eff_global)
    surv_ab = rng.binomial(n_ga, 1 - mean_tag_eff_a) + rng.binomial(n_gb, 1 - mean_tag_eff_b)

    if make_plot:
        bins = np.arange(-0.5, n_expected_neutrons + 0.5, 1)
        x = np.arange(0, n_expected_neutrons)
        fig = new_figure(rescale=(2.0, 1.8))
        ax = fig.add_subplot(111)
        ax.hist([surv_ab, surv_tot], bins=bins, rwidth=0.8, alpha=0.7, color=['C0', 'C1'],
                label=[f"Surv. n in A (Poisson mean: {n_a:.1f}, binomial prob.: {1 - mean_tag_eff_a:.2f}) + "
                       f"B (Poisson mean: {n_b:.1f}, binomial prob.: {1 - mean_tag_eff_b:.2f})",
                       f"Surv. n in Global (Poisson mean: {n_expected_neutrons:.1f}, binomial prob.: {1 - eff_global:.2f})"])
        pmf = poisson_thinned_pmf(x, n_expected_neutrons, 1 - eff_global) if poisson_on else \
            binom.pmf(x, n_expected_neutrons, 1 - eff_global)
        ax.plot(x, n_toys * pmf, lw=2, color="black", drawstyle="steps-mid",
                label=('Poisson-Binomial' if poisson_on else 'Binomial') + f' (prob.: {1 - eff_global:.2f})')
        ax.axvline(np.mean(surv_ab), lw=4, color="C0", label=f"Mean surv. n in A+B: {np.mean(surv_ab):.3f}")
        ax.axvline(np.mean(surv_tot), lw=2, color="C1", label=f"Mean surv. in global: {np.mean(surv_tot):.3f}")
        ax.set_xlabel("Survived neutrons")
        ax.set_ylabel("Counts")
        legend_top(ax, ncol=1, fontsize=9)
        set_title(ax, f"Survived neutrons (n expected: {n_expected_neutrons:.1f} - n_toys {n_toys})", fontsize=12)
        show(fig, 'toy_survived_neutrons')
    return dict(n_survived_total=surv_tot, n_survived_a_plus_b=surv_ab, mean_tag_eff_global=eff_global)
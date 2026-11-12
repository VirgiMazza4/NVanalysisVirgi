# ============================================================
# Proposed replacement for the MC peak fit and CE matching
# (drop-in for fit_mc_spectrum + linear CE_best cells)
# ============================================================
import numpy as np
from iminuit import Minuit
from scipy import special


# ============================================================
# Model (same as main_func_water in the notebook)
# ============================================================
def normal(x, A, mu, s, o):
    sig = np.sqrt(mu * s + o)
    return A * np.exp(-0.5 * ((x - mu) / sig) ** 2) / (np.sqrt(2 * np.pi) * sig)


def main_func_water(x, A1, A2, A3, A4, mu1, mu2, mu3, mu4,
                    sigma_th, mu_th, s, o, c):
    n_cdf = 0.5 * (1 + special.erf((x - mu_th) / (np.sqrt(2) * sigma_th)))
    return n_cdf * (normal(x, A1, mu1, s, o) + normal(x, A2, mu2, s, o)
                    + normal(x, A3, mu3, s, o) + normal(x, A4, mu4, s, o) + c)


# ============================================================
# Poisson deviance (empty bins included, no sqrt(N) errors)
# ============================================================
def make_poisson_cost(x, n, model):
    """Return a 2*NLL (deviance) function of the model parameters."""
    n = np.asarray(n, dtype=float)
    n_safe = np.where(n > 0, n, 1.0)

    def deviance(*pars):
        mu = np.clip(model(x, *pars), 1e-12, None)
        return 2.0 * np.sum(mu - n + np.where(n > 0, n * np.log(n_safe / mu), 0.0))

    return deviance


# ============================================================
# Helper: parameters sitting on a limit
# ============================================================
def params_at_limit(m, rel_tol=1e-3):
    """Names of the parameters closer than rel_tol*range to a finite limit."""
    out = []
    for name in m.parameters:
        lo, hi = m.limits[name]
        v = m.values[name]
        if np.isfinite(lo) and np.isfinite(hi):
            tol = rel_tol * (hi - lo)
            if v - lo < tol or hi - v < tol:
                out.append(name)
    return out


# ============================================================
# Fit of one MC spectrum with a CE-scaled start (warm start)
# ============================================================
def fit_mc_spectrum_poisson(area, p0, limits, model=main_func_water,
                            area_min=5.0, n_bins=250, rng=(0, 250),
                            fixed=("c",)):
    """
    Fit the area spectrum (same cut and binning as the data, area >= area_min).
    p0 / limits must already be scaled to the CE under study.
    Returns (m, ok, flags, x, counts); ok is False if the minimum is invalid
    or a peak position sits on its limit.
    """
    area = np.asarray(area, dtype=float)
    area = area[np.isfinite(area) & (area >= area_min)]

    counts, edges = np.histogram(area, bins=n_bins, range=rng)
    x = 0.5 * (edges[:-1] + edges[1:])
    sel = x >= area_min

    cost = make_poisson_cost(x[sel], counts[sel], model)
    names = list(p0)
    m = Minuit(cost, *[p0[k] for k in names], name=names)
    m.errordef = Minuit.LEAST_SQUARES   # deviance = 2*NLL -> errordef = 1

    for k, lim in limits.items():
        m.limits[k] = lim
    for k in fixed:
        m.fixed[k] = True

    m.migrad(ncall=100000)
    m.hesse()

    flags = params_at_limit(m)
    peak_at_limit = [k for k in flags if k.startswith("mu") and k != "mu_th"]
    ok = bool(m.valid) and not peak_at_limit
    return m, ok, flags, x, counts


# ============================================================
# CE matching: proportional model Q = b * CE (+ optional offset)
# ============================================================
def ce_best_from_peaks(ce, q, q_err, q_data, q_data_err, with_offset=False):
    """
    Weighted fit of Q(CE) and inversion at the data value.
    The data uncertainty is propagated in quadrature.
    """
    ce, q, q_err = map(np.asarray, (ce, q, q_err))
    w = 1.0 / q_err ** 2

    if with_offset:
        A = np.vstack([np.ones_like(ce), ce]).T
    else:
        A = ce[:, None]

    cov = np.linalg.inv(A.T @ (w[:, None] * A))
    par = cov @ (A.T @ (w * q))

    if with_offset:
        a, b = par
        var_ab = cov
        ce_best = (q_data - a) / b
        grad = np.array([-1.0 / b, -(q_data - a) / b ** 2])
        var = grad @ var_ab @ grad + (q_data_err / b) ** 2
    else:
        b = par[0]
        ce_best = q_data / b
        var = (q_data / b ** 2) ** 2 * cov[0, 0] + (q_data_err / b) ** 2

    resid = q - A @ par
    chi2 = float(np.sum(w * resid ** 2))
    return ce_best, np.sqrt(var), chi2, len(ce) - A.shape[1]


# ============================================================
# Single components of the fitted spectrum (for plots)
# ============================================================
def spectrum_components(x, values, n_peaks):
    """Threshold-weighted Gaussian components [A_i, mu_i] of the model."""
    n_cdf = 0.5 * (1 + special.erf((x - values["mu_th"])
                                   / (np.sqrt(2) * values["sigma_th"])))
    return [n_cdf * normal(x,
                           values[f"A{i}"],
                           values[f"mu{i}"],
                           values["s"],
                           values["o"],
                           )
            for i in range(1, n_peaks + 1)]

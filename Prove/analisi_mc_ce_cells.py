# %% [markdown]
# ## Analisi dati MC (rewritten on top of ce_mc_fit_fix.py)
# Requires: `m_data` (fit of the real data, same model), `x_data/y_data`
# (data spectrum), `cfg = select_fit_config(set_sim_name)`, `CE_SCAN`, `CE_SR0`.

# %% Cell 1 - Imports and configuration
# ============================================================
# Imports and configuration
# ============================================================
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from ce_mc_fit_fix import (fit_mc_spectrum_poisson,
                           spectrum_components,
                           ce_best_from_peaks,
                           )

AREA_MIN_PE = 5.0          # same area cut as the data spectrum
N_BINS, AREA_RNG = 250, (0, 250)
CE_GUESS = CE_SR0          # CE the data peak positions are assumed to correspond to
PEAK_WINDOW = 0.30         # +-30% window around the expected peak position
MODEL, N_PEAKS = cfg["func"], cfg["n_peaks"]
MU_NAMES = [f"mu{i}" for i in range(1, N_PEAKS + 1)]
A_NAMES = [f"A{i}" for i in range(1, N_PEAKS + 1)]


# %% Cell 2 - Reference values from the data fit
# ============================================================
# Reference peak positions: fitted values of the data, NOT the
# starting values of Minuit
# ============================================================
data_vals = {k: float(m_data.values[k]) for k in m_data.parameters}
data_errs = {k: float(m_data.errors[k]) for k in m_data.parameters}

MU1_DATA, MU1_DATA_ERR = data_vals["mu1"], data_errs["mu1"]
MU2_DATA, MU2_DATA_ERR = data_vals["mu2"], data_errs["mu2"]

print(f"Data 2.2 MeV: {MU1_DATA:.3f} +/- {MU1_DATA_ERR:.3f} PE")
print(f"Data 4.4 MeV: {MU2_DATA:.3f} +/- {MU2_DATA_ERR:.3f} PE")


# %% Cell 3 - Load the CE scan (single file)
# ============================================================
# Load the CE scan from the single output file
# ============================================================
file_all = hit_sim_outputs / f"{set_sim_name}_AllCEscan.npz"

with np.load(file_all, allow_pickle=False) as f:
    area_by_ce = {float(ce): f[f"{ce_to_tag(ce)}_area"].copy()
                  for ce in CE_SCAN
                  }

n_events = {len(a) for a in area_by_ce.values()}
if len(n_events) != 1:
    raise ValueError(f"Different event counts across CE values: {n_events}")

print(f"Loaded {len(area_by_ce)} CE values, {n_events.pop()} events each")


# %% Cell 4 - Starting values and limits for a given CE
# ============================================================
# Starting values and limits scaled to the CE under study
# ============================================================
def build_start(ce, counts_sum, ref=None):
    """
    p0/limits for one CE. Peaks scale as area ~ CE; amplitudes are
    normalised to the MC counts. `ref` = previous valid fit (warm start).
    """
    scale = ce / CE_GUESS
    k = counts_sum / y_data.sum()           # counts vs data rate normalisation

    p0 = dict(data_vals)
    for name in A_NAMES:
        p0[name] = data_vals[name] * k
    for name in MU_NAMES:
        p0[name] = data_vals[name] * scale
    p0["c"] = 0.0                            # no background in the MC

    # Warm start from the previous CE, rescaled with CE
    if ref is not None:
        r = ref["ce"]
        for name in MU_NAMES:
            p0[name] = ref["values"][name] * ce / r
        for name in A_NAMES + ["sigma_th", "mu_th", "s", "o"]:
            p0[name] = ref["values"][name]

    limits = {name: (0.0, 20 * max(p0[name], 1.0)) for name in A_NAMES}
    for name in MU_NAMES:
        mu0 = data_vals[name] * scale
        limits[name] = (mu0 * (1 - PEAK_WINDOW), mu0 * (1 + PEAK_WINDOW))
    limits.update({"sigma_th": (0.1, 50.0),
                   "mu_th": (-50.0, 50.0),
                   "s": (0.001, 50.0),
                   "o": (0.001, 100.0),
                   })
    return p0, limits


# %% Cell 5 - Fit loop over the CE scan
# ============================================================
# Fit each CE: Poisson deviance, same cut/binning as the data
# ============================================================
fits, previous = {}, None

for ce in sorted(area_by_ce):

    area = area_by_ce[ce]
    n_sel = int(np.sum(area >= AREA_MIN_PE))
    p0, limits = build_start(ce, n_sel, ref=previous)

    m, ok, at_limit, x_h, counts_h = fit_mc_spectrum_poisson(area,
                                                             p0,
                                                             limits,
                                                             model=MODEL,
                                                             area_min=AREA_MIN_PE,
                                                             n_bins=N_BINS,
                                                             rng=AREA_RNG,
                                                             )

    # ndof = fitted bins - free parameters (custom cost has no ndof)
    ndof = int(np.sum(x_h >= AREA_MIN_PE)) - int(m.nfit)

    fits[ce] = {"m": m, "ok": ok, "at_limit": at_limit,
                "x": x_h, "counts": counts_h, "ndof": ndof}

    if ok:
        previous = {"ce": ce, "values": {k: m.values[k] for k in m.parameters}}

    mu_txt = ", ".join(f"{n}={m.values[n]:.2f}+/-{m.errors[n]:.2f}" for n in MU_NAMES[:2])
    print(f"CE={ce:.3f} | ok={ok} | valid={m.valid} | at limit={at_limit} | "
          f"D/ndof={m.fval:.1f}/{ndof} | {mu_txt}")


# %% Cell 6 - Per-CE diagnostic plots and correlation matrices
# ============================================================
# Fit plots (same colours as the data fit) and correlation matrix
# ============================================================
COLORS = ["gray", "red", "blue", "purple", "green"]

for ce, res in fits.items():

    m, x_h, n_h = res["m"], res["x"], res["counts"]
    sel = x_h >= AREA_MIN_PE
    vals = {k: m.values[k] for k in m.parameters}

    fig, (ax, ax_corr) = plt.subplots(1, 2,
                                      figsize=(15, 5.5),
                                      gridspec_kw={"width_ratios": [2, 1]},
                                      )

    # Spectrum, total fit and single components
    ax.step(x_h[sel], n_h[sel], color="k", where="mid", label="MC")
    ax.plot(x_h[sel], MODEL(x_h[sel], *m.values), color="k", label="Fit")
    for i, comp in enumerate(spectrum_components(x_h[sel], vals, N_PEAKS)):
        ax.plot(x_h[sel],
                comp,
                color=COLORS[i],
                ls="dashed",
                label=f"mu{i + 1} = {vals[f'mu{i + 1}']:.1f}",
                )
    ax.set_yscale("log")
    ax.set_ylim(bottom=0.5)
    ax.set_xlabel("Area [PE]")
    ax.set_ylabel("Counts / bin")
    ax.set_title(f"CE = {ce:g} | ok = {res['ok']} | at limit: {res['at_limit']}")
    ax.legend()

    # Correlation matrix of the free parameters (flags failed fits at a glance)
    corr = m.covariance.correlation() if m.covariance is not None else None
    if corr is not None:
        im = ax_corr.imshow(np.asarray(corr), vmin=-1, vmax=1, cmap="RdBu_r")
        ax_corr.set_xticks(range(len(m.parameters)))
        ax_corr.set_xticklabels(m.parameters, rotation=90, fontsize=7)
        ax_corr.set_yticks(range(len(m.parameters)))
        ax_corr.set_yticklabels(m.parameters, fontsize=7)
        fig.colorbar(im, ax=ax_corr)
    plt.tight_layout()
    plt.show()


# %% Cell 7 - Peak position vs CE and CE_best
# ============================================================
# Charge vs CE and CE matching (only fits that passed all checks)
# ============================================================
good = [ce for ce, r in fits.items() if r["ok"]]
bad = [ce for ce, r in fits.items() if not r["ok"]]
print(f"Accepted fits: {len(good)} / {len(fits)} | rejected CE: {bad}")

if len(good) < 4:
    raise RuntimeError("Fewer than 4 accepted fits: fix the fits before matching.")

ce_arr = np.array(good)
summary = {}

for idx, (mu_name, mu_data, mu_data_err, label) in enumerate([("mu1", MU1_DATA, MU1_DATA_ERR, "2.2 MeV"),
                                                              ("mu2", MU2_DATA, MU2_DATA_ERR, "4.4 MeV"),
                                                              ]):
    q = np.array([fits[ce]["m"].values[mu_name] for ce in good])
    q_err = np.array([fits[ce]["m"].errors[mu_name] for ce in good])

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.errorbar(ce_arr, q, yerr=q_err, fmt="o", capsize=3, label="MC")
    ce_line = np.linspace(ce_arr.min(), ce_arr.max(), 200)

    for with_offset, ls in [(False, "-"), (True, "--")]:
        ce_best, ce_err, chi2, ndof = ce_best_from_peaks(ce_arr,
                                                         q,
                                                         q_err,
                                                         mu_data,
                                                         mu_data_err,
                                                         with_offset=with_offset,
                                                         )
        tag = "Q = a + b CE" if with_offset else "Q = b CE"
        print(f"{label} | {tag:>12} | CE_best = {ce_best:.4f} +/- {ce_err:.4f} "
              f"| chi2/ndof = {chi2:.1f}/{ndof}")
        summary[f"{mu_name}_{'offset' if with_offset else 'prop'}"] = {
            "ce_best": float(ce_best),
            "ce_err": float(ce_err),
            "chi2": chi2,
            "ndof": ndof,
        }

    ax.axhline(mu_data, color="k", ls=":", label=f"Data: {mu_data:.2f} PE")
    ax.set_xlabel("Collection efficiency (CE)")
    ax.set_ylabel("Charge [PE]")
    ax.set_title(f"{label} peak")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


# %% Cell 8 - Save the results
# ============================================================
# Save fit results and CE matching in a single JSON file
# ============================================================
out = {"model": MODEL.__name__,
       "area_min_pe": AREA_MIN_PE,
       "data": {"mu1": [MU1_DATA, MU1_DATA_ERR], "mu2": [MU2_DATA, MU2_DATA_ERR]},
       "accepted_ce": good,
       "rejected_ce": bad,
       "matching": summary,
       }
with open(hit_sim_outputs / f"{set_sim_name}_CEmatching.json", "w") as fh:
    json.dump(out, fh, indent=2)

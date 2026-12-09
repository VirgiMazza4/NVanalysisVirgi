"""
ntag_eff_mc.py
==============

Support functions and shared definitions for the MC neutron-tagging-efficiency analysis of the
XENONnT Neutron Veto (NV), used by Gandalf_ntageff_cryostat.ipynb: hitlet simulation of the
Geant4 + EPIX output, area spectra, tagging efficiency vs n-fold coincidence and vs area, tau plot.

The simulation registry (SIM_BASE_DIR, SIM_CONFIG, sim_dirs) is also imported by sr2_capture_time.py.

The functions were moved here from the notebooks without changing what they compute; notebook
globals they used to read are now explicit arguments.
"""

# ============================================================
# Imports
# ============================================================
import pickle
from pathlib import Path

import awkward as ak
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import interpolate


# ============================================================
# Simulations
# ============================================================
# Root folder of the MC productions (one sub-folder per simulation)
SIM_BASE_DIR = Path("/project2/lgrandi/vmazza/simulations/NeutronVeto")

# Number of Geant4 primaries per input file, for each available simulation.
# Add a new entry here whenever a new simulation becomes available.
SIM_CONFIG = {
    "Water_Cryostat_neutron": 10_000,
    "GdWater0_02_Cryostat_neutron": 10_000,
    "GdWater0_2_Cryostat_neutron": 10_000,
    "GdWater0_1_Cryostat_neutron": 200_000,
    #"Water_Pmt_neutron": 1_000,
    #"GdWater0_02_Pmt_neutron": 10_000,
    #"GdWater0_2_Pmt_neutron": 1_000,
    #"GdWater0_1_Pmt_neutron": ????,

    # Add future simulations here:
    # "<simulation_name>": <g4_primaries>,
}

# Legend label, color and marker of every simulation in the comparison plots
SIMS_LABELS = {
    "Water_Cryostat_neutron": "Pure water [Cryostat]",
    "GdWater0_02_Cryostat_neutron": "GdWater 500 ppm [Cryostat]",
    "GdWater0_1_Cryostat_neutron": "GdWater 2500 ppm [Cryostat]",
    "GdWater0_2_Cryostat_neutron": "GdWater 5000 ppm [Cryostat]",

    "Water_Pmt_neutron": "Pure water [PMTs]",
    "GdWater0_02_Pmt_neutron": "GdWater 500 ppm [PMTs]",
    "GdWater0_1_Pmt_neutron": "GdWater 2500 ppm [PMTs]",
    "GdWater0_2_Pmt_neutron": "GdWater 5000 ppm [PMTs]",
}

SIMS_COLORS = {
    "Water_Cryostat_neutron": "tab:blue",
    "GdWater0_02_Cryostat_neutron": "tab:red",
    "GdWater0_1_Cryostat_neutron": "tab:orange",
    "GdWater0_2_Cryostat_neutron": "tab:green",

    "Water_Pmt_neutron": "tab:blue",
    "GdWater0_02_Pmt_neutron": "tab:red",
    "GdWater0_1_Pmt_neutron": "tab:orange",
    "GdWater0_2_Pmt_neutron": "tab:green",
}

SIMS_MARKERS = {
    "Water_Cryostat_neutron": "s",
    "GdWater0_02_Cryostat_neutron": "o",
    "GdWater0_1_Cryostat_neutron": "v",
    "GdWater0_2_Cryostat_neutron": "^",

    "Water_Pmt_neutron": "s",
    "GdWater0_02_Pmt_neutron": "o",
    "GdWater0_1_Pmt_neutron": "v",
    "GdWater0_2_Pmt_neutron": "^",
}


def sim_dirs(sim_name, sim_base_dir=SIM_BASE_DIR):
    """Folders of one simulation (raw Geant4 output and every derived product)."""
    main_dir = Path(sim_base_dir) / sim_name
    return dict(main=main_dir,
                g4=main_dir,                                   # raw Geant4 .root output
                strax=main_dir / "strax",                      # strax-processed data (if any)
                processed_epix=main_dir / "processed_epix",    # EPIX csv output
                processed_g4=main_dir / "processed_geant4",    # processed events, g4id sets
                chunks=main_dir / "chunks",                    # parquet cache of the .root files
                flag41_100=main_dir / "chunks" / "flag41_100",  # cache of the Save_flag 41/100 events
                hit_sim_outputs=main_dir / "hit_sim_outputs",  # area / weight arrays
                tag_eff=main_dir / "tag_eff",                  # tagging-efficiency curves
                )


# ============================================================
# Generic helpers
# ============================================================
def systErr(n):
    """
    Systematic error (in %) on a tagging-efficiency measurement, as a function of the number of
    selected events `n`.

    Empirical lookup curve (interpolated), inherited from Pietro's analysis code, not a formula:
    fewer selected events -> larger systematic uncertainty.
    """
    # Reference points: [no. of events] -> [systematic error, %]
    N = [100, 1000, 5000, 10000, 30000, 1e5, 1e9]
    err = [10, 2.5, 1, 0.75, 0.5, 0.25, 0]
    f = interpolate.interp1d(N, err)
    return f(n)


def shape_akarray(nSort_data):
    """
    Rename lowercase PMT-hit branches (as stored in the raw G4 files) to the CamelCase naming
    convention expected by the hitlet simulator (pmthitid -> pmthitID, ...).
    """
    nSort_data['pmthitID'] = nSort_data['pmthitid']
    nSort_data['pmthitTime'] = nSort_data['pmthittime']
    nSort_data['pmthitEnergy'] = nSort_data['pmthitenergy']
    return nSort_data


# ============================================================
# Neutron emission spectrum weights
# ============================================================
SPECTRA_DIR = Path("/home/vmazza/simulations/mc/macros/spectra/neutron")


def get_spectrum_weights(source='steel_U238', spectra_dir=SPECTRA_DIR, plot=True):
    """
    Interpolating function returning the weight to apply to a primary neutron of a given energy
    (in keV), to turn the flat generated spectrum into the physical emission spectrum of `source`.

    source : 'steel_U238' (cryostat, U238 spontaneous fission), 'Al2O3_U238' (PMT ceramic stem),
             'PTFE_Th228' (TPC panels and pillars)
    """
    file = Path(spectra_dir) / (source + '.dat')
    df = pd.read_csv(file, header=1, delimiter=' ', names=['MeV', 'spectrum'])

    # Extrapolate the spectrum down to 0 MeV and up to 10 MeV, so the interpolator has valid
    # coverage over the full simulated energy range
    firstrow = pd.DataFrame({'MeV': 0, 'spectrum': 0}, index=[0])
    df = pd.concat([firstrow, df]).reset_index(drop=True)
    lastrow = pd.DataFrame({'MeV': 10, 'spectrum': df['spectrum'][100]}, index=[101])
    df = pd.concat([df, lastrow]).reset_index(drop=True)

    # Normalize the spectrum to its last point, then convert to keV
    df['weight'] = df['spectrum'] / df['spectrum'][101]
    df['keV'] = df['MeV'] * 1000.

    f = interpolate.interp1d(df.keV, df.weight)

    # Quick visual sanity check of the resulting weighting curve
    if plot:
        plt.plot(df.keV, f(df.keV))
        plt.ylabel('Weight')
        plt.xlabel('keV')
        plt.title(source)

    return f


# ============================================================
# Multiplicity and tagging efficiency
# ============================================================
# Event selections for which the tagging efficiency is computed (denominator of the efficiency):
#   'all'  : every event processed by EPIX (any interaction type, S1 and/or S2, single or multiple scatter)
#   'NRSS' : single-scatter nuclear recoils with an S2 (exactly one S2 in the EPIX output)
SELECTIONS = ('all', 'NRSS')


def multiplicity(pmthit_id):
    """Per-event multiplicity = number of DISTINCT NV PMTs with >= 1 surviving hit
    (sort the ids of each event, then count the runs of equal values)."""
    return ak.to_numpy(ak.num(ak.run_lengths(ak.sort(pmthit_id, axis=-1)), axis=-1))


def compute_nfold_coin(mult, weight, n_max=120):
    """
    nfold_coin[n] = weighted fraction of events with multiplicity >= n, for n = 0..n_max.
    Normalized to the total weight of ALL events passed (events with zero hits included).
    Returns (number of events, nfold_coin).
    """
    mult, weight = np.asarray(mult), np.asarray(weight, dtype=float)
    nfold = np.array([weight[mult >= n].sum() for n in range(n_max + 1)]) / weight.sum()
    return len(weight), nfold


def tageff_file(sim_name, ce_tag, selection='all', sim_base_dir=SIM_BASE_DIR):
    """Pickle with [n_tot, nfold_coin] of one simulation / CE / selection.
    'all' keeps the historical name <sim>_epix_TagEff_<ce_tag>.p."""
    suffix = '' if selection == 'all' else f'_{selection}'
    return sim_dirs(sim_name, sim_base_dir)['tag_eff'] / f'{sim_name}_epix{suffix}_TagEff_{ce_tag}.p'


def nrss_g4ids_file(sim_name, sim_base_dir=SIM_BASE_DIR):
    """Pickle with the set of g4ids of the NR single-scatter events with S2 (EPIX output)."""
    return sim_dirs(sim_name, sim_base_dir)['processed_g4'] / f"{sim_name}_nrss_g4ids.pkl"


def load_pickle(path):
    with open(path, 'rb') as file:
        return pickle.load(file)


def save_pickle(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as file:
        pickle.dump(obj, file)


def selection_mask(eventid, selection, nrss_g4ids=None):
    """Boolean mask of the events of `selection` ('all' or 'NRSS')."""
    eventid = np.asarray(eventid)
    if selection == 'all':
        return np.ones(len(eventid), dtype=bool)
    if selection == 'NRSS':
        if nrss_g4ids is None:
            raise ValueError("selection 'NRSS' needs the set of NR-SS g4ids")
        return np.isin(eventid, np.fromiter(nrss_g4ids, dtype=np.int64, count=len(nrss_g4ids)))
    raise ValueError(f"Unknown selection '{selection}': use one of {SELECTIONS}")


def summary_row(label, n_tot, nfold_coin, err):
    """One row of the results table (1/3/4/5/10-fold coincidence)."""
    return (f"^ {label} | {n_tot} | +/-{err:.1f}% | {nfold_coin[1] * 100:.1f}% | {nfold_coin[3] * 100:.1f}% | "
            f"{nfold_coin[4] * 100:.1f}% | {nfold_coin[5] * 100:.1f}% | {nfold_coin[10] * 100:.1f}% |")


SUMMARY_HEADER = ('^ Configuration | No. selected events ^ Est. uncertainty ^ 1-fold ^ 3-fold coin ^ '
                  ' 4-fold coin ^  5-fold coin ^  10-fold coin ^ ')


def plot_tageff_comparison(ax, n_tot, nfold_coin, label, color, marker='.', xmax=16, annotate_above=False):
    """
    Plot one tagging-efficiency curve (line + markers + error bars + band) onto `ax`, and print
    its summary row for a results table.
    """
    x = np.arange(1, xmax)
    y = nfold_coin[1:xmax] * 100.
    err = systErr(n_tot)
    yerr = np.full(len(x), err)

    ax.errorbar(x, y, yerr=yerr, capsize=3, fmt=f'{marker}-', color=color, label=label)
    ax.fill_between(x, y - err, y + err, alpha=0.25, lw=0, color=color)

    # Numerical annotation every 2 points (1 decimal digit), above or below the point
    for xi, yi in zip(x[::2], y[::2]):
        if annotate_above:
            ax.text(xi, yi + err, f"{yi:.1f}%", ha='center', va='bottom', color='grey', fontsize=8.5)
        else:
            ax.text(xi, yi - err - 0.5, f"{yi:.1f}%", ha='center', va='top', color='grey', fontsize=8.5)

    ax.grid(True)
    ax.set_xlabel('N-fold coincidence')
    ax.set_ylabel('Tagging efficiency [%]')

    print(summary_row(label, n_tot, nfold_coin, err))


# ============================================================
# Tagging efficiency vs area threshold
# ============================================================
def compute_tageff_vs_area(area, weight, multiplicity, n_fold, area_thr):
    """
    Weighted fraction of events with multiplicity >= n_fold AND area >= threshold, for each
    threshold in `area_thr`. Normalized to the total weight of ALL events (as nfold_coin).
    """
    tagged = multiplicity >= n_fold
    total_weight = np.sum(weight)
    eff = np.array([np.sum(weight[tagged & (area >= thr)]) for thr in area_thr])
    return eff / total_weight


def plot_tageff_vs_area(ax, area_thr, eff, n_tot, label, color, table_thr, marker='.', annotate_above=False):
    """
    Plot one efficiency-vs-area curve (line + markers + error bars + band) onto `ax`, and print a
    summary row with the efficiency at the thresholds `table_thr` (must be points of `area_thr`).
    """
    y = eff * 100.
    # Systematic error: same lookup curve as for the n-fold plot (depends only on n_tot)
    err = systErr(n_tot)
    yerr = np.full(len(area_thr), err)

    ax.errorbar(area_thr, y, yerr=yerr, capsize=3, fmt=f'{marker}-', color=color, label=label)
    ax.fill_between(area_thr, y - err, y + err, alpha=0.25, lw=0, color=color)

    for xi, yi in zip(area_thr[::2], y[::2]):
        if annotate_above:
            ax.text(xi, yi + 1, f"{yi:.1f}%", ha='center', va='bottom', color='grey', fontsize=8)
        else:
            ax.text(xi, yi - 1, f"{yi:.1f}%", ha='center', va='top', color='grey', fontsize=8)

    # Values taken from the grid (no interpolation): thresholds not on the grid -> 'n/a'
    row_values = []
    for thr in table_thr:
        idx = np.where(area_thr == thr)[0]
        row_values.append('%.1f%%' % y[idx[0]] if len(idx) else 'n/a')

    print(f'^ {label} | {n_tot} | +/-{err:.1f}% | ' + ' | '.join(row_values) + ' |')


# ============================================================
# Tau plot
# ============================================================
def exponential_decay(x, amplitude, tau):
    """Single-exponential decay model."""
    return amplitude * np.exp(-x / tau)

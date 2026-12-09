"""
sr2_capture_time.py
===================

Support functions of SR2_capture_time_fits.ipynb: MC capture times used for the neutron-tagging-
efficiency value of the SR2 unblinding.

    Part A - cryostat neutrons : MC-truth capture times (Geant4 Save_flag = 41), cache of the
                                 Save_flag 41/100 events, unbinned fit (method 1);
    Part B - AmBe              : time of the NV events with respect to the first nuclear recoil in
                                 the LXe (Geant4 LXe branches + CE-scan summaries of the CE calibration).

Shared definitions are imported from the other modules: simulation registry and folders from
ntag_eff_mc.py, CE-scan summaries and Geant4 file lists from ce_calibration.py.
"""

# ============================================================
# Imports
# ============================================================
import os
from pathlib import Path

import awkward as ak
import numpy as np
import pandas as pd

from ntag_eff_mc import SIM_BASE_DIR, SIM_CONFIG, sim_dirs
from ce_calibration import list_g4_files, load_scan_summary


# ============================================================
# Part A - cryostat neutrons: MC-truth capture times (Save_flag = 41)
# ============================================================
# Save_flag: 41 = nCapture OR neutronInelastic with alpha + 13C among the secondaries
# (Xenon1tSteppingAction.cc)
FLAG41_BRANCHES = ['eventid', 'e_pri', 'Save_flag', 'Save_t',
                   'pmthitTime', 'pmthitEnergy', 'pmthitID']


def build_flag41_cache(sim_name, sim_base_dir=SIM_BASE_DIR, sim_config=SIM_CONFIG,
                       branches=FLAG41_BRANCHES, overwrite=False):
    """
    Read the raw Geant4 .root files of `sim_name` one at a time, apply the eventid offset
    (primaries per file x file index) and keep only the events with at least one Save_flag entry
    equal to 41 or 100; one parquet file per .root file in <sim>/chunks/flag41_100/.
    The original cache in <sim>/chunks/ is not touched.

    If the cache already exists it is reused (overwrite=True rebuilds it).
    Returns (sorted list of chunk files, summary dict or None if the cache was reused).
    """
    import uproot

    dirs = sim_dirs(sim_name, sim_base_dir)
    sel_dir = dirs['flag41_100']
    existing = sorted(str(p) for p in sel_dir.glob(f'{sim_name}_chunk_*.parquet'))
    if existing and not overwrite:
        print(f'Cache already present: {sel_dir} ({len(existing)} chunks)')
        return existing, None
    sel_dir.mkdir(parents=True, exist_ok=True)

    prefix = sim_name.replace('.', '_')
    n_prim = sim_config[sim_name]          # primaries per G4 file

    chunk_files = []
    s = dict(n_rows_total=0, n_rows_selected=0, n_evt_41=0, n_evt_100=0, n_evt_both=0)
    chunk_id = 0
    for i in range(len(os.listdir(dirs['g4'])) + 1):
        f = dirs['g4'] / f'{prefix}_{i:04d}.root'
        if not f.is_file():
            continue
        with uproot.open(f) as rd:
            g4 = rd['events'].arrays(branches)

        # Shift eventid so it stays unique across all G4 files
        g4['eventid'] = g4['eventid'] + n_prim * i
        s['n_rows_total'] += len(g4)

        # Event-level masks: at least one entry with the given flag
        has_41 = ak.any(g4['Save_flag'] == 41, axis=1)
        has_100 = ak.any(g4['Save_flag'] == 100, axis=1)
        s['n_evt_41'] += int(ak.sum(has_41))
        s['n_evt_100'] += int(ak.sum(has_100))
        s['n_evt_both'] += int(ak.sum(has_41 & has_100))

        keep = has_41 | has_100
        out = sel_dir / f'{sim_name}_chunk_{chunk_id:04d}.parquet'
        ak.to_parquet(g4[keep], str(out))
        chunk_files.append(str(out))
        s['n_rows_selected'] += int(ak.sum(keep))
        print(f'{f.name}: {int(ak.sum(keep))} / {len(g4)} events -> {out.name}')
        chunk_id += 1
        del g4, has_41, has_100, keep

    print(f'\n{chunk_id} chunks written to {sel_dir}')
    print(f"Total events read:     {s['n_rows_total']}")
    print(f"Selected events:       {s['n_rows_selected']} ({s['n_rows_selected'] / s['n_rows_total']:.3%})")
    print(f"  with Save_flag = 41:  {s['n_evt_41']}")
    print(f"  with Save_flag = 100: {s['n_evt_100']}")
    print(f"  with both:            {s['n_evt_both']}")
    return chunk_files, s


def flag41_chunk_files(sim_name, sim_base_dir=SIM_BASE_DIR):
    """Sorted list of the flag41_100 cache files of a simulation."""
    sel_dir = sim_dirs(sim_name, sim_base_dir)['flag41_100']
    return sorted(str(p) for p in sel_dir.glob(f'{sim_name}_chunk_*.parquet'))


def read_save_flag_entries(chunk_files):
    """
    Entry-level Save_t and eventid of the Save_flag = 41 and = 100 entries, per-event number of
    41 / 100 entries, and Save_t(100) - Save_t(41) of the events with exactly one entry of each.
    Chunks are processed one at a time, keeping only flat numpy arrays.
    """
    t41_list, eid41_list = [], []
    t100_list, eid100_list = [], []
    n41_list, n100_list, dt_list = [], [], []

    for f in chunk_files:
        chunk = ak.from_parquet(f, columns=['eventid', 'Save_flag', 'Save_t'])
        sf = chunk['Save_flag']
        st = chunk['Save_t']
        assert ak.all(ak.num(sf, axis=1) == ak.num(st, axis=1)), f'Length mismatch in {f}'

        # eventid broadcast to entry level
        eid = ak.broadcast_arrays(chunk['eventid'], sf)[0]
        m41 = sf == 41
        m100 = sf == 100

        t41_list.append(ak.to_numpy(ak.flatten(st[m41])))
        eid41_list.append(ak.to_numpy(ak.flatten(eid[m41])))
        t100_list.append(ak.to_numpy(ak.flatten(st[m100])))
        eid100_list.append(ak.to_numpy(ak.flatten(eid[m100])))

        # Per-event multiplicity and time difference (one entry per flag only)
        n41 = ak.to_numpy(ak.sum(m41, axis=1))
        n100 = ak.to_numpy(ak.sum(m100, axis=1))
        one_each = (n41 == 1) & (n100 == 1)
        n41_list.append(n41)
        n100_list.append(n100)
        dt_list.append(ak.to_numpy(ak.firsts(st[m100][one_each]) - ak.firsts(st[m41][one_each])))

        del chunk, sf, st, eid, m41, m100

    return dict(t41=np.concatenate(t41_list), eid41=np.concatenate(eid41_list),
                t100=np.concatenate(t100_list), eid100=np.concatenate(eid100_list),
                n41=np.concatenate(n41_list), n100=np.concatenate(n100_list),
                dt=np.concatenate(dt_list))


def primary_energy_map(chunk_files):
    """pandas Series e_pri [keV] indexed by eventid (first primary if e_pri is per primary)."""
    eid_list, e_list = [], []
    for f in chunk_files:
        c = ak.from_parquet(f, columns=['eventid', 'e_pri'])
        e = c['e_pri']
        if e.ndim > 1:
            e = ak.firsts(e)
        eid_list.append(ak.to_numpy(c['eventid']))
        e_list.append(ak.to_numpy(e))
    return pd.Series(np.concatenate(e_list), index=np.concatenate(eid_list))


def load_t41_us(sim_name, sim_base_dir=SIM_BASE_DIR, ns_to_us=1e-3):
    """Save_t [µs] of the Save_flag = 41 entries of a simulation, from its flag41_100 cache."""
    files = flag41_chunk_files(sim_name, sim_base_dir)
    if not files:
        raise FileNotFoundError(f'No flag41_100 cache for {sim_name}: run build_flag41_cache({sim_name!r})')
    out = []
    for f in files:
        c = ak.from_parquet(f, columns=['Save_flag', 'Save_t'])
        out.append(ak.to_numpy(ak.flatten(c['Save_t'][c['Save_flag'] == 41])))
    return np.concatenate(out) * ns_to_us


# ------------------------------------------------------------
# Fit method 1 (Elena): extended unbinned ML, x0 = 0, no background
# ------------------------------------------------------------
def capture_cdf_x0(t, tau, tm):
    """Cumulative fraction of captures between 0 and t, normalized to 1 (x0 = 0)."""
    tp = 1 / (1 / tau + 1 / tm)
    u = np.clip(t, 0, None)
    return ((1 - np.exp(-u / tau)) - (tp / tau) * (1 - np.exp(-u / tp))) / (1 - tp / tau)


def capture_density_x0(t, nsig, tau, tm):
    """Capture-time density [captures/µs]; nsig = total captures in [0, inf)."""
    tp = 1 / (1 / tau + 1 / tm)
    return nsig * (np.exp(-t / tau) - np.exp(-t / tp)) / (tau - tp)


def fit_capture_unbinned(t, t_start, t_end, tau0=25.0, tm0=1.0, tau_lim=(5, 200), tm_lim=(1e-5, 50)):
    """Extended unbinned ML fit of capture times in (t_start, t_end) [µs]; exact zeros always
    excluded. Returns (Minuit object, number of entries in the fit window)."""
    from iminuit import Minuit, cost

    x = t[(t > t_start) & (t < t_end)]

    def model(x, nsig, tau, tm):
        integ = nsig * (capture_cdf_x0(t_end, tau, tm) - capture_cdf_x0(t_start, tau, tm))
        return integ, capture_density_x0(x, nsig, tau, tm)

    m = Minuit(cost.ExtendedUnbinnedNLL(x, model), nsig=float(len(x)), tau=tau0, tm=tm0)
    m.limits['nsig'] = (0, None)
    m.limits['tau'] = tau_lim
    m.limits['tm'] = tm_lim
    m.migrad()
    m.hesse()
    return m, len(x)


# ============================================================
# Part B - AmBe: time of the NV events with respect to the nuclear recoil in the LXe
# ============================================================
# LXe branches of the 'events' tree (mc: src/Xenon1tAnalysisManager.cc, l. 387-411 and 703-742).
# One entry per energy deposit in the sensitive volume of the TPC (LXe AND GXe, src/XenonNtTPC.cc:339-340):
#   type   : name of the depositing particle (Xe ions: 'Xe131', 'Xe131[39.578]', ...)
#   edproc : process of the step ('hadElastic', 'ionIoni', ...)
#   ed     : deposited energy [keV]
#   time   : global time of the step since the start of the event [s]   <-- seconds
#   xp, yp, zp : position of the post-step point [mm]
BR_TIME, BR_ED, BR_TYPE, BR_PROC = "time", "ed", "type", "edproc"
LXE_TIME_TO_NS = 1e9            # 'time' is stored in seconds (Xenon1tAnalysisManager.cc:742)
NR_TYPE_PREFIX = "Xe"           # Xe ions, also excited states ('Xe131[39.578]')
# LXe active volume (same cut as m_pRecordOnlyActiveVolume in the mc code, l. 711): excludes the GXe
LXE_ACTIVE = dict(r_max=665.0, z_min=-1548.0, z_max=10.0)   # mm
LXE_BRANCHES = ["eventid", "etot", BR_TIME, BR_ED, BR_TYPE, BR_PROC, "creaproc", "parenttype",
                "xp", "yp", "zp"]


def nr_deposit_mask(a, active_only=True):
    """Nuclear-recoil deposits made by the neutron (as the NR S1 selected in the data):
      - Xe ion whose parent is a neutron (hadElastic, neutronInelastic), but not from nCapture
        (capture recoil, ~0.1 keV, followed by the capture gammas);
      - neutron step with a local energy deposit (hadElastic without a recoil track).
    Excluded: Xe ions from 'conv' (pair production of a gamma, eV recoils of the nucleus).
    active_only: only deposits in the LXe active volume (LXE_ACTIVE)."""
    xe_from_n = (ak.str.starts_with(a[BR_TYPE], NR_TYPE_PREFIX)
                 & (a["parenttype"] == "neutron") & (a["creaproc"] != "nCapture"))
    n_elastic = (a[BR_TYPE] == "neutron") & (a[BR_PROC] == "hadElastic")
    mask = (xe_from_n | n_elastic) & (a[BR_ED] > 0)
    if active_only:
        mask = mask & ((a["xp"]**2 + a["yp"]**2 < LXE_ACTIVE["r_max"]**2)
                       & (a["zp"] > LXE_ACTIVE["z_min"]) & (a["zp"] < LXE_ACTIVE["z_max"]))
    return mask


def first_nr_time_ns(a, nr):
    """Time [ns] of the first NR deposit of every primary (inf if none)."""
    t = ak.to_numpy(ak.fill_none(ak.min(ak.where(nr, a[BR_TIME], np.inf), axis=1), np.inf))
    return t * LXE_TIME_TO_NS


def nr_energy_kev(a, nr):
    """Total NR energy [keV] of every primary."""
    return ak.to_numpy(ak.sum(ak.where(nr, a[BR_ED], 0.0), axis=1))


def show_nr_steps(a, nr, t_first, e_nr, i, n_max=6):
    """NR deposits of primary i: particle, process, creator process, parent, energy, time, radius."""
    ev, m = a[i], nr[i]
    print(f"--- eventid {ev['eventid']}: first NR at {t_first[i]:.2f} ns, NR energy {e_nr[i]:.2f} keV")
    rows = zip(ev[BR_TYPE][m], ev[BR_PROC][m], ev["creaproc"][m], ev["parenttype"][m],
               ev[BR_ED][m], ev[BR_TIME][m] * LXE_TIME_TO_NS,
               np.sqrt(ev["xp"][m]**2 + ev["yp"][m]**2), ev["zp"][m])
    for k, (ty, pr, cp, pt, ed, t, r, z) in enumerate(rows):
        if k >= n_max:
            break
        print(f"    {ty:>14} {pr:>11} created by {cp:>16} parent {pt:>10} | "
              f"ed = {ed:8.3f} keV, t = {t:10.2f} ns, r = {r:5.0f} mm, z = {z:6.0f} mm")


def tpc_nr_times(files, primaries_per_file, separate_ids, min_nr_kev, max_nr_kev):
    """g4id (sorted) and time [ns] of the first nuclear-recoil deposit in the LXe active volume,
    for the primaries with a NR energy in (min_nr_kev, max_nr_kev).
    files: (file index, path) pairs, as returned by list_g4_files; the eventid offset
    primaries_per_file * index is the same one used by the parquet cache (cache_g4_chunks)."""
    import uproot

    if not separate_ids:
        raise NotImplementedError("Only separate_ids = True (eventid offset per file) is implemented")
    ids, times = [], []
    for index, path in files:
        with uproot.open(path) as f:
            a = f["events"].arrays(LXE_BRANCHES)
        nr = nr_deposit_mask(a)
        e_nr = nr_energy_kev(a, nr)
        t_nr = first_nr_time_ns(a, nr)
        keep = np.isfinite(t_nr) & (e_nr > min_nr_kev) & (e_nr < max_nr_kev)
        ids.append(ak.to_numpy(a["eventid"])[keep] + primaries_per_file * index)
        times.append(t_nr[keep])
        del a, nr
    ids, times = np.concatenate(ids), np.concatenate(times)
    order = np.argsort(ids)
    return ids[order], times[order]


def _sample_dt(ds, sim_name, ce, area_threshold, min_nr_kev, max_nr_kev, use_tpc_nr=True):
    """dt [µs] and g4id of the NV events of one sample (area >= area_threshold), the NR ids
    (or None) and the number of generated primaries."""
    base = Path(ds["sim_base_dir"])
    summary = base / sim_name / "hit_sim_outputs" / "ce_scan" / f"{sim_name}_CEscan_all.npz"
    loaded = load_scan_summary(summary)
    if loaded is None:
        raise FileNotFoundError(f"{summary} not found: run sections 2-3 of the CE calibration notebook")
    events, n_prim = loaded
    if ce not in events:
        raise KeyError(f"CE = {ce} not in {summary.name}: available {sorted(events)}")
    ev = events[ce]
    sel = ev["area"] >= area_threshold
    t_ev, g4 = ev["t_start_ns"][sel], ev["g4id"][sel]
    if not use_tpc_nr:
        return t_ev / 1000, g4, None, n_prim
    nr_ids, nr_t = tpc_nr_times(list_g4_files(base / sim_name, sim_name),
                                ds["primaries_per_file"], ds["separate_ids"], min_nr_kev, max_nr_kev)
    idx = np.clip(np.searchsorted(nr_ids, g4), 0, len(nr_ids) - 1)
    found = (len(nr_ids) > 0) & (nr_ids[idx] == g4)
    print(f"  {sim_name}: {len(nr_ids)} primaries with a NR in the LXe "
          f"({len(nr_ids) / n_prim:.1%} of {n_prim}), {found.sum()} NV events")
    return (t_ev[found] - nr_t[idx[found]]) / 1000, g4[found], nr_ids, n_prim


def capture_dt(ds, ce, area_threshold, min_nr_kev, max_nr_kev, use_tpc_nr=True):
    """dt [µs] of the MC NV events with area >= area_threshold (with/without-gamma samples merged)
    and number of triggers: primaries with a nuclear recoil in the LXe (use_tpc_nr) or all
    generated primaries. ds: one entry of DATASETS."""
    dts, n_trig = [], 0
    for sim_name in (ds["sim_without_gamma"], ds["sim_with_gamma"]):
        dt, g4, nr_ids, n_prim = _sample_dt(ds, sim_name, ce, area_threshold, min_nr_kev, max_nr_kev,
                                            use_tpc_nr)
        dts.append(dt)
        if use_tpc_nr:
            n_trig += len(nr_ids)
        else:
            n_trig += n_prim
            print(f"  {sim_name}: {n_prim} primaries, {len(dt)} NV events")
    return np.concatenate(dts), n_trig


def capture_dt_one_sample(ds, ce, area_threshold, min_nr_kev, max_nr_kev, sim_key="sim_with_gamma"):
    """dt [µs] and g4id of the NV events (area >= area_threshold) matched to a NR in the LXe,
    for one sample only; also returns the g4id of all the primaries with a NR."""
    dt, g4, nr_ids, _ = _sample_dt(ds, ds[sim_key], ce, area_threshold, min_nr_kev, max_nr_kev)
    return dt, g4, nr_ids

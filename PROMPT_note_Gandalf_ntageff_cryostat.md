# Prompt: technical note on `Gandalf_ntageff_cryostat.ipynb`

> Da incollare così com'è in una nuova sessione (Opus 5.5, effort alto), con working directory
> `C:\Users\virgi\Desktop\claude_playground`.

---

## Role and goal

You are a physicist-programmer working on the XENONnT Neutron Veto (NV). Your task is to write a
**precise, complete technical note in English** that documents, step by step, the whole analysis
performed by the Jupyter notebook

`NVanalysisVirgi/Gandalf_ntageff_cryostat.ipynb`

together with its support module `NVanalysisVirgi/ntag_eff_mc.py` (imported as `ntm`), where all
the functions and shared definitions of the analysis live.

The note must allow **anyone, in the future, to reproduce the analysis from scratch** without having
to reverse-engineer the notebook: inputs, software, configuration, every processing step, every
selection, every formula, every output file, every plot, and the known caveats.

**Scope: ignore completely the section "Errors/Problems"** (from that heading, cell 56, to the end of
the notebook). It is the author's log of past mistakes, not part of the analysis: do not document it,
do not quote it, do not review its code (it still calls functions by their old names, which is
expected). You may mention in one sentence, in the cell map, that it exists and is out of scope.
The SR2 capture-time fits that used to be in this notebook now live in `SR2_capture_time_fits.ipynb`:
**do not read or document that notebook**; only mention in one sentence that it exists.

The goal is documentation, not modification: **do not edit the notebook or any code file.** Do not
run the notebook either: the data live on the UChicago Midway cluster (`/project2/lgrandi/...`,
`/home/vmazza/...`) and are not available on this machine. You may read the saved cell outputs.

## Files to read (all of them, fully, before writing)

1. `NVanalysisVirgi/Gandalf_ntageff_cryostat.ipynb` — the notebook. Read **both the source and the
   saved outputs** of every cell (printed statistics, fit results, tables, warnings). The outputs
   are the source of any number you quote. **Important:** the notebook was reorganised (functions
   moved to `ntag_eff_mc.py`, new 'NRSS' selection) after its outputs were saved. The saved outputs
   therefore come from the previous version of the code: the computations are the same for the
   'all' selection, but outputs of the 'NRSS' selection and of the new `[CHECK]` lines do not exist
   yet. Never present an output as produced by code that did not produce it; where an output is
   missing, write "not available in the saved notebook".
2. `NVanalysisVirgi/ntag_eff_mc.py` — support module: simulation registry (`SIM_BASE_DIR`,
   `SIM_CONFIG`, labels/colors), folder layout (`sim_dirs`), spectrum weights
   (`get_spectrum_weights`), multiplicity and tagging efficiency (`multiplicity`,
   `compute_nfold_coin`, `selection_mask`, `SELECTIONS`, `tageff_file`, `nrss_g4ids_file`),
   `systErr`, plotting helpers, `exponential_decay`. (`sr2_capture_time.py` belongs to
   `SR2_capture_time_fits.ipynb`: out of scope, do not read it.)
3. `hit_sim_v4.py` (in the project root, one level above the notebook; imported as `hit_sim`) — the
   NV hitlet simulator. Document exactly what `load_qe`, `reading_cdf`, `cut_nveto_data`,
   `convert_energy_to_wavelength`, `applying_cut_and_charge`, `cut_surviving` do (QE, SPE acceptance,
   collection efficiency, charge sampling from the CDF, order of the cuts).
4. `report_hitsim.md` (project root) — an existing report on the hitlet simulator; use it for
   consistency, but the code is the reference if they disagree.
5. The output files already present in `NVanalysisVirgi/`:
   `g4ids_<sim>_NVtagged5-fold_epix.txt` / `..._NVuntagged5-fold_epix.txt` (format and meaning only).

Do not read the `CE_calibration_*` notebooks, `ce_calibration.py` or
`nv_tagging_efficiency_analysis_v2.py`: they are not used by this notebook, and the origin of `ce`
is given below.

## Facts confirmed by the author (use them; do not mark them "TO BE CONFIRMED")

- **Simulations.** All simulations analysed here were produced by the author (V. Mazza) following
  Pietro's guidelines: one G4 file per index, each restarting `eventid` from 0, hence
  `separate_ids = True`. The "Pavel" branch (`separate_ids = False`) is legacy and is not used.
- **Simulation production is out of scope.** The note does not have to explain how to regenerate the
  Geant4 / EPIX simulations. The Geant4 and EPIX configuration files will be distributed together
  with the notebook: refer to them as "the accompanying Geant4 and EPIX configuration files". A future
  analyst who needs new simulations produces them with those settings; the note starts from
  existing G4 `.root` files and EPIX `*_wfsim_instructions.csv` outputs.
- **Gd concentrations.** Gd mass fractions 0.02 %, 0.1 %, 0.2 % correspond to 500, 2500, 5000 ppm
  of the salt (Gd₂(SO₄)₃·8H₂O); pure water has no Gd.
- **Neutron energy spectra** (`steel_U238.dat`, `Al2O3_U238.dat`, `PTFE_Th228.dat`) are the standard
  ones shipped with the XENONnT Geant4 `mc` repository (`macros/spectra/neutron/`); treat them as
  validated inputs.
- **Collection efficiency `ce = 0.752`.** It is the value found for SR0 with the SR0 configuration of
  the hitlet simulator, and the one used in the previous SR0 version of this analysis by a
  colleague. It is used here as is; it is not a new calibration for SR2. Say this explicitly.
- **SPE acceptance per PMT** (cell 22): fixed list of values, assumed valid also for SR2 (checked
  with the NV group).
- **`systErr`** (`ntag_eff_mc.py`) is a function inherited from Pietro's analysis code and kept
  unchanged: an empirical lookup (number of events → uncertainty in %), with no further derivation
  available. Document it as such.
- **No time window in the MC.** Multiplicity and area use all surviving PMT hits, regardless of their
  time: this is a deliberate choice, not a bug. State it as an analysis choice and note the
  difference with respect to data (where a veto window is applied).
- **Two event selections (denominator of the efficiency).** The tagging efficiency is computed and
  saved for both, because the author wants both:
  - `'all'`: every event processed by EPIX (any interaction type, S1 and/or S2, single or multiple
    scatter) — the historical definition;
  - `'NRSS'`: nuclear recoils, single scatter, with S2 = g4ids with exactly one S2 row (`type == 2`)
    in the EPIX output (cell 17, saved as `<sim>_nrss_g4ids.pkl`). S1 is not required.
  `SELECTION_COMPARE` (cell 46) chooses which one is shown in the comparison plots across
  simulations. Explain both definitions precisely and what each efficiency means physically.
- **`n_tot`**: number of events of the selection (not of all primaries). The old debug issue on
  `n_tot` is solved; do not list it as an open problem.
- **Units:** `pmthitTime` is in seconds (hence ×1e6 → µs); `e_pri` is in keV.
- **Tau-fit ranges** (`FIT_MIN_US = 10`, per-simulation `fit_max`): chosen by eye, up to where the
  behaviour of the fit was of interest. Say so; they are not optimised.
- **Tagged / untagged g4id lists** (`g4ids_*_NVtagged5-fold_epix.txt`, cell 49): currently not used
  by any downstream analysis. Document them briefly as an optional output that can be regenerated
  from cell 49 ('all' selection only).

## Step-by-step procedure for you

**Step 1 — Map the notebook.** Build a table of all cells (0–55): index, type, section heading,
one-line purpose, whether it is *main pipeline*, *optional/diagnostic* or *development helper*.
Identify which variables each cell needs and produces, so the execution order and the dependencies
are explicit (e.g. the "Load data" cells allow skipping the processing). List cells 56+ as the
out-of-scope "Errors/Problems" section in one row.

**Step 2 — Understand the inputs.** For each simulation (`Water_Cryostat_neutron`,
`GdWater0_02/0_1/0_2_Cryostat_neutron`; the PMT-neutron ones are commented out and only need a
mention): Gd concentration (see the confirmed facts above), source location, primaries per file
(`ntm.SIM_CONFIG`), the `separate_ids` logic. Describe the directory layout under
`SIM_BASE_DIR/<sim>/` (`ntm.sim_dirs`: `*.root`, `processed_epix/`, `chunks/`, `processed_geant4/`,
`hit_sim_outputs/`, `tag_eff/`) and all external inputs (EPIX detector config, PMT QE json, SPE
acceptance list, charge CDF `.npy`, neutron spectra `.dat`).

**Step 3 — Follow the pipeline in order and explain each step**, with the physics motivation, the
exact algorithm, and the relevant references (`cell N`, `ntag_eff_mc.py:line`):
- diagnostics (primaries per file, g4id ranges, EPIX truncation check and its 50 % threshold);
- reading EPIX csv output, the g4id offset `g4_primaries * file_index`, `type == 2` (S2) selection,
  NR / NR-SS counting, saving of `epix_selected_g4ids` and of the NR-SS g4ids;
- reading the G4 ROOT files chunk-by-chunk (branches kept, eventid offset, parquet cache,
  `all_g4ids`);
- source-spectrum weighting (`ntm.get_spectrum_weights('steel_U238')`): the flat generated spectrum,
  the extension to 0 and 10 MeV, normalization to the last point, and what the weight means;
- per-chunk processing: EPIX selection → weights → hitlet simulator (QE, SPE acceptance, CE, charge
  sampling) → per-event `area`; concatenation and saved files;
- area spectra (unweighted / weighted, `density=True`, the 5 PE threshold), the per-simulation
  statistics printed in the comparison cell, saved `_Area.npy` / `_Weight.npy`;
- multiplicity definition (number of distinct NV PMTs with ≥1 surviving hit, `ntm.multiplicity`),
  the cumulative `nfold_coin[n]` = weighted fraction of the selected events with multiplicity ≥ n
  (`ntm.compute_nfold_coin`), its denominator for each selection, the `systErr` uncertainty, the
  `[CHECK]` against the previously saved curve, the saved pickles
  (`<sim>_epix_TagEff_<ce_tag>.p` for 'all', `<sim>_epix_NRSS_TagEff_<ce_tag>.p` for 'NRSS') and
  the `ce_tag` naming convention;
- comparison across simulations (n-fold curves and the summary table, for `SELECTION_COMPARE`);
- tagging efficiency vs area threshold at fixed 5-fold, its normalization, and the consistency check
  `eff(A ≥ 0) == nfold_coin[5]`;
- PMT hit-time distribution ("tau plot"): histogram settings, fit window `[10 µs, fit_max]` per
  simulation, single-exponential model, and the reduced χ² **as computed in the code**.

**Step 4 — Collect the results.** Copy from the saved outputs the key numbers (event counts at each
stage, tagging efficiencies at 1/3/4/5/10-fold, efficiency vs area, τ fits with errors and χ²)
into tables. Every number must say which simulation, which `ce` and which selection it refers to
(all saved outputs are for the 'all' selection). If a cell has no saved output, write "not
available in the saved notebook" — **never invent or estimate a value.**

**Step 5 — Critical review (separate section "Caveats and open issues").** Check the code critically
and list, with references, everything a reproducer must know. At least verify and comment on:
- the eventid offset assumes every file has exactly `g4_primaries` events and contiguous ids;
- the denominator of the efficiency includes the selected events with zero area / zero hits;
- `systErr` is an empirical lookup, not a statistical error, and is the same for all n-fold points;
- the "reduced χ²" of the tau fit uses `(residual / y)²`, which is not a standard χ²;
- `get_spectrum_weights` hard-codes row indices 100/101 of the `.dat` file;
- the 'NRSS' definition (exactly one S2 row in EPIX, no S1 requirement, no fiducial-volume or
  energy cut) and how it relates to a WIMP-like selection in data.
Add anything else you find. Distinguish clearly between *bugs*, *approximations/assumptions* and
*style issues*; do not overstate.

**Step 6 — Write the note.**

## Required structure of the note

1. Title, author placeholder, date, notebook name and version (git commit if available:
   `git -C NVanalysisVirgi log -1 --format=%H -- Gandalf_ntageff_cryostat.ipynb ntag_eff_mc.py`).
2. Abstract (5–8 lines): what is measured and the main results.
3. Introduction: NV neutron tagging, why MC efficiency for cryostat (radiogenic, U-238 SF) neutrons,
   Gd-loaded water vs pure water.
4. Software environment: strax, straxen, cutax, awkward, uproot, scipy, custom modules
   (`ntag_eff_mc`, `hit_sim_v4`); note that `xenonnt_plot_style` is blocked on purpose (cell 1) and
   why.
5. Input data and configuration (Step 2), including a table of all tunable parameters with their
   value and the cell (or module line) where they are set (`set_sim_name`, `separate_ids`, `ce`,
   `multiplicity_thr`, `SELECTION_COMPARE`, `N_FOLD`, area grid, `FIT_CONFIG`, `N_BINS`,
   `TIME_MAX_US`, `FIT_MIN_US`, `SIM_CONFIG`, ...).
6. Analysis pipeline, one subsection per step (Step 3), each with: purpose, inputs, method,
   formulas, outputs (files with full path pattern), references.
7. Results (Step 4), with tables, and a list of the plots produced (what is on each axis, how to
   read it).
8. Caveats and open issues (Step 5).
9. **Reproduction recipe**: a numbered checklist — environment, where the inputs must be, what to set
   in the configuration cells, which cells to run in which order for (a) a full processing of one
   simulation, starting from existing G4 `.root` and EPIX `.csv` files, (b) only the analysis and
   comparison plots from cached outputs (including what to rerun to obtain the NR-SS g4ids for a
   simulation processed before the 'NRSS' selection existed: cells 16–17); expected outputs and
   runtime/RAM notes taken from the printed RAM monitoring. Simulation production is not part of
   the recipe (see the confirmed facts).
10. Appendix: glossary (NR, SS/MS, EPIX, hitlet, PE, n-fold, CE, QE, SPE acceptance, τ), and the
    cell map from Step 1.

## Style rules

- English, technical, concise, impersonal. Units always (µs, ns, keV, PE). Formulas in LaTeX.
- Every statement about the code must be traceable to a cell number or a `file:line`.
- When something is ambiguous or not determinable from the files, write **"TO BE CONFIRMED:"**
  followed by the question; collect all of them at the end of the Caveats section. Do not guess.
- Do not copy large code blocks; short snippets (≤10 lines) only where they define something.

## Output

- Write the note as Markdown in `NVanalysisVirgi/notes/Gandalf_ntageff_cryostat_note.md`
  (create the folder if needed).
- Then produce a LaTeX version of the same content in
  `NVanalysisVirgi/notes/Gandalf_ntageff_cryostat_note.tex` (article class, `amsmath`, `siunitx`,
  `booktabs`, `hyperref`), compilable standalone.
- At the end, reply with: the paths of the files, a 10-line summary of the note, and the full list of
  "TO BE CONFIRMED" questions so that I can answer them.

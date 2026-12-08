"""
Rutford data configuration: every setting run_rutford.py's steps need
(paths, retrieval, processing, modelling, ice thickness, polarity) and the
switches for the per-station QC figures they draw.

Edit values here rather than inside functions, so every run is reproducible
and the settings used are written alongside the data.
"""
from pathlib import Path

from src.retrieval import RetrievalSettings

# ---------------------------------------------------------------------------
# Paths (resolved relative to this file, so scripts work from any directory)
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent

# Every study shares one networks directory: networks/<network>/<station>/ for
# the data and per-station results, networks/<network>/00_FIGURES/ for the
# per-station QC figures and networks/<network>/00_TABLES/ for the per-network
# result tables (src/tables.py). The station CSV picks the study's networks and
# stations. Publication figures and tables are made only by the notebooks
# (publications/); results/ holds what belongs to no network.
STATION_CSV = SCRIPT_DIR / "networks" / "stations_RUTFORD.csv"
BASE_PATH = (SCRIPT_DIR / "networks").resolve()
LOG_DIR = (SCRIPT_DIR / "logs").resolve()
RESULTS_DIR = (SCRIPT_DIR / "results").resolve()

# ---------------------------------------------------------------------------
# Station selection
# ---------------------------------------------------------------------------
# Stations with radar ice thickness below this (m) are skipped.
# Set to None to keep all stations, including those with no ice thickness.
MIN_ICE_THICKNESS = 500.0

# ---------------------------------------------------------------------------
# Data retrieval
# ---------------------------------------------------------------------------
RETRIEVAL = RetrievalSettings(
    # Event catalogue. NOTE: the manuscript cites ISC-GEM; the ISC FDSN service
    # serves the ISC Bulletin by default. Set event_catalog to match the text
    # (or change the text) once you have confirmed which you want.
    event_client="ISC",
    event_catalog=None,
    min_magnitude=5.0,
    # If fewer than min_events events are retrieved at min_magnitude, events
    # down to fallback_min_magnitude are added (None = no fallback). The
    # threshold used is saved per station and quoted in the supplementary table.
    min_events=5,
    fallback_min_magnitude=4.6,
    # 30-90 deg for RFs and ACs; 120-180 deg (PKIKP) used for ACs only.
    distance_ranges=((30.0, 90.0), (120.0, 180.0)),
    earth_model="iasp91",
    phases=("P", "PKIKP"),
    # Long windows: processing trims to -10/+100 s, but the extra pre-event
    # data gives noise windows for SNR.
    t_before=60.0,
    t_after=150.0,
    # Preferred channel band codes, best first. Anything else with three
    # components is used as a fallback.
    band_priority=("HH", "BH", "EH", "SH", "DP", "GP", "CH", "DH", "GL"),
    min_coverage=0.95,
    default_data_client="EARTHSCOPE",
    data_client_aliases={
        "IRISDMC": "EARTHSCOPE",
        "IRISPH5": "EARTHSCOPE",
        "IRIS": "EARTHSCOPE",
        "AUSPASS": "AUSPASS",
        "GEOFON": "GEOFON",
        "RESIF": "RESIF",
    },
)
 
# ---------------------------------------------------------------------------
# Preprocessing (shared by RFs and autocorrelations)
# ---------------------------------------------------------------------------
from src.preprocess import PreprocessSettings  # noqa: E402
 
PREPROCESS = PreprocessSettings(
    remove_response=True,
    output="VEL",
    pre_filt_low=(0.02, 0.04),
    pre_filt_high_frac=(0.40, 0.45),
    water_level=60.0,
    polarity_flips={
        "9B.*.*.??Z": -1,   # BEAMISH (2016-19 deployments)
        "6L.*.*.??Z": -1,   # BEAMISH 2019-20
    },
)
 
# ---------------------------------------------------------------------------
# Receiver functions
# ---------------------------------------------------------------------------
from src.receiver_functions import RFSettings  # noqa: E402
 
RF = RFSettings(
    distance_range=(30.0, 90.0),
    highpass=0.05,
    sampling_rate=40.0,
    gauss=4.0,
    source_window=(-10.0, 30.0, 5.0),
    noise_window=(-45.0, -5.0),
    save_window=(-10.0, 30.0),
    # SNR (dB) = 20 log10(RMS signal / RMS noise), s relative to P.
    # snr_<Z|R|T> (used in RF_QC_SETS / MODEL.rf_rules): signal 0-5 s after P,
    # where the P pulse and the ice phases (Ps, PpPs, PpSs+PsPs; < 3 s under
    # ~2.4 km of ice) arrive. Noise stays 10 s before P: RMS is normalised by
    # window length, so the windows need not match, and the longer noise
    # window gives a steadier noise estimate. snr10_* is the previous
    # 10 s / 10 s definition, kept for comparison only.
    snr_definitions={
        "snr": ((-10.0, 0.0), (0.0, 5.0)),
        "snr10": ((-10.0, 0.0), (0.0, 10.0)),
        "snrlong": ((-45.0, -5.0), (0.0, 5.0)),
    },
)
 
# ---------------------------------------------------------------------------
# Receiver function QC sets for plotting and stacking
# ---------------------------------------------------------------------------
# One figure is made per set. Rules: column -> (min, max) or exact value.
# Columns are those in rf_metrics.csv, plus "loo_cc" (correlation of each RF
# with the stack of the others that pass the remaining rules).
# Thresholds are starting points to explore, not final choices.
_SNR = {"snr_Z": (2., None)}                       # manuscript: 5 dB
_SHAPE = {"rf_pre_noise": (None, 0.3),              # little acausal energy
          "rf_t_over_r": (None, 1.0)}               # transverse weaker than radial
 
RF_QC_SETS = {
    "00_all": {},
    "03_snrZ2_shape": {**_SNR, **_SHAPE},
}
RF_PLOT_XLIM = (-2.0, 10.0)
 

# ---------------------------------------------------------------------------
# Autocorrelations
# ---------------------------------------------------------------------------
from src.autocorrelation import ACSettings  # noqa: E402
 
AC = ACSettings(
    # Ranges used in the stacks / main figures (manuscript)
    distance_ranges={"Z": ((30.0, 90.0), (120.0, 180.0)),   # vertical: both ranges
                     "R": ((30.0, 90.0),)},                  # radial: near range only
    # Ranges calculated and saved (radial 120-180 kept for comparison only)
    compute_ranges={"Z": ((30.0, 90.0), (120.0, 180.0)),
                    "R": ((30.0, 90.0), (120.0, 180.0))},
    window=(-10.0, 120.0),            # manuscript; old code used -10 to +120 s
    sampling_rate=40.0,
    whitening_width={"Z": 1, "R": 0.5},   # manuscript; old code used one ice-based width
    bandpass=(1.0, 5.0),
    pws_order=1.0,
    # Event selection for the saved stacks (ac_stacks.npz, used in modelling).
    # Applied per event: passing events contribute their Z AC and (30-90 deg)
    # R AC. snr_Z = vertical SNR (dB) before band-passing: RMS 0-5 s after P
    # over RMS 10 s before P (snr_windows; as RF.snr_definitions["snr"]).
    # Changing stack_rules needs no --overwrite; changing snr_windows does.
    stack_rules={"snr_Z": (5.0, None)},     # 5 dB from 2026-11-24 (was 3 dB)
    snr_windows=((-10.0, 0.0), (0.0, 5.0)),
)
AC_PLOT_YLIM = (0.0, 5.0)
 
# One main AC figure per set (same rule format as RF_QC_SETS)
AC_QC_SETS = {
    "00_all": {},
    "01_snrZ3": {"snr_Z": (3.0, None)},
}
 
# ---------------------------------------------------------------------------
# Ice: radar thickness and velocities
# ---------------------------------------------------------------------------
# Radar ice thickness at each station (m): Network Name, Station,
# radar_ice_thickness. "Network Name" values must match the folder names under
# BASE_PATH. Stations not listed use the station-table "Ice Thickness".
RADAR_CSV = SCRIPT_DIR / "networks" / "radar_ice_thickness_RUTFORD.csv"
# Station table read by the scripts' radar fallback (load_radar_table). The
# publication-figure settings (config_Rutford_figures.py, if present) replace it
# with the full station results table (radar thickness, position, map x/y).
STATION_RESULTS_CSV = RADAR_CSV
VP_ICE = 3841.0           # m/s
VS_ICE = VP_ICE / 1.95    # m/s (as in the original figure)
# Automatic pick of the vertical reflection: most negative stack value within
# this window (s) of the radar-predicted P two-way time
AC_PICK_WINDOW = (-0.2, 0.4)



# ---------------------------------------------------------------------------
# Joint RF + autocorrelation modelling
# ---------------------------------------------------------------------------
from src.modelling import ModelSettings  # noqa: E402

MODEL = ModelSettings(
    vp_relation="mudrock",              # "mudrock" (Castagna + Gardner) or "brocher";
                                        # run both (--vp-relation) to compare
    vs_grid=(0.05, 3.0, 0.05),          # layer Vs, km/s: start, stop, step
    h_grid=(0.0, 500.0, 10.0),          # layer thickness, m: start, stop, step
    ice_vp=VP_ICE, ice_vpvs=1.95, ice_rho=917.0,
    basement=(5200.0, 2800.0, 2700.0),  # Table 1 crystalline basement: Vp, Vs, rho
    gauss=RF.gauss,                     # synthetic RFs filtered like the data
    synth_dt=0.005,                     # PyRaysum sampling (s); resampled to 40 Hz. None = 0.025
    rf_window=(0.0, 3.5),               # RF misfit window (s after P)
    ac_window=(0.0, 4.0),               # AC misfit window (s lag); zero-lag peak is tapered out
    rf_bandwidth="auto",                # synthetic RF bandwidth: "auto" (match observed direct-P
                                        # pulse width), a value in Hz (e.g. 2.0), or None (= gauss)
    p_fit_window=(-0.2, 0.2),           # s; where to look for the direct-P peak ("auto")
    rf_weight=0.5,                      # joint misfit = w*RF + (1-w)*AC
    rf_rules={**_SNR, **_SHAPE},                         # RF selection for the modelled stack (as RF_QC_SETS)
    contour_frac=0.05,                  # uncertainty: models within 5% of the minimum
    bootstrap=True,                    # event-resampling uncertainty (fast once synthetics exist)
    n_bootstrap=500,
    boot_interval=(2.5, 97.5),          # bootstrap percentiles reported (95%)
    uncertainty="contour",              # reported uncertainty: "contour" or "bootstrap"
                                        # (--bootstrap on the command line sets both)
    n_workers=None,                     # None = $SLURM_CPUS_PER_TASK or all CPUs
)
RADAR_THICKNESS_COLUMN = "radar_ice_thickness"   # in STATION_RESULTS_CSV


# ---------------------------------------------------------------------------
# Radial autocorrelation polarity
# ---------------------------------------------------------------------------
from src.polarity import PolaritySettings  # noqa: E402
 
POLARITY = PolaritySettings(
    vs_ice=VS_ICE, vp_ice=VP_ICE,
    window=(-0.1, 0.1),          # s around the expected S two-way time
    n_bootstrap=1000,
    threshold=0.7,               # >= 70% of resamples agree -> positive / negative
    min_z=1.5,                   # pick must exceed 2x its bootstrap std
    min_events=3,
)

# ---------------------------------------------------------------------------
# Reported results
# ---------------------------------------------------------------------------
# Vp(Vs) relation for the reported results (the figures and the tutorial):
# "mudrock" or "brocher". Mudrock is
# the default since 2026-11-17 (previously brocher).
ALL_RESULTS_RELATION = "mudrock"
# ---------------------------------------------------------------------------
# Ice thickness from the vertical autocorrelation (bootstrap pick uncertainty)
# ---------------------------------------------------------------------------
from src.autocorrelation import ACThicknessSettings  # noqa: E402

AC_THICKNESS = ACThicknessSettings(
    vp=VP_ICE,
    dvp=15.0,                    # m/s, Vp uncertainty from active-source seismics (Eq. 2)
    window=AC_PICK_WINDOW,       # s around the radar-predicted P two-way time
    n_bootstrap=1000,
    interval=(2.5, 97.5),
    subsample=True,              # parabolic sub-sample refinement of the pick
    min_events=5,                # fewer events: pick the stack, no bootstrap
    few_event_dt="mean",         # their delta_t: "mean", "median" or "scaled" (1/sqrt(n))
                                 # from the bootstrapped stations; None = leave blank
)

# Vp(Vs) relations modelled by run_rutford.py besides MODEL.vp_relation (both are
# reported in the paper's Table S1)
SUPPLEMENTARY_RELATIONS = ("mudrock", "brocher")

# ---------------------------------------------------------------------------
# Ice thickness product(s)
# ---------------------------------------------------------------------------
# Named products sampled at each station (see src/ice_grids.py for the
# formats: GeoTIFF / netCDF grids, surface - bed, a station-table column or a
# per-station table). Fixed ice mode (here) needs exactly ONE product: it fixes
# the ice thickness in the modelling and centres the final AC pick and the
# polarity windows. Rutford: the radar thickness in RADAR_CSV, else the
# station-table "Ice Thickness". To use a radar grid instead:
#   "radar": {"type": "netcdf", "file": ".../grid.grd", "thickness": "z"}
ICE_GRIDS = {
    "radar": {"type": "table", "file": RADAR_CSV, "column": RADAR_THICKNESS_COLUMN,
              "fallback": {"type": "column", "column": "Ice Thickness"}},
}
# ---------------------------------------------------------------------------
# Figures: switch each kind on/off (missing keys = on; see src/utils.py
# PLOT_DEFAULTS). --no-plots on any script still turns all of its figures off.
# ---------------------------------------------------------------------------
PLOTS = {
    "rf_sets": None,        # None = every RF_QC_SETS entry
    "rf_rank": True,
    "ac_sets": None,        # None = every AC_QC_SETS entry
    "ac_rank": True,
    "ac_distance_comparison": True,
    "model_summary": True,
    "model_misfits": True,
    "model_master": False,       # True: also the continental-style master figure
    "polarity_qc": True,
}

# ---------------------------------------------------------------------------
# Private settings: the paper notebooks' figure settings and some exploratory
# options, in config_Rutford_figures.py, which is not part of the public
# release; the pipeline and the tutorial do not need it.
# ---------------------------------------------------------------------------
_FIGURE_SETTINGS = SCRIPT_DIR / "config_Rutford_figures.py"
if _FIGURE_SETTINGS.exists():
    exec(compile(_FIGURE_SETTINGS.read_text(), str(_FIGURE_SETTINGS), "exec"))

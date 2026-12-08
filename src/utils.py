"""
General helpers shared by the retrieval and processing scripts:
reading/filtering the station table, station paths, and logging.
"""
import logging
import math
import sys
from pathlib import Path

import pandas as pd
from obspy import UTCDateTime

REQUIRED_COLUMNS = [
    "Network Name", "Network Code", "Station",
    "Latitude", "Longitude", "Start", "End",
]

STATION_SUBDIRS = ("EVENTS", "RECEIVER_FUNCTIONS", "AUTOCORRELATIONS")


# ---------------------------------------------------------------------------
# Plot labels
# ---------------------------------------------------------------------------
# Network names as written on figures (the data directories keep the real names).
NETWORK_LABELS = {"BEAMISH2": "BEAMISH"}


def network_label(network):
    """Network name for figure annotations (e.g. BEAMISH2 -> BEAMISH)."""
    return NETWORK_LABELS.get(network, network)


# ---------------------------------------------------------------------------
# Station table
# ---------------------------------------------------------------------------
def read_station_table(csv_file):
    """Read the station CSV, strip whitespace and convert numeric columns."""
    df = pd.read_csv(csv_file, dtype=str, keep_default_na=False)
    df.columns = df.columns.str.strip()

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_file} is missing columns: {missing}")

    for col in df.columns:
        df[col] = df[col].str.strip()

    df["Latitude"] = df["Latitude"].astype(float)
    df["Longitude"] = df["Longitude"].astype(float)
    if "Ice Thickness" in df.columns:
        df["Ice Thickness"] = pd.to_numeric(df["Ice Thickness"], errors="coerce")

    dupes = df.duplicated(subset=["Network Name", "Station"], keep=False)
    if dupes.any():
        logging.getLogger(__name__).warning(
            "Duplicate Network Name/Station rows in station table (they share a "
            "directory):\n%s", df.loc[dupes, ["Network Name", "Station", "Start", "End"]]
        )
    return df


def select_stations(df, networks=None, stations=None):
    """
    Filter the station table.

    networks : list of str or None
        Matched (case-insensitive) against either 'Network Name' or 'Network Code'.
    stations : list of str or None
        Matched (case-insensitive) against 'Station'.
    Both filters are applied together, so --network X --station Y selects
    station Y within network X only.
    """
    log = logging.getLogger(__name__)
    sel = df

    if networks:
        wanted = {n.upper() for n in networks}
        mask = (sel["Network Name"].str.upper().isin(wanted)
                | sel["Network Code"].str.upper().isin(wanted))
        found = set(sel.loc[mask, "Network Name"].str.upper()) | set(
            sel.loc[mask, "Network Code"].str.upper())
        for n in sorted(wanted - found):
            log.warning("Network '%s' not found in station table", n)
        sel = sel[mask]

    if stations:
        wanted = {s.upper() for s in stations}
        mask = sel["Station"].str.upper().isin(wanted)
        for s in sorted(wanted - set(sel.loc[mask, "Station"].str.upper())):
            log.warning("Station '%s' not found (within the selected networks)", s)
        sel = sel[mask]

    return sel.reset_index(drop=True)


def rf_excluded(config, station):
    """Reason the station's receiver function was rejected in manual QC
    (config.RF_EXCLUDE), or None."""
    return getattr(config, "RF_EXCLUDE", {}).get((station["Network Name"], station["Station"]))


def ac_excluded(config, station):
    """Reason the station's autocorrelations were rejected in manual QC
    (config.AC_EXCLUDE), or None."""
    return getattr(config, "AC_EXCLUDE", {}).get((station["Network Name"], station["Station"]))


def model_excluded(config, station):
    """Reason the station is not modelled: its RF or its ACs were rejected in
    manual QC (the joint fit needs both), or None."""
    return rf_excluded(config, station) or ac_excluded(config, station)


def drop_excluded(table, config, check, log=None, what=""):
    """Rows of table (Network Name, Station) for which check(config, row) is None."""
    if not len(table):
        return table
    drop = [check(config, r) is not None for r in table[["Network Name", "Station"]].to_dict(orient="records")]
    if any(drop) and log is not None:
        log.info("Removed from %s (manual QC exclusion): %s", what or "the table",
                 ", ".join(table.loc[drop, "Station"].astype(str)))
    return table[[not d for d in drop]]


def iter_stations(csv_file, base_path, networks=None, stations=None):
    """Yield one dict per selected station, with 'station_path' added."""
    df = select_stations(read_station_table(csv_file), networks, stations)
    for row in df.to_dict(orient="records"):
        row["station_path"] = station_path(base_path, row)
        yield row


# ---------------------------------------------------------------------------
# Paths and times
# ---------------------------------------------------------------------------
def station_path(base_path, station):
    return Path(base_path) / station["Network Name"] / station["Station"]


def ensure_station_dirs(base_path, station):
    """Create network/station directories and return the station path."""
    net_dir = Path(base_path) / station["Network Name"]
    (net_dir / "00_FIGURES").mkdir(parents=True, exist_ok=True)
    sta_dir = net_dir / station["Station"]
    for sub in STATION_SUBDIRS:
        (sta_dir / sub).mkdir(parents=True, exist_ok=True)
    return sta_dir


def parse_time(value, default=None):
    """Convert a CSV date string to UTCDateTime; blank/NaN returns default."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return default
    value = str(value).strip()
    if value == "" or value.upper() in {"NA", "N/A", "NAN", "NONE"}:
        return default
    return UTCDateTime(pd.to_datetime(value).to_pydatetime())


def station_time_span(station):
    """Start/end of the station deployment; open-ended stations run to now."""
    start = parse_time(station["Start"])
    if start is None:
        raise ValueError(f"No start date for {station['Network Name']}/{station['Station']}")
    end = parse_time(station["End"], default=UTCDateTime())
    return start, end


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def setup_logging(log_dir, name, level=logging.INFO):
    """Log to the console and to <log_dir>/<name>_<timestamp>.log."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{name}_{UTCDateTime().strftime('%Y%m%dT%H%M%S')}.log"

    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.handlers.clear()
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)                   # console: INFO and above
    logfile = logging.FileHandler(log_file)
    logfile.setLevel(logging.DEBUG)           # file: also tracebacks
    for handler in (console, logfile):
        handler.setFormatter(fmt)
        root.addHandler(handler)
    for noisy in ("matplotlib", "urllib3", "fiona", "rasterio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    # ObsPy's FDSN client is chatty at INFO
    logging.getLogger("obspy").setLevel(logging.WARNING)
    return log_file


# ---------------------------------------------------------------------------
# Radar ice thickness
# ---------------------------------------------------------------------------
def load_radar_table(path):
    """Station results table indexed by (Network Name, Station), or None."""
    try:
        return pd.read_csv(path).set_index(["Network Name", "Station"])
    except Exception as exc:
        logging.getLogger(__name__).warning("could not read %s (%s)", path, exc)
        return None


def station_ice_thickness(station, radar_table, column="radar_ice_thickness"):
    """Radar ice thickness (m) for a station, falling back to the station table."""
    key = (station["Network Name"], station["Station"])
    if radar_table is not None and key in radar_table.index:
        v = radar_table.loc[key, column]
        v = v.iloc[0] if hasattr(v, "iloc") else v
        if pd.notna(v):
            return float(v)
    v = station.get("Ice Thickness")
    if v is not None and pd.notna(v):
        logging.getLogger(__name__).warning("  %s/%s: no radar thickness; using station-table value",
                                            *key)
        return float(v)
    return None


# ---------------------------------------------------------------------------
# Choosing a configuration file
# ---------------------------------------------------------------------------
def _config_path(flag, env_var, default):
    """
    Config file chosen by `flag <file>` / `flag=<file>` on the command line
    (removed from sys.argv before the script's own arguments are parsed), else
    the environment variable env_var, else `default`; relative paths are taken
    from the main directory if they do not exist from the current one.
    Returns (path, main_dir); path is None if nothing was given and default is None.
    """
    import os

    path = os.environ.get(env_var)
    argv = sys.argv
    for i, a in enumerate(list(argv)):
        if a == flag and i + 1 < len(argv):
            path = argv[i + 1]
            del argv[i:i + 2]
            break
        if a.startswith(flag + "="):
            path = a.split("=", 1)[1]
            del argv[i]
            break
    main_dir = Path(__file__).resolve().parent.parent
    if path is None:
        path = main_dir / default
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = main_dir / path              # relative to the main directory
    return path.resolve(), main_dir


def _exec_config(path, module_name, reload=False):
    """
    Run a config file as module module_name (cached in sys.modules for the same
    file; reload=True re-reads it, e.g. after editing it in a running notebook).
    """
    import importlib.util

    if (not reload and module_name in sys.modules
            and getattr(sys.modules[module_name], "__file__", None) == str(path)):
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    logging.getLogger(__name__).debug("%s: %s", module_name, path)
    return mod


def load_config(default="config.py", reload=False):
    """
    Load the project configuration and register it as the module "config".

    The file is, in order of priority: --config <file> on the command line
    (removed from sys.argv before the script's own arguments are parsed),
    the environment variable RUTFORD_CONFIG, or `default` (config.py) in the
    main directory.

        python scripts/make_models.py --config config_Rutford.py --network RISCRP
        export RUTFORD_CONFIG=config_Rutford.py         (bash, for a whole session)

    reload=True re-reads the file even if it is already loaded (notebook setup
    cells use it, so re-running the cell picks up config edits without a restart).
    """
    path, main_dir = _config_path("--config", "RUTFORD_CONFIG", default)
    if not path.exists():
        found = sorted(p.name for p in main_dir.glob("config*.py"))
        raise FileNotFoundError(
            f"no {path.name} in {main_dir}. Choose a configuration with --config <file>, "
            f"$RUTFORD_CONFIG, or (in a notebook) os.environ['RUTFORD_CONFIG'] = '<file>' "
            f"before load_config(). Found: {', '.join(found) or 'none'}")
    return _exec_config(path, "config", reload=reload)


def check_config_snapshot(live, snapshot, max_lines=40):
    """
    Compare a config in use (`live`, a module or a path) with the frozen copy
    kept beside a publication (`snapshot`, e.g. publications/Rutford/
    config_Rutford_manuscript.py, the config the manuscript was made with).
    Prints whether they match and, if not, a unified diff (at most max_lines
    lines). Only a check: nothing is changed. Returns True when they match.
    """
    import difflib

    live = Path(getattr(live, "__file__", live))
    snapshot = Path(snapshot)
    if not snapshot.exists():
        print(f"NOTE: no config snapshot {snapshot}")
        return False
    a = snapshot.read_text().splitlines()
    b = live.read_text().splitlines()
    if a == b:
        print(f"{live.name} matches the manuscript snapshot {snapshot.name}")
        return True
    diff = list(difflib.unified_diff(a, b, snapshot.name, live.name, lineterm="", n=0))
    print(f"WARNING: {live.name} differs from the manuscript snapshot {snapshot.name} "
          f"({sum(l[:1] in '+-' for l in diff[2:])} changed lines). Figures made now may not "
          f"match the manuscript. If the change is meant for the manuscript, copy "
          f"{live.name} over the snapshot.")
    print("\n".join(diff[:max_lines]) + ("\n..." if len(diff) > max_lines else ""))
    return False


# ---------------------------------------------------------------------------
# Ice thickness used as the reference for picks (radar or joint model)
# ---------------------------------------------------------------------------
def _finite(v):
    try:
        return v is not None and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def expected_ice_thickness(station, config):
    """
    A-priori ice thickness (m) used before any modelling (e.g. "auto" AC
    whitening widths): the mean of the products in config.ICE_GRIDS that
    have a value at the station, else the station-table "Ice Thickness".
    """
    grids = getattr(config, "ICE_GRIDS", None)
    if grids:
        from .ice_grids import sample_ice_grids
        vals = sample_ice_grids(float(station["Latitude"]), float(station["Longitude"]), grids, station=station)
        good = [th for th, _ in vals.values() if _finite(th)]
        if good:
            return float(sum(good) / len(good))
    v = station.get("Ice Thickness")
    return float(v) if _finite(v) else None


def fixed_ice_thickness(station, config):
    """
    Ice thickness (m) for fixed-ice modelling and as the pick reference in
    fixed mode: the single product in config.ICE_GRIDS. Returns (value or
    None, product name). Configs without ICE_GRIDS use the radar table
    (STATION_RESULTS_CSV), falling back to the station table, as before.
    """
    grids = getattr(config, "ICE_GRIDS", None)
    if grids:
        from .ice_grids import check_products, sample_product
        check_products(grids, "fixed")
        name, spec = next(iter(grids.items()))
        th, _ = sample_product(spec, float(station["Latitude"]), float(station["Longitude"]), station)
        return (float(th) if _finite(th) else None), name
    radar = load_radar_table(config.STATION_RESULTS_CSV)
    return station_ice_thickness(station, radar, config.RADAR_THICKNESS_COLUMN), "radar"


def model_relations(config):
    """The Vp(Vs) relations modelled: MODEL.vp_relation, then SUPPLEMENTARY_RELATIONS."""
    return [config.MODEL.vp_relation] + [r for r in getattr(config, "SUPPLEMENTARY_RELATIONS", ())
                                         if r != config.MODEL.vp_relation]


def plot_relation(config, relation=None):
    """
    The relation whose models are used for figures, tables, the AC thickness and the
    polarity: `relation` if given, else config.PLOT_RELATION, else MODEL.vp_relation.
    "best" = per station, the relation that fits better (tables.relation_scores).
    """
    return relation or getattr(config, "PLOT_RELATION", None) or config.MODEL.vp_relation


def load_model_summary(config, relation=None):
    """The study's model_summary_<relation> table indexed by (Network Name, Station), or None
    (relation default plot_relation(config); "best" = the better-fitting relation per station)."""
    from .tables import read_table
    relation = plot_relation(config, relation)
    t = read_table(config, "model_summary", relation=relation)
    if not len(t):
        logging.getLogger(__name__).warning("no model_summary_%s tables for this study yet", relation)
        return None
    return t.set_index(["Network Name", "Station"])


def reference_ice_thickness(station, config, radar_table=None, model_table=None):
    """
    Ice thickness (m) about which the final vertical-AC pick and the radial
    polarity are searched, and its source. config.ICE_REFERENCE:
        None (default) : "model" in free ice mode, otherwise "product"
        "product"      : the single ice-thickness product (fixed mode, e.g.
                         the Rutford radar) - see fixed_ice_thickness
        "model"        : best-fit ice of the free-ice joint model
                         (config.MODEL relation)
    ("radar" is accepted as an old name for "product".)
    Returns (thickness or None, source label).
    """
    source = getattr(config, "ICE_REFERENCE", None)
    if source is None:
        source = "model" if config.MODEL.ice_mode == "free" else "product"
    if source in ("product", "radar"):
        if getattr(config, "ICE_GRIDS", None):
            return fixed_ice_thickness(station, config)
        return station_ice_thickness(station, radar_table, config.RADAR_THICKNESS_COLUMN), "radar"
    if source != "model":
        raise ValueError(f"unknown ICE_REFERENCE {source!r}")
    key = (station["Network Name"], station["Station"])
    if model_table is not None and key in model_table.index:
        row = model_table.loc[key]
        row = row.iloc[0] if isinstance(row, pd.DataFrame) else row
        for col in ("joint_best_ice", "ice_thickness"):
            if col in row and _finite(row[col]):
                rel = row["vp_relation"] if "vp_relation" in row and isinstance(row["vp_relation"], str) \
                    else config.MODEL.vp_relation
                return float(row[col]), f"model ({rel})"
    return None, "model"


def uses_model_reference(config):
    """True if picks are searched about the joint-model ice thickness."""
    source = getattr(config, "ICE_REFERENCE", None)
    return source == "model" or (source is None and config.MODEL.ice_mode == "free")


# ---------------------------------------------------------------------------
# Which figures to draw (config.PLOTS)
# ---------------------------------------------------------------------------
PLOT_DEFAULTS = {
    "rf_sets": None,                  # RF_QC_SETS names to plot; None = all, [] = none
    "rf_rank": True,                  # also the "_rank" (evenly spaced) RF sections
    "rf_snr_comparison": True,        # RF stacks for increasing SNR thresholds (if config.RF_SNR_COMPARISON)
    "ac_sets": None,                  # AC_QC_SETS names to plot; None = all, [] = none
    "ac_rank": True,                  # also the "_rank" AC figures
    "ac_distance_comparison": True,   # stacks per distance range
    "ac_snr_comparison": True,        # AC stacks for increasing SNR thresholds (if config.AC_SNR_COMPARISON)
    "provisional_ice_qc": True,       # make_ice_reference: provisional pick per station
    "model_summary": True,            # make_models: <sta>_model_<relation>.png
    "model_misfits": True,            # make_models: RF-only / AC-only / joint misfits
    "model_master": None,             # make_models: master figure; None = in free ice mode only
    "model_master_style": "classic",  # master figure layout: "classic" (plot_station_master) or "fig4"
                                      # (Figure 4 layout for one station, plot_station_summary)
    "polarity_qc": True,              # make_polarity: QC figure per station
}


def plot_option(config, key):
    """Value of a figure switch: config.PLOTS[key], else the default (everything on)."""
    return {**PLOT_DEFAULTS, **(getattr(config, "PLOTS", None) or {})}[key]


def selected_sets(config, key, sets):
    """The QC sets (dict) chosen by config.PLOTS[key] (None = all)."""
    names = plot_option(config, key)
    if names is None:
        return dict(sets)
    missing = [n for n in names if n not in sets]
    if missing:
        logging.getLogger(__name__).warning("PLOTS[%r]: no QC set(s) %s", key, ", ".join(missing))
    return {n: sets[n] for n in names if n in sets}
"""
Per-network result tables.

Every cross-station table is stored once per network, in
<BASE_PATH>/<network>/00_TABLES/<file>, so studies that share the networks
directory never overwrite each other's tables and concurrent jobs on
different networks never race. A study's table is the union of the tables
of the networks in its station CSV (config.STATION_CSV), restricted to the
stations listed there.

    read_table(config, "polarity")                         # the study's table (notebooks, figures)
    nets = run_networks(stations)                          # scripts: only the networks they ran on
    t = update_table(config, "polarity", rows, nets)       # replace those stations' rows, keep the rest
    write_table(config, "polarity", t, nets)               # back to one file per network

Names (TABLES): "model_summary" (with relation=...), "ac_thickness",
"polarity", "ice_reference", "station_summary".
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["Network Name", "Station"]
TABLE_DIR = "00_TABLES"
TABLES = {
    "model_summary": "model_summary_{relation}.csv",     # make_models.py, per Vp relation
    "ac_thickness": "vertical_ac_thickness.csv",         # make_ac_thickness.py
    "polarity": "radial_polarity.csv",                   # make_polarity.py (+ any manual classifications)
    "ice_reference": "ice_reference.csv",                # make_ice_reference.py + review_ice_picks.py (free ice)
    "station_summary": "station_summary.csv",            # make_deployment_summary.py
}
log = logging.getLogger(__name__)


def _file_name(name, relation=None):
    if name not in TABLES:
        raise KeyError(f"unknown table {name!r}; known: {', '.join(TABLES)}")
    pattern = TABLES[name]
    if "{relation}" in pattern and not relation:
        raise ValueError(f"table {name!r} needs relation=")
    return pattern.format(relation=relation)


def table_path(config, network, name, relation=None):
    """<BASE_PATH>/<network>/00_TABLES/<file> (whether or not it exists)."""
    return Path(config.BASE_PATH) / network / TABLE_DIR / _file_name(name, relation)


def study_stations(config, csv=None):
    """(network, station) pairs in the study's station CSV, as strings, in CSV order."""
    from .utils import read_station_table
    st = read_station_table(csv or config.STATION_CSV)
    return list(zip(st["Network Name"].astype(str), st["Station"].astype(str)))


def study_networks(config, csv=None):
    """Networks in the study's station CSV, in CSV order."""
    return list(dict.fromkeys(n for n, _ in study_stations(config, csv)))


def _read_csv(path, dtype=None):
    return pd.read_csv(path, dtype={"Network Name": str, "Station": str, **(dtype or {})})


def read_table(config, name, relation=None, csv=None, networks=None, all_rows=False, dtype=None,
               reader=None):
    """
    The study's table: the per-network files of the networks in the station CSV
    (or `networks`), concatenated. Rows are restricted to the stations in the CSV
    unless all_rows=True (use that when updating and writing back, so rows of
    stations listed only in another study's CSV are kept). Station and network
    names are read as text. reader(path) replaces pd.read_csv (e.g. a loader that
    fills manual-review columns). Returns an empty DataFrame if no network has
    the table yet.
    """
    if relation == "best":
        if name != "model_summary":
            raise ValueError("relation='best' is only defined for the model_summary table")
        return best_model_summary(config, csv=csv, networks=networks, all_rows=all_rows, dtype=dtype)
    nets = list(networks) if networks is not None else study_networks(config, csv)
    parts = []
    for net in nets:
        f = table_path(config, net, name, relation)
        if f.exists():
            t = reader(f) if reader is not None else _read_csv(f, dtype)
            if len(t):
                t = t.astype({k: str for k in KEYS if k in t})
                parts.append(t)
    if not parts:
        return pd.DataFrame(columns=KEYS)
    out = pd.concat(parts, ignore_index=True)
    if not all_rows:
        keep = set(study_stations(config, csv))
        out = out[[k in keep for k in zip(out["Network Name"], out["Station"])]].reset_index(drop=True)
    return out


def relation_scores(config, relations=None, **kw):
    """
    Per station, how well each Vp(Vs) relation fits: score_<relation>, best_relation (lowest
    score) and misfit_difference (worse minus better score; small = about equally good).
    The score is the joint misfit of the relation's best model, with the RF and AC misfits
    (joint_rf_misfit, joint_ac_misfit) weighted the SAME way for every relation, so the
    relations compare fairly: MODEL.rf_weight, and with MODEL.joint_normalise "min" each
    term divided by its lowest misfit over all relations' grids ("noise": by the stack noise,
    the same for every relation). Stations without the components (results made before
    2026-11-30) use joint_min_misfit. kw: read_table options (csv, networks, all_rows).
    """
    from .utils import model_relations
    relations = list(relations or model_relations(config))
    s = config.MODEL
    tabs = {r: read_table(config, "model_summary", relation=r, **kw) for r in relations}
    tabs = {r: t.drop_duplicates(KEYS).set_index(KEYS) for r, t in tabs.items() if len(t)}
    keys = sorted(set().union(*[set(t.index) for t in tabs.values()])) if tabs else []
    rows = []
    for k in keys:
        have = {r: t.loc[k] for r, t in tabs.items() if k in t.index}
        comp = all(pd.notna(v.get("joint_rf_misfit", np.nan)) and pd.notna(v.get("joint_ac_misfit", np.nan))
                   for v in have.values())
        if comp:
            a = b = 1.0
            if s.joint_normalise == "min":
                a = min(float(v["rf_min_misfit"]) for v in have.values())
                b = min(float(v["ac_min_misfit"]) for v in have.values())
            elif s.joint_normalise == "noise":
                v0 = next(iter(have.values()))
                a, b = float(v0["rf_noise"]), float(v0["ac_noise"])
            radial = bool(getattr(s, "ac_radial_weight", None)) and all(
                pd.notna(v.get("joint_acr_misfit", np.nan)) and float(v.get("ac_radial_weight", 0) or 0) > 0
                for v in have.values())
            if radial:             # radial AC in the joint (ac_radial_weight): scored the same way
                wr = float(s.ac_radial_weight)
                c = min(float(v["acr_min_misfit"]) for v in have.values()) if s.joint_normalise == "min" else 1.0
                w_rf, w_ac, w_r = s.rf_weight * (1 - wr) / a, (1.0 - s.rf_weight) * (1 - wr) / b, wr / c
                sc = {r: (w_rf * float(v["joint_rf_misfit"]) + w_ac * float(v["joint_ac_misfit"])
                          + w_r * float(v["joint_acr_misfit"])) / (w_rf + w_ac + w_r) for r, v in have.items()}
            else:
                w_rf, w_ac = s.rf_weight / a, (1.0 - s.rf_weight) / b
                sc = {r: (w_rf * float(v["joint_rf_misfit"]) + w_ac * float(v["joint_ac_misfit"])) / (w_rf + w_ac)
                      for r, v in have.items()}
        else:
            sc = {r: float(v["joint_min_misfit"]) for r, v in have.items()}
        sc = {r: x for r, x in sc.items() if np.isfinite(x)}
        row = dict(zip(KEYS, k), **{f"score_{r}": sc.get(r, np.nan) for r in relations})
        row["best_relation"] = min(sc, key=sc.get) if sc else np.nan
        row["misfit_difference"] = (max(sc.values()) - min(sc.values())) if len(sc) > 1 else np.nan
        row["score_method"] = "components" if comp else "joint_min_misfit"
        rows.append(row)
    return pd.DataFrame(rows, columns=KEYS + [f"score_{r}" for r in relations]
                        + ["best_relation", "misfit_difference", "score_method"])


def best_model_summary(config, relations=None, **kw):
    """
    model_summary with, per station, the row of its better-fitting relation (relation_scores):
    columns as model_summary_<relation> plus vp_relation, best_relation, misfit_difference
    and score_<relation>. read_table(config, "model_summary", relation="best") returns this.
    """
    from .utils import model_relations
    relations = list(relations or model_relations(config))
    sc = relation_scores(config, relations, **kw)
    if not len(sc):
        return pd.DataFrame(columns=KEYS)
    parts = []
    for r in relations:
        t = read_table(config, "model_summary", relation=r, **kw)
        if not len(t):
            continue
        t = t.drop_duplicates(KEYS).assign(vp_relation=r)
        pick = sc.loc[sc["best_relation"] == r, KEYS]
        parts.append(t.merge(pick, on=KEYS, how="inner"))
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=KEYS)
    return out.merge(sc, on=KEYS, how="left").sort_values(KEYS).reset_index(drop=True)


def station_relation(config, network, station, relation=None):
    """The relation to use for one station: plot_relation(config, relation), with "best"
    resolved to that station's better-fitting relation (MODEL.vp_relation if it has no models)."""
    from .utils import plot_relation
    rel = plot_relation(config, relation)
    if rel != "best":
        return rel
    sc = relation_scores(config, networks=[network], all_rows=True)
    m = sc[(sc["Network Name"] == str(network)) & (sc["Station"] == str(station))]
    if len(m) and isinstance(m["best_relation"].iloc[0], str):
        return m["best_relation"].iloc[0]
    return config.MODEL.vp_relation


def table_exists(config, name, relation=None, csv=None, networks=None):
    """True if any of the study's networks has the table."""
    nets = list(networks) if networks is not None else study_networks(config, csv)
    return any(table_path(config, n, name, relation).exists() for n in nets)


def run_networks(stations):
    """Networks of the stations a script ran on (dicts from iter_stations), in order."""
    return list(dict.fromkeys(str(s["Network Name"]) for s in stations))


def update_table(config, name, new_rows, networks, relation=None, reader=None):
    """
    All rows of the `networks` files, with the rows of `new_rows` replacing those
    with the same (network, station) and the others kept (as the scripts did with
    their single table). Not written: pass the result to write_table with the
    same networks. Only the networks a run touched are read and rewritten, so
    jobs on different networks can run at the same time.
    """
    old = read_table(config, name, relation=relation, networks=networks, all_rows=True, reader=reader)
    new = pd.DataFrame(new_rows)
    if not len(new):
        return old
    new = new.astype({k: str for k in KEYS})
    if len(old):
        old = old[~old.set_index(KEYS).index.isin(new.set_index(KEYS).index)]
        return pd.concat([old, new], ignore_index=True)
    return new


def write_table(config, name, table, networks, relation=None, sort=True):
    """
    Rewrite the `networks` files from `table` (whose rows must all belong to those
    networks). A network left with no rows whose file exists gets a header-only
    file, so removed stations do not come back; no file is created for a network
    that has neither rows nor a file. Returns the paths written.
    """
    table = table.copy()
    if len(table):
        table = table.astype({k: str for k in KEYS})
        extra = set(table["Network Name"]) - set(networks)
        if extra:
            raise ValueError(f"write_table({name!r}): rows for networks not being written: {sorted(extra)}")
    written = []
    for net in dict.fromkeys(networks):
        part = table[table["Network Name"] == net] if len(table) else table
        f = table_path(config, net, name, relation)
        if not len(part) and not f.exists():
            continue
        if sort and len(part):
            part = part.sort_values(KEYS)
        f.parent.mkdir(parents=True, exist_ok=True)
        part.to_csv(f, index=False)
        written.append(f)
    return written


def describe(config, name, relation=None, csv=None):
    """Short text naming where the study's table lives, for log lines."""
    nets = study_networks(config, csv)
    return f"<network>/{TABLE_DIR}/{_file_name(name, relation)} ({len(nets)} networks)"

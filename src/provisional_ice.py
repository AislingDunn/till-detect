"""
Provisional ice thickness from the vertical autocorrelation, used to set the
ice thickness search range of the free-ice (3-parameter) joint model.

Method (per station)
--------------------
1. Vertical ACs that enter the saved stack (AC distance ranges + stack
   rules), phase-weighted stack.
2. Candidate reflections: negative local minima of the stack within
   settings.window (s lag), numbered in time order.
3. Automatic pick: the largest negative candidate (manuscript section 3),
   refined to sub-sample precision with a parabola.
4. Manual review (review_ice_picks.py) can accept the automatic pick, move
   it to another candidate or to a typed time, or reject the station.
5. Provisional thickness Z_AC = Vp t / 2 (settings.vp; manuscript Eq. 2).

The table (<network>/00_TABLES/ice_reference.csv, src/tables.py) also holds the gridded Bedmap3 and
BedMachine thicknesses and uncertainties at the station, so it contains
everything that sets the ice search range.
"""
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .autocorrelation import load_station_acs, phase_weighted_stack, select_acs

log = logging.getLogger(__name__)
KEYS = ["Network Name", "Station"]
MANUAL = ["manual_status", "manual_t", "manual_note", "manual_time"]


@dataclass
class ProvisionalIceSettings:
    window: tuple = (0.4, 3.5)      # s lag searched for the ice-bed reflection
    vp: float = 3870.0              # m/s (manuscript Eq. 2)
    max_candidates: int = 6         # candidates offered for review (largest |amplitude|)
    subsample: bool = True
    min_events: int = 1


def _refine(lag, stack, i):
    if i == 0 or i == len(stack) - 1:
        return float(lag[i])
    y0, y1, y2 = stack[i - 1], stack[i], stack[i + 1]
    d = y0 - 2 * y1 + y2
    return float(lag[i] + (np.clip(0.5 * (y0 - y2) / d, -0.5, 0.5) if d != 0 else 0.0) * (lag[1] - lag[0]))


def candidate_troughs(lag, stack, window, n_max, subsample=True):
    """Negative local minima within window: list of (time, normalised amplitude), in time order."""
    w = np.nonzero((lag >= window[0]) & (lag <= window[1]))[0]
    if len(w) < 3:
        return []
    scale = np.max(np.abs(stack[w])) or 1.0
    idx = [i for i in w[1:-1] if stack[i] < 0 and stack[i] <= stack[i - 1] and stack[i] <= stack[i + 1]]
    idx = sorted(idx, key=lambda i: stack[i])[:n_max]          # strongest first
    out = [((_refine(lag, stack, i) if subsample else float(lag[i])), float(stack[i] / scale)) for i in idx]
    return sorted(out)


def provisional_pick(sta_dir, ac_settings, s):
    """Automatic provisional pick for one station: (row dict, plot data or None)."""
    lag, data, metrics = load_station_acs(sta_dir)
    ids, Z = select_acs(data, metrics, "Z", ac_settings.distance_ranges["Z"], ac_settings.stack_rules)
    row = {"n_Z": len(ids), "auto_t": np.nan, "auto_amp": np.nan, "candidates": "[]"}
    if len(ids) < max(1, s.min_events):
        row["auto_note"] = f"only {len(ids)} vertical ACs"
        return row, None
    stack, _ = phase_weighted_stack(Z, ac_settings.pws_order)
    cands = candidate_troughs(lag, stack, s.window, s.max_candidates, s.subsample)
    if cands:
        t, a = min(cands, key=lambda c: c[1])
        row.update(auto_t=t, auto_amp=a, candidates=json.dumps([[round(c[0], 4), round(c[1], 3)] for c in cands]),
                   auto_note="")
    else:
        row["auto_note"] = "no negative trough in the search window"
    plot = {"lag": lag, "Z": Z, "stack": stack, "baz": metrics.loc[ids, "back_azimuth"].to_numpy(),
            "candidates": cands, "window": s.window}
    return row, plot


# ---------------------------------------------------------------------------
# Table (gridded thicknesses + automatic and manual picks)
# ---------------------------------------------------------------------------
def load_table(path):
    path = Path(path)
    if path.exists():
        t = pd.read_csv(path, dtype={"Network Name": str, "Station": str, "manual_status": str,
                                     "manual_note": str, "manual_time": str})
    else:
        t = pd.DataFrame(columns=KEYS)
    for col in MANUAL:
        if col not in t:
            t[col] = np.nan if col == "manual_t" else ""
    return t.fillna({"manual_status": "", "manual_note": "", "manual_time": ""})


def load_study_table(config, csv=None, all_rows=True):
    """
    The study's ice-reference table (one ice_reference.csv per network,
    src/tables.py) with the manual-review columns; all_rows as polarity.load_study_table.
    """
    from .tables import read_table
    t = read_table(config, "ice_reference", csv=csv, all_rows=all_rows, reader=load_table)
    return t if len(t) else load_table(Path("/nonexistent"))


def update_auto(table, rows):
    """Replace the automatic/gridded columns for the stations in rows, keeping manual columns."""
    new = pd.DataFrame(rows)
    if len(table):
        new = new.merge(table[KEYS + MANUAL], on=KEYS, how="left")
        keep = table[~table.set_index(KEYS).index.isin(new.set_index(KEYS).index)]
        new = pd.concat([keep, new], ignore_index=True)
    return finalise(new).sort_values(KEYS).reset_index(drop=True)


def finalise(table, vp=None):
    """
    final_t: manual time if reviewed, otherwise the automatic pick; NaN if
    rejected. status: "auto", "reviewed", "moved", "rejected" or "no_pick".
    """
    t = table.copy()
    for col in MANUAL:
        if col not in t:
            t[col] = np.nan if col == "manual_t" else ""
    t[["manual_status", "manual_note", "manual_time"]] = (
        t[["manual_status", "manual_note", "manual_time"]].fillna("").astype(str))
    t["manual_t"] = pd.to_numeric(t["manual_t"], errors="coerce")
    st = t["manual_status"]
    final = np.where(st.isin(["accepted", "moved"]) & t["manual_t"].notna(), t["manual_t"], t["auto_t"])
    final = np.where(st == "rejected", np.nan, final)
    t["final_t"] = final
    t["status"] = np.select([st == "rejected", st == "moved", st == "accepted", t["auto_t"].isna()],
                            ["rejected", "moved", "reviewed", "no_pick"], "auto")
    if vp is None and "provisional_vp" in t and t["provisional_vp"].notna().any():
        vp = float(t["provisional_vp"].dropna().iloc[0])
    if vp is not None:
        t["provisional_vp"] = vp
        t["provisional_thickness"] = vp * t["final_t"] / 2.0
    return t


def station_row(table, station):
    """Row of the table for a station as a dict, or None."""
    if table is None or not len(table):
        return None
    m = (table["Network Name"] == station["Network Name"]) & (table["Station"] == station["Station"])
    return table[m].iloc[0].to_dict() if m.any() else None


def grid_values(row, names):
    """dict name -> (thickness, uncertainty) from a table row."""
    out = {}
    for n in names:
        th = row.get(f"{n}_thickness", np.nan) if row else np.nan
        un = row.get(f"{n}_unc", np.nan) if row else np.nan
        out[n] = (float(th) if pd.notna(th) else np.nan, float(un) if pd.notna(un) else np.nan)
    return out

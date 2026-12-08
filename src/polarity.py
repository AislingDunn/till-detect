"""
Radial autocorrelation polarity at the expected ice-bed S two-way time:
automatic bootstrap classification and the polarity table.

Method (per station)
--------------------
1. Radial ACs that enter the saved stack (AC distance ranges + stack rules).
2. Expected S two-way time t_S = 2 H_radar / Vs_ice.
3. Pick: the largest |amplitude| of the phase-weighted stack within
   settings.window of t_S; its sign is the polarity.
4. Bootstrap: resample the events with replacement n_bootstrap times,
   re-stack and re-pick. pos_frac = fraction of resamples whose pick is
   positive; z = |picked amplitude| / bootstrap std of the stack at the pick.
5. Class: "positive" if pos_frac >= threshold, "negative" if
   pos_frac <= 1 - threshold, provided z >= min_z and n >= min_events;
   otherwise "undeterminable".
"""
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .autocorrelation import load_station_acs, phase_weighted_stack, select_acs

log = logging.getLogger(__name__)

CLASSES = ("positive", "negative", "undeterminable")


@dataclass
class PolaritySettings:
    vs_ice: float = 3841.0 / 1.95     # m/s
    vp_ice: float = 3841.0            # m/s (for the vertical reference)
    window: tuple = (-0.2, 0.2)       # s around the expected S two-way time
    n_bootstrap: int = 1000
    threshold: float = 0.9            # fraction of resamples agreeing on the sign
    min_z: float = 2.0                # |pick| / bootstrap std at the pick
    min_events: int = 5
    seed: int = 42


def _pick(lag, stack, t_exp, window):
    w = (lag >= t_exp + window[0]) & (lag <= t_exp + window[1])
    if not w.any():
        return np.nan, np.nan
    i = np.argmax(np.abs(stack[w]))
    return float(lag[w][i]), float(stack[w][i])


def classify_radial(lag, R, t_s, s, pws_order=1.0, n_bootstrap=None, seed=None):
    """
    Bootstrap polarity classification of a set of radial ACs (n_events x n_lags)
    at the expected S two-way time t_s (method in the module docstring).
    Returns a dict with class, reason, pick_t, pick_amp, pos_frac, z, stack,
    scale, boots, picks. n_bootstrap / seed override the settings.
    """
    n_boot = s.n_bootstrap if n_bootstrap is None else n_bootstrap
    stack, _ = phase_weighted_stack(R, pws_order)
    scale = np.max(np.abs(stack[(lag >= t_s - 1.5) & (lag <= t_s + 1.5)]))
    t_pick, a_pick = _pick(lag, stack, t_s, s.window)

    rng = np.random.default_rng(s.seed if seed is None else seed)
    boots = np.empty((n_boot, len(lag)))
    picks = np.empty((n_boot, 2))
    for b in range(n_boot):
        bs, _ = phase_weighted_stack(R[rng.integers(0, len(R), len(R))], pws_order)
        boots[b] = bs
        picks[b] = _pick(lag, bs, t_s, s.window)
    pos_frac = float(np.mean(picks[:, 1] > 0))
    i_pick = np.argmin(np.abs(lag - t_pick))
    z = abs(a_pick) / max(boots[:, i_pick].std(), 1e-20)

    if len(R) < s.min_events:
        cls, reason = "undeterminable", f"only {len(R)} radial ACs"
    elif z < s.min_z:
        cls, reason = "undeterminable", f"weak pick (z = {z:.1f} < {s.min_z:g})"
    elif pos_frac >= s.threshold:
        cls, reason = "positive", f"{100 * pos_frac:.0f}% of resamples positive"
    elif pos_frac <= 1 - s.threshold:
        cls, reason = "negative", f"{100 * (1 - pos_frac):.0f}% of resamples negative"
    else:
        cls, reason = "undeterminable", f"sign unstable ({100 * pos_frac:.0f}% positive)"
    return {"class": cls, "reason": reason, "pick_t": t_pick, "pick_amp": a_pick, "pos_frac": pos_frac,
            "z": float(z), "stack": stack, "scale": scale, "boots": boots, "picks": picks}


def classify_station(sta_dir, ice_thickness, ac_settings, s):
    """
    Bootstrap polarity classification for one station. Returns (row dict,
    plot data dict); plot data is None if there are too few radial ACs.
    """
    lag, data, metrics = load_station_acs(sta_dir)
    ids_r, R = select_acs(data, metrics, "R", ac_settings.distance_ranges["R"], ac_settings.stack_rules)
    ids_z, Z = select_acs(data, metrics, "Z", ac_settings.distance_ranges["Z"], ac_settings.stack_rules)
    t_s = 2.0 * ice_thickness / s.vs_ice
    t_p = 2.0 * ice_thickness / s.vp_ice
    row = {"n_R": len(ids_r), "n_Z": len(ids_z), "ice_thickness": ice_thickness,
           "t_expected_S": t_s, "pick_t": np.nan, "pick_dt": np.nan, "pick_amp": np.nan,
           "pos_frac": np.nan, "boot_t_std": np.nan, "z": np.nan, "auto_class": "undeterminable"}
    if len(ids_r) < s.min_events:
        row["auto_reason"] = f"only {len(ids_r)} radial ACs"
        return row, None

    c = classify_radial(lag, R, t_s, s, ac_settings.pws_order)
    stack, scale, t_pick, a_pick, pos_frac, z = (c[k] for k in ("stack", "scale", "pick_t", "pick_amp",
                                                                 "pos_frac", "z"))
    cls, reason, boots, picks = c["class"], c["reason"], c["boots"], c["picks"]
    row.update(pick_t=t_pick, pick_dt=t_pick - t_s, pick_amp=a_pick / scale, pos_frac=pos_frac,
               boot_t_std=float(np.std(picks[:, 0])), z=float(z), auto_class=cls, auto_reason=reason)

    stack_z = phase_weighted_stack(Z, ac_settings.pws_order)[0] if len(ids_z) else None
    plot = {"lag": lag, "R": R, "stack": stack, "boot_lo": np.percentile(boots, 5, axis=0),
            "boot_hi": np.percentile(boots, 95, axis=0), "scale": scale, "t_s": t_s, "t_p": t_p,
            "stack_z": stack_z, "baz": metrics.loc[ids_r, "back_azimuth"].to_numpy(),
            "window": s.window}
    return row, plot


# ---------------------------------------------------------------------------
# Results table (automatic + manual)
# ---------------------------------------------------------------------------
KEYS = ["Network Name", "Station"]


def load_table(path):
    path = Path(path)
    if path.exists():
        t = pd.read_csv(path, dtype={"Network Name": str, "Station": str, "manual_class": str, "manual_note": str})
        for col in ("manual_class", "manual_note", "manual_time"):
            if col not in t:
                t[col] = ""
        return t.fillna({"manual_class": "", "manual_note": "", "manual_time": ""})
    return pd.DataFrame(columns=KEYS + ["auto_class", "manual_class", "manual_note", "manual_time"])


def load_study_table(config, csv=None, all_rows=True):
    """
    The study's polarity table (one radial_polarity.csv per network, src/tables.py)
    with the manual-review columns. all_rows=True (for updating and writing back):
    every row of the study's networks, not only the stations in its CSV.
    """
    from .tables import read_table
    t = read_table(config, "polarity", csv=csv, all_rows=all_rows, reader=load_table)
    return t if len(t) else load_table(Path("/nonexistent"))


def update_auto(table, rows):
    """Replace automatic columns for the stations in rows, keeping manual columns."""
    new = pd.DataFrame(rows)
    manual = table[KEYS + ["manual_class", "manual_note", "manual_time"]] if len(table) else None
    keep = table[~table.set_index(KEYS).index.isin(new.set_index(KEYS).index)] if len(table) else table
    if manual is not None:
        new = new.merge(manual, on=KEYS, how="left")
    out = pd.concat([keep, new], ignore_index=True)
    return finalise(out).sort_values(KEYS).reset_index(drop=True)


def finalise(table):
    """final_class = manual_class where given, otherwise auto_class."""
    for col in ("manual_class", "manual_note", "manual_time"):
        if col not in table:
            table[col] = ""
        table[col] = table[col].fillna("").astype(str)
    table["final_class"] = np.where(table["manual_class"] != "", table["manual_class"], table["auto_class"])
    table["manual_changed"] = (table["manual_class"] != "") & (table["manual_class"] != table["auto_class"])
    return table

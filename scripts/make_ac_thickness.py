#!/usr/bin/env python
"""
Vertical-autocorrelation ice thickness with bootstrap pick uncertainty
(manuscript Eq. 2), written per network to <network>/00_TABLES/
vertical_ac_thickness.csv (src/tables.py). The notebooks read it.

The pick is searched about the two-way time of a reference ice thickness:
fixed ice mode - the single product in config.ICE_GRIDS (Rutford: radar);
free ice mode  - the best-fit ice thickness of the joint model (run
make_models.py first), with differences to every product in ICE_GRIDS.
(config.ICE_REFERENCE = "product" or "model" overrides this.)

Examples
--------
    python scripts/make_ac_thickness.py
    python scripts/make_ac_thickness.py --network RISCRP
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # main directory: config.py, src/
import argparse
import logging

import pandas as pd

import numpy as np

from src.autocorrelation import fill_few_event_uncertainty, pick_ice_thickness
from src.tables import read_table, run_networks, update_table, write_table
from src.ice_grids import sample_ice_grids
from src.utils import (ac_excluded, drop_excluded, iter_stations, load_config, load_model_summary, load_radar_table,
                       reference_ice_thickness, setup_logging, uses_model_reference)

config = load_config()

KEYS = ["Network Name", "Station"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--network", nargs="+", default=None)
    p.add_argument("--station", nargs="+", default=None)
    p.add_argument("--csv", default=str(config.STATION_CSV))
    args = p.parse_args()

    setup_logging(config.LOG_DIR, "make_ac_thickness")
    log = logging.getLogger("make_ac_thickness")
    model_ref = uses_model_reference(config)
    products = getattr(config, "ICE_GRIDS", None) or {}
    radar = None if (model_ref or products) else load_radar_table(config.STATION_RESULTS_CSV)
    models = load_model_summary(config) if model_ref else None
    rows = []
    stations = list(iter_stations(args.csv, config.BASE_PATH, networks=args.network, stations=args.station))
    nets = run_networks(stations)
    for s in stations:
        if not (s["station_path"] / "AUTOCORRELATIONS" / "ac_data.npz").exists():
            continue
        if ac_excluded(config, s):
            log.info("%s/%s: ACs excluded in manual QC (AC_EXCLUDE: %s); no pick", s["Network Name"],
                     s["Station"], ac_excluded(config, s))
            continue
        ice, source = reference_ice_thickness(s, config, radar, models)
        if ice is None:
            log.warning("%s/%s: no %s ice thickness; skipped", s["Network Name"], s["Station"], source)
            continue
        try:
            r = pick_ice_thickness(s["station_path"], ice, config.AC, config.AC_THICKNESS)
        except Exception:
            log.exception("%s/%s failed", s["Network Name"], s["Station"])
            continue
        if model_ref:
            r["t_reference"] = r.pop("t_radar")
            r["thickness_diff_model"] = r.pop("thickness_diff")
            row = {"Network Name": s["Network Name"], "Station": s["Station"],
                   "reference_ice_thickness": ice, "reference_source": source, **r}
            for name, (th, _) in sample_ice_grids(float(s["Latitude"]), float(s["Longitude"]),
                                                  products, station=s).items():
                row[f"{name}_thickness"] = th
                row[f"thickness_diff_{name}"] = r["ac_thickness"] - th
            r["thickness_diff"] = r["thickness_diff_model"]          # for the log line
            rows.append(row)
        else:
            # fixed ice (Rutford): column names as before, whatever the product
            rows.append({"Network Name": s["Network Name"], "Station": s["Station"],
                         "radar_ice_thickness": ice, **r})
        log.info("%-10s %-8s n=%3d  Z_AC = %6.0f ± %3.0f m (dt %.3f s)  diff %+5.0f m %s",
                 s["Network Name"], s["Station"], r["n_Z"], r["ac_thickness"], r["ac_thickness_unc"],
                 r["pick_t_std"], r["thickness_diff"], r.get("pick_note", ""))

    # Per-network tables: only the networks of this run are rewritten (stations not
    # in this run kept). The few-event uncertainty uses every bootstrapped station
    # of the study, as when this was one table (readers apply it again: load_ac_thickness).
    new = update_table(config, "ac_thickness", rows, nets)
    if not len(new):
        log.info("No stations picked in this run; no table written")
        return
    new = drop_excluded(new, config, ac_excluded, log, "the AC thickness table")      # AC_EXCLUDE
    others = read_table(config, "ac_thickness", csv=args.csv)
    others = others[~others["Network Name"].isin(nets)] if len(others) else others
    both = fill_few_event_uncertainty(pd.concat([new, others], ignore_index=True), config.AC_THICKNESS)
    new = both[both["Network Name"].isin(nets)]
    out = write_table(config, "ac_thickness", new, nets)
    filled = new["dt_source"].str.len().gt(0) & (new["dt_source"] != "bootstrap")
    if filled.any():
        log.info("%d station(s) with < %d events: delta_t = %.3f s (%s)", int(filled.sum()),
                 config.AC_THICKNESS.min_events, new.loc[filled, "pick_t_std"].median(),
                 new.loc[filled, "dt_source"].iloc[0])
    log.info("Tables: %s (%d stations); median dt = %.3f s, median uncertainty = %.0f m",
             ", ".join(str(f) for f in out), len(new), new["pick_t_std"].median(), new["ac_thickness_unc"].median())


if __name__ == "__main__":
    main()

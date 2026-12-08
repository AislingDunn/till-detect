#!/usr/bin/env python
"""
Automatic radial-autocorrelation polarity classification (bootstrap) with a
QC figure per station (<network>/00_FIGURES/POLARITY/<station>.png). Results go
to <network>/00_TABLES/radial_polarity.csv (src/tables.py); any manual
classifications in that table are kept when this is re-run.

The expected S two-way time uses the fixed ice-thickness product (Rutford:
radar) or, in free ice mode, the best-fit ice thickness of the joint model.

Examples
--------
    python scripts/make_polarity.py                    # all stations with ACs
    python scripts/make_polarity.py --network RISCRP
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # main directory: config.py, src/
import argparse
import logging

import matplotlib
matplotlib.use("Agg")

from src.plotting import plot_polarity_qc
from src.polarity import classify_station, load_table, update_auto
from src.tables import run_networks, update_table, write_table
from src.utils import (ac_excluded, drop_excluded, iter_stations, load_config, load_model_summary, load_radar_table,
                       plot_option, reference_ice_thickness, setup_logging,
                       uses_model_reference)

config = load_config()

# The free-ice "master" station figure (src/station_figures.py) is an optional
# module, not included in every copy of this code; without it the figure is skipped.
import importlib.util  # noqa: E402
MASTER_FIGURE_AVAILABLE = importlib.util.find_spec("src.station_figures") is not None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--network", nargs="+", default=None)
    p.add_argument("--station", nargs="+", default=None)
    p.add_argument("--csv", default=str(config.STATION_CSV))
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args()

    setup_logging(config.LOG_DIR, "make_polarity")
    log = logging.getLogger("make_polarity")
    model_ref = uses_model_reference(config)
    radar = None if model_ref else load_radar_table(config.STATION_RESULTS_CSV)
    models = load_model_summary(config) if model_ref else None
    stations = list(iter_stations(args.csv, config.BASE_PATH, networks=args.network, stations=args.station))
    nets = run_networks(stations)            # only these networks' tables are read and rewritten
    table = update_table(config, "polarity", [], nets, reader=load_table)       # with the manual reviews
    previous = table.set_index(["Network Name", "Station"])
    master = plot_option(config, "model_master")          # as make_models.py: on by default in free ice mode
    master_figures = MASTER_FIGURE_AVAILABLE and (master or (master is None and (
        config.MODEL.ice_mode == "free" or getattr(config, "MASTER_FIGURE", False))))
    rows = []
    for s in stations:
        if not (s["station_path"] / "AUTOCORRELATIONS" / "ac_data.npz").exists():
            continue
        if ac_excluded(config, s):
            log.info("%s/%s: ACs excluded in manual QC (AC_EXCLUDE: %s); not classified", s["Network Name"],
                     s["Station"], ac_excluded(config, s))
            continue
        ice, source = reference_ice_thickness(s, config, radar, models)
        if ice is None:
            log.warning("%s/%s: no %s ice thickness; skipped", s["Network Name"], s["Station"], source)
            continue
        try:
            row, plot = classify_station(s["station_path"], ice, config.AC, config.POLARITY)
        except Exception:
            log.exception("%s/%s failed", s["Network Name"], s["Station"])
            continue
        row = {"Network Name": s["Network Name"], "Station": s["Station"], **row}
        if model_ref:
            row["reference_source"] = source
        rows.append(row)
        log.info("%-10s %-8s n_R=%3d  %-15s %s", s["Network Name"], s["Station"], row["n_R"],
                 row["auto_class"], row.get("auto_reason", ""))
        if not args.no_plots and plot_option(config, "polarity_qc"):
            key = (str(s["Network Name"]), str(s["Station"]))
            manual = previous.loc[key, "manual_class"] if key in previous.index else ""
            plot_polarity_qc({**row, "manual_class": manual, "final_class": manual or row["auto_class"]}, plot, s,
                             config.BASE_PATH / s["Network Name"] / "00_FIGURES" / "POLARITY" / f"{s['Station']}.png",
                             config.POLARITY)
        if not args.no_plots and model_ref and master_figures:
            # the station's joint-model master figure, now with the polarity just assigned
            key = (str(s["Network Name"]), str(s["Station"]))
            manual = previous.loc[key, "manual_class"] if key in previous.index else ""
            try:
                from src.station_figures import replot_station_master   # optional module
                replot_station_master(config, s, polarity={"class": manual or row["auto_class"], "manual": bool(manual),
                                                           "pick_t": row.get("pick_t"), "pos_frac": row.get("pos_frac")})
            except Exception:
                log.exception("%s/%s: master figure not redrawn", s["Network Name"], s["Station"])

    if not rows and not len(table):
        log.info("No stations classified in this run; no table written")
        return
    table = update_auto(table, rows) if rows else table
    table = drop_excluded(table, config, ac_excluded, log, "the polarity table")   # AC_EXCLUDE
    out = write_table(config, "polarity", table, nets)
    log.info("Tables: %s", ", ".join(str(f) for f in out))
    log.info("Automatic classes:\n%s", table["auto_class"].value_counts().to_string())


if __name__ == "__main__":
    main()

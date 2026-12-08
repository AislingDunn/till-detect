#!/usr/bin/env python
"""
Calculate and save receiver functions (with per-RF quality metrics) for
every downloaded event in the RF distance range. No events are rejected
here; use src.receiver_functions.qc_mask when stacking.

Examples
--------
    python scripts/make_rfs.py                                  # all stations
    python scripts/make_rfs.py --network BEAMISH
    python scripts/make_rfs.py --network BEAMISH --station BMSA1 --overwrite

After calculation (or straight away, if RFs already exist and --overwrite
is not given) one figure per QC set in config.RF_QC_SETS is written to
NETWORKS/<network>/00_FIGURES/RECEIVER_FUNCTIONS/.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # main directory: config.py, src/
import argparse
import logging

import matplotlib
matplotlib.use("Agg")  # no display needed
import pandas as pd
from obspy import UTCDateTime

from src.utils import load_config

config = load_config()
from src.plotting import plot_station_rf_sets, plot_station_snr_comparisons
from src.receiver_functions import process_station_rfs
from src.utils import iter_stations, plot_option, selected_sets, setup_logging


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--network", nargs="+", default=None)
    p.add_argument("--station", nargs="+", default=None)
    p.add_argument("--csv", default=str(config.STATION_CSV))
    p.add_argument("--overwrite", action="store_true", help="Recalculate existing RFs.")
    p.add_argument("--no-plots", action="store_true", help="Skip the figures.")
    p.add_argument("--debug", action="store_true",
                   help="Stop at the first failed event and show the full traceback.")
    return p.parse_args()


def main():
    args = parse_args()
    log_file = setup_logging(config.LOG_DIR, "make_rfs")
    log = logging.getLogger("make_rfs")
    log.info("Logging to %s", log_file)

    stations = list(iter_stations(args.csv, config.BASE_PATH,
                                  networks=args.network, stations=args.station))
    summaries = []
    for n, s in enumerate(stations, 1):
        sta_dir = s["station_path"]
        log.info("[%d/%d] %s/%s", n, len(stations), s["Network Name"], s["Station"])
        if not (sta_dir / "events.csv").exists():
            log.info("  no events.csv (run get_events.py first); skipping")
            continue
        try:
            m = process_station_rfs(sta_dir, config.RF, config.PREPROCESS,
                                    overwrite=args.overwrite, debug=args.debug)
            n_ok = int((m.get("rf_status") == "ok").sum()) if len(m) else 0
            if n_ok and not args.no_plots:
                fig_dir = config.BASE_PATH / s["Network Name"] / "00_FIGURES" / "RECEIVER_FUNCTIONS"
                sets = selected_sets(config, "rf_sets", config.RF_QC_SETS)
                if sets:
                    plot_station_rf_sets(sta_dir, s, sets, fig_dir, xlim=config.RF_PLOT_XLIM,
                                         y_modes=("baz", "rank") if plot_option(config, "rf_rank") else ("baz",))
                if plot_option(config, "rf_snr_comparison") and getattr(config, "RF_SNR_COMPARISON", None):
                    plot_station_snr_comparisons(sta_dir, s, fig_dir, xlim=config.RF_PLOT_XLIM,
                                                 **config.RF_SNR_COMPARISON)
            summaries.append({"network": s["Network Name"], "station": s["Station"],
                              "n_candidate": len(m), "n_rf": n_ok})
        except Exception:
            if args.debug:
                raise
            log.exception("Failed on %s/%s", s["Network Name"], s["Station"])
            summaries.append({"network": s["Network Name"], "station": s["Station"],
                              "n_candidate": 0, "n_rf": 0, "error": True})

    out = config.LOG_DIR / f"rf_summary_{UTCDateTime().strftime('%Y%m%dT%H%M%S')}.csv"
    pd.DataFrame(summaries).to_csv(out, index=False)
    log.info("Summary written to %s", out)


if __name__ == "__main__":
    main()

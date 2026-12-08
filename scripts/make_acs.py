#!/usr/bin/env python
"""
Calculate and save P-wave coda autocorrelations with per-event SNR, then
plot every autocorrelation by back azimuth next to its phase-weighted stack
(vertical: 30-90 and 120-180 deg; radial: 30-90 deg), plus a comparison of
stacks for each distance range separately and combined.

If autocorrelations already exist and --overwrite is not given, the script
goes straight to plotting. Figures are written to
NETWORKS/<network>/00_FIGURES/AUTOCORRELATIONS/.

Examples
--------
    python scripts/make_acs.py --network BEAMISH2 --station BMSA1
    python scripts/make_acs.py --network RISCRP --overwrite
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # main directory: config.py, src/
import argparse
import logging

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from obspy import UTCDateTime

from src.autocorrelation import process_station_acs, resolve_whitening, save_station_stacks
from src.plotting import plot_ac_range_comparison, plot_ac_snr_thresholds, plot_station_acs
from src.utils import (expected_ice_thickness, iter_stations, load_config, plot_option,
                       selected_sets, setup_logging)


config = load_config()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--network", nargs="+", default=None)
    p.add_argument("--station", nargs="+", default=None)
    p.add_argument("--csv", default=str(config.STATION_CSV))
    p.add_argument("--overwrite", action="store_true", help="Recalculate existing ACs.")
    p.add_argument("--no-plots", action="store_true", help="Skip the figures.")
    p.add_argument("--debug", action="store_true",
                   help="Stop at the first failed event and show the full traceback.")
    return p.parse_args()


def main():
    args = parse_args()
    log_file = setup_logging(config.LOG_DIR, "make_acs")
    log = logging.getLogger("make_acs")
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
            ac_settings = config.AC
            if any(v == "auto" for v in config.AC.whitening_width.values()):
                ice = expected_ice_thickness(s, config)
                ac_settings = resolve_whitening(config.AC, ice)
                log.info("  whitening widths %s Hz (expected ice %.0f m)", ac_settings.whitening_width, ice)
            m = process_station_acs(sta_dir, ac_settings, config.PREPROCESS,
                                    overwrite=args.overwrite, debug=args.debug)
            ok = m[m["ac_status"] == "ok"] if len(m) else m
            n_z = int(ok["use_Z"].sum()) if len(ok) else 0
            n_r = int(ok["use_R"].sum()) if len(ok) else 0
            if not (n_z or n_r):
                continue
            # (re)write stacks with the current selection rules - no recalculation
            save_station_stacks(sta_dir, config.AC)
            st = np.load(sta_dir / "AUTOCORRELATIONS" / "ac_stacks.npz")
            summaries.append({"network": s["Network Name"], "station": s["Station"],
                              "n_candidate": len(m), "n_Z_available": n_z, "n_R_available": n_r,
                              "n_Z_stacked": int(st["n_Z"]), "n_R_stacked": int(st["n_R"])})
            if not args.no_plots:
                fig_dir = config.BASE_PATH / s["Network Name"] / "00_FIGURES" / "AUTOCORRELATIONS"
                y_modes = ("baz", "rank") if plot_option(config, "ac_rank") else ("baz",)
                for name, rules in selected_sets(config, "ac_sets", config.AC_QC_SETS).items():
                    plot_station_acs(sta_dir, s, fig_dir, config.AC, rules=rules, set_name=name,
                                     ylim=config.AC_PLOT_YLIM, y_modes=y_modes)
                if plot_option(config, "ac_distance_comparison"):
                    plot_ac_range_comparison(sta_dir, s, fig_dir, config.AC, rules=config.AC.stack_rules,
                                             ylim=config.AC_PLOT_YLIM)
                if plot_option(config, "ac_snr_comparison") and getattr(config, "AC_SNR_COMPARISON", None):
                    for col in config.AC_SNR_COMPARISON["snr_columns"]:
                        plot_ac_snr_thresholds(sta_dir, s, fig_dir, config.AC, snr_column=col,
                                               thresholds=config.AC_SNR_COMPARISON["thresholds"],
                                               ylim=config.AC_PLOT_YLIM)
        except Exception:
            if args.debug:
                raise
            log.exception("Failed on %s/%s", s["Network Name"], s["Station"])
            summaries.append({"network": s["Network Name"], "station": s["Station"], "error": True})

    out = config.LOG_DIR / f"ac_summary_{UTCDateTime().strftime('%Y%m%dT%H%M%S')}.csv"
    pd.DataFrame(summaries).to_csv(out, index=False)
    log.info("Summary written to %s", out)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
Retrieve event catalogues, station metadata and raw event waveforms.

Examples
--------
    python scripts/get_events.py                              # every station in the CSV
    python scripts/get_events.py --network BEAMISH            # one network (name or FDSN code)
    python scripts/get_events.py --network 9B 5B              # several networks
    python scripts/get_events.py --network BEAMISH --station BMSA1
    python scripts/get_events.py --station R0035 R5020        # stations, any network
    python scripts/get_events.py --network GRIST --dry-run    # list what would run
    python scripts/get_events.py --catalog-only               # catalogues + events.csv only

Re-running is safe: existing files are reused. Use --retry-failed to retry
events previously recorded as no_data/no_channels, or --overwrite to
re-fetch everything.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # main directory: config.py, src/
import argparse
import logging

import pandas as pd
from obspy import UTCDateTime

from src.utils import load_config

config = load_config()
from src.retrieval import retrieve_station
from src.utils import ensure_station_dirs, iter_stations, setup_logging


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--network", nargs="+", default=None,
                   help="Network name(s) or FDSN code(s). Default: all.")
    p.add_argument("--station", nargs="+", default=None,
                   help="Station code(s). Default: all in the selected networks.")
    p.add_argument("--csv", default=str(config.STATION_CSV), help="Station table.")
    p.add_argument("--overwrite", action="store_true",
                   help="Re-fetch catalogue, StationXML and waveforms.")
    p.add_argument("--retry-failed", action="store_true",
                   help="Retry events recorded as no_data/no_channels.")
    p.add_argument("--catalog-only", action="store_true",
                   help="Fetch catalogues and write events.csv; no waveforms.")
    p.add_argument("--dry-run", action="store_true",
                   help="List the selected stations and exit.")
    return p.parse_args()


def main():
    args = parse_args()
    log_file = setup_logging(config.LOG_DIR, "get_events")
    log = logging.getLogger("get_events")
    log.info("Logging to %s", log_file)

    stations = list(iter_stations(args.csv, config.BASE_PATH,
                                  networks=args.network, stations=args.station))

    # Ice-thickness filter. ICE_SELECTION = "table" (default): station-table
    # "Ice Thickness"; "grids": keep stations on more than MIN_ICE_THICKNESS of
    # ice within uncertainty in any product in config.ICE_GRIDS (Bedmap3 /
    # BedMachine), as in the continental study.
    if config.MIN_ICE_THICKNESS is not None:
        mode = getattr(config, "ICE_SELECTION", "table")
        keep = []
        for s in stations:
            if mode == "grids":
                from src.ice_grids import sample_ice_grids
                vals = sample_ice_grids(float(s["Latitude"]), float(s["Longitude"]), config.ICE_GRIDS, station=s)
                best = [th + (unc if pd.notna(unc) else 0.0) for th, unc in vals.values() if pd.notna(th)]
                ice = max(best) if best else float("nan")
                desc = ", ".join(f"{k} {v[0]:.0f}±{v[1]:.0f}" for k, v in vals.items())
            else:
                ice = s.get("Ice Thickness", float("nan"))
                desc = f"{ice}"
            if pd.notna(ice) and ice > config.MIN_ICE_THICKNESS:
                keep.append(s)
            else:
                log.info("Skipping %s/%s: ice thickness %s", s["Network Name"], s["Station"], desc)
        stations = keep

    log.info("%d station(s) selected", len(stations))
    if args.dry_run:
        for s in stations:
            print(f"{s['Network Name']:>12} {s['Network Code']:>4} {s['Station']:>8} "
                  f"{s['Start']} -> {s['End'] or 'open'}")
        return

    summaries = []
    for n, s in enumerate(stations, 1):
        log.info("[%d/%d] %s/%s", n, len(stations), s["Network Name"], s["Station"])
        try:
            sta_dir = ensure_station_dirs(config.BASE_PATH, s)
            summaries.append(retrieve_station(
                s, sta_dir, config.RETRIEVAL,
                overwrite=args.overwrite,
                catalog_only=args.catalog_only,
                retry_failed=args.retry_failed,
            ))
        except Exception:
            log.exception("Failed on %s/%s", s["Network Name"], s["Station"])
            summaries.append({"network": s["Network Name"], "station": s["Station"],
                              "status": "exception"})

    out = config.LOG_DIR / f"retrieval_summary_{UTCDateTime().strftime('%Y%m%dT%H%M%S')}.csv"
    pd.DataFrame(summaries).fillna(0).to_csv(out, index=False)
    log.info("Summary written to %s", out)


if __name__ == "__main__":
    main()

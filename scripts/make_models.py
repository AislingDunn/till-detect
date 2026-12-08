#!/usr/bin/env python
"""
Joint RF + vertical autocorrelation modelling of the subglacial layer, then
summary figures for each station.

For each station: a library of synthetics is computed (cached), misfit grids
(RF-only, AC-only, joint) and uncertainties are saved to
<station>/MODELLING/results_<relation>.npz, and figures are written to
NETWORKS/<network>/00_FIGURES/MODELLING/. If results already exist the
script goes straight to the figures.

config.MODEL.ice_mode chooses the model:
    "fixed" : ice thickness from the radar table (Rutford; Vs x H grid)
    "free"  : ice thickness is a third parameter; its search range comes from
              the ice reference tables (make_ice_reference.py: Bedmap3,
              BedMachine and the provisional AC pick). Stations whose
              provisional pick was rejected in review_ice_picks.py are skipped.
              A master figure per station is also written.

Examples
--------
    python scripts/make_models.py --station R0035 R5020
    python scripts/make_models.py --network RISCRP --vp-relation brocher
    python scripts/make_models.py --refit          # new misfit/bootstrap settings, same synthetics
    python scripts/make_models.py --overwrite      # recompute synthetics too
    python scripts/make_models.py --refit --bootstrap   # bootstrap uncertainty, reusing synthetics
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # main directory: config.py, src/
import argparse
import dataclasses
import logging

import matplotlib
matplotlib.use("Agg")
import pandas as pd

from src.modelling import ice_search_range, load_results, model_station, slice_at_best_ice
from src.plotting import load_polarity_table, plot_misfit_components, plot_station_model, station_polarity
from src.provisional_ice import grid_values, load_study_table as load_ice_reference, station_row
from src.tables import describe, run_networks, update_table, write_table
from src.ice_grids import check_products
from src.utils import (ac_excluded, drop_excluded, fixed_ice_thickness, iter_stations, load_config, model_excluded,
                       plot_option, setup_logging)

config = load_config()

# The free-ice "master" station figure (src/station_figures.py) is an optional
# module, not included in every copy of this code; without it the figure is skipped.
import importlib.util  # noqa: E402
MASTER_FIGURE_AVAILABLE = importlib.util.find_spec("src.station_figures") is not None

KEYS = ["Network Name", "Station"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--network", nargs="+", default=None)
    p.add_argument("--station", nargs="+", default=None)
    p.add_argument("--csv", default=str(config.STATION_CSV))
    p.add_argument("--vp-relation", choices=("mudrock", "brocher"), default=None,
                   help="Override config.MODEL.vp_relation")
    p.add_argument("--overwrite", action="store_true", help="Recompute synthetics and results.")
    p.add_argument("--refit", action="store_true",
                   help="Reuse cached synthetics; recompute misfits/uncertainty.")
    p.add_argument("--bootstrap", action="store_true",
                   help="Bootstrap the events and report the bootstrap ranges as the uncertainty.")
    p.add_argument("--n-bootstrap", type=int, default=None)
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--debug", action="store_true", help="Stop at the first error with a traceback.")
    return p.parse_args()


def radar_thickness_table():
    try:
        t = pd.read_csv(config.STATION_RESULTS_CSV)
        return t.set_index(KEYS)
    except Exception as exc:
        logging.getLogger("make_models").warning("could not read %s (%s); using station CSV ice thickness",
                                                 config.STATION_RESULTS_CSV, exc)
        return None


def main():
    args = parse_args()
    setup_logging(config.LOG_DIR, "make_models")
    log = logging.getLogger("make_models")
    settings = config.MODEL
    if args.vp_relation:
        settings = dataclasses.replace(settings, vp_relation=args.vp_relation)
    if args.bootstrap:
        settings = dataclasses.replace(settings, bootstrap=True, uncertainty="bootstrap")
    if args.n_bootstrap:
        settings = dataclasses.replace(settings, n_bootstrap=args.n_bootstrap)
    rel = settings.vp_relation
    log.info("Vp relation: %s; bootstrap: %s; uncertainty: %s", rel, settings.bootstrap, settings.uncertainty)

    free = settings.ice_mode == "free"
    products = getattr(config, "ICE_GRIDS", None)
    if products:
        check_products(products, settings.ice_mode)
        log.info("Ice thickness products: %s (%s ice)", ", ".join(products), settings.ice_mode)
    radar = None if (free or products) else radar_thickness_table()
    ice_table = load_ice_reference(config, csv=args.csv, all_rows=False) if free else None
    if free and ice_table.empty:
        raise SystemExit(f"free ice mode needs {describe(config, 'ice_reference', csv=args.csv)} "
                         "- run make_ice_reference.py")
    names = list(settings.ice_grids) if settings.ice_grids is not None else list(products or {})
    rows = []
    unmodellable = []          # (network, station) with no RFs or ACs passing the selection rules
    polarity_table = load_polarity_table(config)     # None until make_polarity.py has run
    stations = list(iter_stations(args.csv, config.BASE_PATH, networks=args.network, stations=args.station))
    for n, s in enumerate(stations, 1):
        sta_dir = s["station_path"]
        name = f"{s['Network Name']}/{s['Station']}"
        log.info("[%d/%d] %s", n, len(stations), name)
        if (not (sta_dir / "RECEIVER_FUNCTIONS" / "rf_data.npz").exists() or
                not (sta_dir / "AUTOCORRELATIONS" / "ac_data.npz").exists()) and not config.MODEL.obs_stacks:
            log.info("  missing RF or AC data; skipping")
            continue
        if model_excluded(config, s):
            log.info("  excluded in manual QC (RF_EXCLUDE / AC_EXCLUDE: %s); not modelled", model_excluded(config, s))
            continue

        key = (s["Network Name"], s["Station"])
        ice, ice_info, ice_row = None, {}, None
        st_settings = settings
        hook = getattr(config, "STATION_MODEL", None)   # per-station settings (alternative configs only)
        own_range = None
        if hook is not None:
            over = hook(s["Network Name"], s["Station"], settings)
            if over is None:
                log.info("  no per-station settings (config.STATION_MODEL); skipping")
                continue
            over = dict(over)
            own_range = tuple(over.pop("ice_range")) if "ice_range" in over else None
            st_settings = dataclasses.replace(settings, **over)
        if free:
            ice_row = station_row(ice_table, s)
            if ice_row is None and own_range is None:
                log.warning("  not in the ice reference table; skipping")
                continue
            if own_range is None and ice_row.get("status") == "rejected":
                log.info("  provisional AC pick rejected in review; skipping")
                continue
            ice_row = ice_row if ice_row is not None else {}
            t_prov = ice_row.get("final_t", float("nan"))
            grids = grid_values(ice_row, names) if len(ice_row) else {}
            try:
                ice = own_range if own_range is not None else ice_search_range(t_prov, grids, settings)
            except ValueError as exc:
                log.warning("  %s; skipping", exc)
                continue
            ice_info = {"provisional_t": t_prov, "provisional_thickness": ice_row.get("provisional_thickness"),
                        "provisional_status": ice_row.get("status")}
            for g, (th, unc) in grids.items():
                ice_info.update({f"{g}_thickness": th, f"{g}_unc": unc})
        elif products:
            ice, product = fixed_ice_thickness(s, config)
            if ice is None:
                log.warning("  no ice thickness from %s; skipping", product)
                continue
            ice_info = {"ice_product": product}
        else:                                   # configs without ICE_GRIDS
            if radar is not None and key in radar.index:
                ice = radar.loc[key, config.RADAR_THICKNESS_COLUMN]
                ice = float(ice.iloc[0] if hasattr(ice, "iloc") else ice)
            if ice is None or pd.isna(ice):
                ice = s.get("Ice Thickness")
                log.warning("  no radar thickness; using station-table ice thickness %s", ice)
            if ice is None or pd.isna(ice):
                log.warning("  no ice thickness at all; skipping")
                continue

        try:
            res_path = model_station(sta_dir, ice if free else float(ice), st_settings, config.AC,
                                     overwrite=args.overwrite, refit=args.refit, ice_info=ice_info)
            res = load_results(res_path)
            rows.append({"Network Name": s["Network Name"], "Station": s["Station"], **res["summary"]})
            if not args.no_plots:
                fig_dir = config.BASE_PATH / s["Network Name"] / "00_FIGURES" / "MODELLING"
                res2d = slice_at_best_ice(res)
                if plot_option(config, "model_summary"):
                    plot_station_model(res2d, s, fig_dir / f"{s['Station']}_model_{rel}.png",
                                       polarity=station_polarity(polarity_table, s))
                if plot_option(config, "model_misfits"):
                    plot_misfit_components(res2d, s, fig_dir / f"{s['Station']}_misfits_{rel}.png")
                master = plot_option(config, "model_master")
                if (master or (master is None and (free or getattr(config, "MASTER_FIGURE", False)))) \
                        and MASTER_FIGURE_AVAILABLE:
                    from src.station_figures import plot_station_master   # optional module
                    pol = None
                    if free and not ac_excluded(config, s):
                        # radial polarity about this model's best-fit ice thickness, drawn straight away;
                        # make_polarity.py writes the tables (and redraws, with any manual review) later
                        try:
                            from src.polarity import classify_station
                            prow, _ = classify_station(sta_dir, float(res["summary"]["joint_best_ice"]), config.AC,
                                                       config.POLARITY)
                            pol = {"class": prow["auto_class"], "pick_t": prow.get("pick_t"),
                                   "pos_frac": prow.get("pos_frac"), "manual": False}
                        except Exception as exc:
                            log.warning("  polarity for the master figure not computed (%s)", exc)
                    from src.station_figures import master_style, plot_station_summary   # optional module
                    if master_style(config) == "fig4":
                        plot_station_summary(config, s, fig_dir / f"{s['Station']}_master_{rel}.png", relation=rel,
                                             polarity=pol)
                    else:
                        plot_station_master(res, s, fig_dir / f"{s['Station']}_master_{rel}.png",
                                            map_paths=getattr(config, "STATION_MAP_PATHS", None),
                                            ice_row=ice_row if free else
                                            {f"{ice_info.get('ice_product', 'radar')}_thickness": ice},
                                            products=names if free else [ice_info.get("ice_product", "radar")],
                                            polarity=pol)
        except Exception as exc:
            if args.debug:
                raise
            log.exception("  failed on %s", name)
            if isinstance(exc, ValueError) and str(exc).startswith("no ") and " pass " in str(exc):
                # no RFs / ACs pass the selection rules (e.g. after a stricter threshold):
                # the station cannot be modelled, so its previous model must not stay in the summary
                unmodellable.append((s["Network Name"], s["Station"]))

    # Summary tables (one per network, src/tables.py): update rows for the stations
    # run, keep the others; only the networks of this run are rewritten
    nets = run_networks(stations)
    new = update_table(config, "model_summary", rows, nets, relation=rel)
    if unmodellable and len(new):
        gone = new.set_index(KEYS).index.isin(pd.MultiIndex.from_tuples(unmodellable)) | pd.Series(
            list(zip(new["Network Name"], new["Station"].astype(str)))).isin(
            [(n, str(st)) for n, st in unmodellable]).to_numpy()
        if gone.any():
            log.info("Removed from the summary (no RFs or ACs pass the selection rules now): %s",
                     ", ".join(new.loc[gone, "Station"].astype(str)))
        new = new[~gone]
    if len(new):
        # stations with a manually rejected RF or ACs (RF_EXCLUDE / AC_EXCLUDE) have no model
        new = drop_excluded(new, config, model_excluded, log, "the summary")
    out = write_table(config, "model_summary", new, nets, relation=rel)
    if out:
        log.info("Summary tables: %s (%d stations)", ", ".join(str(f) for f in out), len(new))


if __name__ == "__main__":
    main()

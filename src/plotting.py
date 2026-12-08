"""
Plotting functions.

The functions here only draw and save; they do no processing. Each returns
the matplotlib Figure so it can also be used interactively in a notebook.
"""
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .receiver_functions import apply_qc, load_station_rfs, qc_report
from .utils import network_label

log = logging.getLogger(__name__)

POS_COLOUR = "#c0392b"   # positive amplitudes
NEG_COLOUR = "#2c6fbb"   # negative amplitudes


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def ice_phase_times(ice_thickness_m, p_s_per_km, vp=3.841, vs=1.97):
    """Predicted Ps, PpPs and PpSs+PsPs delays (s) for a single ice layer."""
    h = ice_thickness_m / 1000.0
    qs = np.sqrt(1.0 / vs**2 - p_s_per_km**2)
    qp = np.sqrt(1.0 / vp**2 - p_s_per_km**2)
    return {"Ps": h * (qs - qp), "PpPs": h * (qs + qp), "PpSs+PsPs": 2.0 * h * qs}


def _fill_wiggle(ax, x, y, base, lw=0.4, alpha=0.7):
    ax.plot(x, y, color="k", lw=lw)
    ax.fill_between(x, base, y, where=y >= base, color=POS_COLOUR, alpha=alpha, lw=0)
    ax.fill_between(x, base, y, where=y < base, color=NEG_COLOUR, alpha=alpha, lw=0)


def _format_rules(rules):
    if not rules:
        return "no filtering"
    parts = []
    for col, rule in rules.items():
        if col == "magnitude_ladder":
            th = rule["thresholds"]
            parts.append(f"magnitude ladder {max(th):g}→{min(th):g} (≥{rule['min_events']} events)")
        elif isinstance(rule, tuple):
            lo, hi = rule
            if lo is not None and hi is not None:
                parts.append(f"{lo} ≤ {col} ≤ {hi}")
            elif lo is not None:
                parts.append(f"{col} ≥ {lo}")
            else:
                parts.append(f"{col} ≤ {hi}")
        else:
            parts.append(f"{col} = {rule}")
    return ",  ".join(parts)


# ---------------------------------------------------------------------------
# Receiver function section
# ---------------------------------------------------------------------------
def plot_rf_section(time, R, metrics, mask=None, title="", rules=None,
                    xlim=(-2.0, 10.0), trace_height=12.0, ice_thickness=None,
                    y_mode="baz", outfile=None):
    """
    Stacked RF (top) above every selected RF plotted at its back azimuth.

    time, R      : time axis and (n_events x n_samples) radial RFs
    metrics      : table aligned with R (needs back_azimuth, ray_param_s_per_km)
    mask         : boolean selection (None = all)
    trace_height : height in degrees of back azimuth of the largest RF
                   amplitude in the window, so traces at similar back
                   azimuths overlap rather than vanish
    ice_thickness: radar ice thickness (m); if given, predicted ice phases
                   are marked using the median ray parameter of the RFs shown
    y_mode       : "baz"  - traces at their true back azimuth
                   "rank" - traces evenly spaced in back-azimuth order (easier
                            to read dense clusters); y labels still give baz
    """
    mask = np.ones(len(R), bool) if mask is None else np.asarray(mask, bool)
    rfs = R[mask]
    baz = metrics["back_azimuth"].to_numpy()[mask]
    n, n_all = len(rfs), len(R)
    w = (time >= xlim[0]) & (time <= xlim[1])

    fig, (ax0, ax1) = plt.subplots(
        2, 1, figsize=(7, 9), sharex=True,
        gridspec_kw={"height_ratios": [1, 4], "hspace": 0.04},
    )

    # --- stack -------------------------------------------------------------
    if n:
        stack = rfs.mean(axis=0)
        _fill_wiggle(ax0, time, stack, 0.0, lw=1.0, alpha=0.8)
        if n > 1:
            se = rfs.std(axis=0, ddof=1) / np.sqrt(n)
            ax0.fill_between(time, stack - 2 * se, stack + 2 * se,
                             color="0.6", alpha=0.4, lw=0, label="±2 s.e.")
            ax0.legend(loc="upper right", fontsize=7, frameon=False)
        lim = 1.15 * np.max(np.abs(stack[w]))
        ax0.set_ylim(-lim, lim)
    ax0.axhline(0, color="k", lw=0.5)
    ax0.set_ylabel("Stack amp.")
    ax0.text(0.01, 0.92, f"n = {n} / {n_all}", transform=ax0.transAxes,
             va="top", fontsize=9)

    # --- section -----------------------------------------------------------
    order = np.argsort(baz)
    if y_mode == "rank":
        ypos = np.empty(n)
        ypos[order] = np.arange(n)
        height = 1.5                                   # in trace spacings
    else:
        ypos, height = baz, trace_height
    if n:
        scale = height / max(np.percentile(np.abs(rfs[:, w]), 99.5), 1e-12)
        for i in order:
            _fill_wiggle(ax1, time, ypos[i] + scale * rfs[i], ypos[i], lw=0.3, alpha=0.6)
    if y_mode == "rank":
        ax1.set_ylim(-2, max(n, 1) + 1)
        ticks = np.linspace(0, max(n - 1, 0), min(n, 9)).round().astype(int) if n else []
        ax1.set_yticks(ticks)
        ax1.set_yticklabels([f"{baz[order][k]:.0f}" for k in ticks])
        ax1.set_ylabel("Back azimuth (°), traces in back-azimuth order")
    else:
        ax1.set_ylim(-15, 375)
        ax1.set_yticks(np.arange(0, 361, 45))
        ax1.set_ylabel("Back azimuth (°)")
    ax1.set_xlabel("Time after P (s)")
    ax1.set_xlim(*xlim)

    # --- reference lines ---------------------------------------------------
    for ax in (ax0, ax1):
        ax.axvline(0, color="k", lw=0.6, ls="--")
    if ice_thickness and n and "ray_param_s_per_km" in metrics:
        p = float(np.nanmedian(metrics["ray_param_s_per_km"].to_numpy()[mask]))
        top = ax0.get_ylim()[1]
        for j, (name, t) in enumerate(ice_phase_times(ice_thickness, p).items()):
            if xlim[0] < t < xlim[1]:
                for ax in (ax0, ax1):
                    ax.axvline(t, color="0.3", lw=0.6, ls=":")
                ax0.text(t, top * (0.98 - 0.16 * j), f" {name}", fontsize=7,
                         va="top", ha="left", color="0.3")

    fig.suptitle(title, fontsize=13, fontweight="bold", x=0.125, ha="left", y=0.955)
    fig.text(0.125, 0.925, _format_rules(rules), fontsize=7, ha="left", wrap=True)

    if outfile:
        Path(outfile).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(outfile, dpi=200, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_station_rf_sets(sta_dir, station, qc_sets, figure_dir, xlim=(-2.0, 10.0),
                         y_modes=("baz", "rank")):
    """
    One RF-section figure per QC set, plus a table of how many RFs survive
    each rule (<sta_dir>/RECEIVER_FUNCTIONS/qc_counts.csv).

    qc_sets : dict  name -> rules (see receiver_functions.qc_mask / apply_qc)
    """
    sta_dir, figure_dir = Path(sta_dir), Path(figure_dir)
    time, R, _, metrics = load_station_rfs(sta_dir)
    sta = station["Station"]
    ice = station.get("Ice Thickness")
    ice = float(ice) if ice is not None and pd.notna(ice) else None

    counts = []
    for name, rules in qc_sets.items():
        mask, m = apply_qc(time, R, metrics, rules)
        rep = qc_report(m, rules)
        rep.insert(0, "qc_set", name)
        counts.append(rep)
        for y_mode in y_modes:
            suffix = "" if y_mode == "baz" else f"_{y_mode}"
            out = figure_dir / f"{sta}_RF_{name}{suffix}.png"
            plot_rf_section(time, R, m, mask, title=f"{network_label(station['Network Name'])} – {sta}",
                            rules=rules, xlim=xlim, ice_thickness=ice,
                            y_mode=y_mode, outfile=out)
        log.info("  %-22s %4d / %d RFs", name, mask.sum(), len(R))

    pd.concat(counts).to_csv(sta_dir / "RECEIVER_FUNCTIONS" / "qc_counts.csv", index=False)


# ---------------------------------------------------------------------------
# Stacks as a function of SNR threshold
# ---------------------------------------------------------------------------
def plot_snr_threshold_stacks(time, R, metrics, snr_column="snr_Z",
                              thresholds=(1, 2, 3, 4, 5), base_rules=None,
                              title="", xlim=(-2.0, 10.0), ice_thickness=None,
                              outfile=None):
    """
    Compare the stack of all RFs with stacks using increasing SNR thresholds.

    Left: one stack per threshold, offset vertically, with ±2 s.e. bands, all
    on the same amplitude scale. Right: number of RFs kept and correlation
    of each stack with the unfiltered stack (in the plotted window).

    base_rules : optional extra rules applied to every stack (e.g. shape checks)
    """
    from .receiver_functions import qc_mask

    base = qc_mask(metrics, base_rules) if base_rules else np.ones(len(R), bool)
    snr = metrics[snr_column].to_numpy()
    levels = [None] + list(thresholds)
    w = (time >= xlim[0]) & (time <= xlim[1])

    stacks, ses, ns = [], [], []
    for lev in levels:
        m = base if lev is None else base & (snr >= lev)
        n = int(m.sum())
        ns.append(n)
        if n:
            stacks.append(R[m].mean(axis=0))
            ses.append(R[m].std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(time))
        else:
            stacks.append(None)
            ses.append(None)

    amp = max((np.max(np.abs(s[w])) for s in stacks if s is not None), default=1.0)
    spacing = 2.2 * amp

    fig, (ax, axr) = plt.subplots(1, 2, figsize=(10, 1.3 * len(levels) + 2),
                                  gridspec_kw={"width_ratios": [4, 1.3], "wspace": 0.25})

    labels, ref = [], stacks[0]
    ccs = []
    for k, (lev, s, se, n) in enumerate(zip(levels, stacks, ses, ns)):
        y0 = -k * spacing
        label = "all" if lev is None else f"≥ {lev:g} dB"
        labels.append((y0, f"{label}\nn = {n}"))
        if s is None:
            ax.text(xlim[0] + 0.2, y0, "no RFs", fontsize=8, va="center", color="0.4")
            ccs.append(np.nan)
            continue
        ax.fill_between(time, y0 + s - 2 * se, y0 + s + 2 * se, color="0.6", alpha=0.4, lw=0)
        _fill_wiggle(ax, time, y0 + s, y0, lw=0.9, alpha=0.8)
        ccs.append(np.corrcoef(s[w], ref[w])[0, 1] if ref is not None else np.nan)

    ax.set_yticks([y for y, _ in labels])
    ax.set_yticklabels([l for _, l in labels], fontsize=8)
    ax.set_ylim(-(len(levels) - 0.4) * spacing, 0.8 * spacing)
    ax.set_xlim(*xlim)
    ax.set_xlabel("Time after P (s)")
    ax.axvline(0, color="k", lw=0.6, ls="--")
    if ice_thickness and "ray_param_s_per_km" in metrics:
        p = float(np.nanmedian(metrics["ray_param_s_per_km"].to_numpy()[base]))
        for j, (name, t) in enumerate(ice_phase_times(ice_thickness, p).items()):
            if xlim[0] < t < xlim[1]:
                ax.axvline(t, color="0.3", lw=0.6, ls=":")
                ax.text(t, 0.8 * spacing * (0.95 - 0.3 * j), f" {name}", fontsize=7,
                        va="top", color="0.3")
    ax.text(0.99, 0.995, f"same amplitude scale; grey = ±2 s.e.", transform=ax.transAxes,
            fontsize=7, ha="right", va="top", color="0.4")

    # right-hand summary
    x = np.arange(len(levels))
    axr.bar(x, ns, color="0.75")
    axr.set_xticks(x)
    axr.set_xticklabels(["all"] + [f"{t:g}" for t in thresholds], fontsize=8)
    axr.set_xlabel(f"{snr_column} threshold (dB)", fontsize=8)
    axr.set_ylabel("RFs kept", fontsize=8)
    axc = axr.twinx()
    axc.plot(x, ccs, "o-", color=POS_COLOUR, ms=4)
    lo = np.nanmin(ccs) if np.isfinite(ccs).any() else 0.0
    axc.set_ylim(max(-1.0, min(lo - 0.05, 0.9)), 1.005)
    axc.set_ylabel("corr. with 'all' stack", fontsize=8, color=POS_COLOUR)
    axc.tick_params(axis="y", labelsize=7, colors=POS_COLOUR)
    axr.tick_params(axis="y", labelsize=7)

    sub = f"SNR column: {snr_column}" + (f";  also: {_format_rules(base_rules)}" if base_rules else "")
    fig.subplots_adjust(top=0.93)
    fig.suptitle(title, fontsize=13, fontweight="bold", x=0.125, ha="left", y=0.995)
    fig.text(0.125, 0.955, sub, fontsize=7, ha="left")

    if outfile:
        Path(outfile).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(outfile, dpi=200, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_station_snr_comparisons(sta_dir, station, figure_dir, snr_columns=("snr_Z", "snr_R"),
                                 thresholds=(1, 2, 3, 4, 5), base_rules=None,
                                 xlim=(-2.0, 10.0)):
    """One SNR-threshold comparison figure per SNR column."""
    time, R, _, metrics = load_station_rfs(sta_dir)
    sta = station["Station"]
    ice = station.get("Ice Thickness")
    ice = float(ice) if ice is not None and pd.notna(ice) else None
    for col in snr_columns:
        out = Path(figure_dir) / f"{sta}_RF_snr_thresholds_{col}.png"
        plot_snr_threshold_stacks(time, R, metrics, col, thresholds, base_rules,
                                  title=f"{network_label(station['Network Name'])} – {sta}", xlim=xlim,
                                  ice_thickness=ice, outfile=out)
        log.info("  SNR comparison (%s) -> %s", col, out.name)


# ---------------------------------------------------------------------------
# Autocorrelations
# ---------------------------------------------------------------------------
def _norm_traces(arr, lag, norm_window):
    w = (lag >= norm_window[0]) & (lag <= norm_window[1])
    scale = np.max(np.abs(arr[:, w]), axis=1, keepdims=True)
    return arr / np.where(scale > 0, scale, 1.0)


def _ice_twtt(station, vp_ice=3.841, vs_ice=1.97):
    ice = station.get("Ice Thickness")
    ice = float(ice) if ice is not None and pd.notna(ice) else None
    return {"Z": 2 * ice / 1000 / vp_ice, "R": 2 * ice / 1000 / vs_ice} if ice else {}


def _plot_stack_vertical(ax, lag, stack, w, wc, clip):
    s = stack / max(np.max(np.abs(stack[wc])), 1e-20)
    s = np.clip(s, -clip, clip)
    ax.plot(s[w], lag[w], color="k", lw=0.9)
    ax.fill_betweenx(lag[w], 0, s[w], where=s[w] >= 0, color=POS_COLOUR, alpha=0.8, lw=0)
    ax.fill_betweenx(lag[w], 0, s[w], where=s[w] < 0, color=NEG_COLOUR, alpha=0.8, lw=0)
    return s


def plot_station_acs(sta_dir, station, figure_dir, settings, rules=None, set_name="",
                     ylim=(0.0, 5.0), norm_start=0.5, trace_width=6.0, clip=1.2,
                     y_modes=("baz", "rank")):
    """
    Vertical (top) and radial (bottom) autocorrelations: every selected event
    as a vertical wiggle at its back azimuth (left) and the phase-weighted
    stack (right), time increasing downwards.

    rules : event selection (e.g. {"snr_Z": (5, None)}), applied per event,
            so it selects the same events for both components.
    Each trace and stack is normalised by its maximum absolute value between
    norm_start and ylim[1] s (so the zero-lag peak does not dominate) and
    clipped at +/-clip. Ice-only two-way times are marked if ice thickness is known.
    """
    from .autocorrelation import load_station_acs, phase_weighted_stack, select_acs

    lag, data_all, metrics = load_station_acs(sta_dir)
    n_avail = {c: len(select_acs(data_all, metrics, c, settings.distance_ranges[c])[0]) for c in ("Z", "R")}
    data = {c: select_acs(data_all, metrics, c, settings.distance_ranges[c], rules) for c in ("Z", "R")}
    sta = station["Station"]
    expected = _ice_twtt(station)
    ranges_txt = {c: ", ".join(f"{lo:g}–{hi:g}°" for lo, hi in settings.distance_ranges[c])
                  for c in ("Z", "R")}
    w = (lag >= ylim[0]) & (lag <= ylim[1])
    wc = w & (lag >= norm_start)
    out_files = []

    for y_mode in y_modes:
        fig, axes = plt.subplots(2, 2, figsize=(11, 11),
                                 gridspec_kw={"width_ratios": [5, 1], "wspace": 0.04,
                                              "hspace": 0.2})
        for row, comp in enumerate(("Z", "R")):
            ax, axs = axes[row]
            ids, arr = data[comp]
            n = len(ids)
            detail = ""
            if n:
                baz = metrics.loc[ids, "back_azimuth"].to_numpy()
                dist = metrics.loc[ids, "distance_deg"].to_numpy()
                order = np.argsort(baz)
                norm = np.clip(_norm_traces(arr, lag, (norm_start, ylim[1])), -clip, clip)
                if y_mode == "rank":
                    xpos = np.empty(n)
                    xpos[order] = np.arange(n)
                    width = 1.5
                else:
                    xpos, width = baz, trace_width
                for i in order:
                    x = xpos[i] + 0.5 * width * norm[i, w]
                    ax.plot(x, lag[w], color="k", lw=0.25)
                    ax.fill_betweenx(lag[w], xpos[i], x, where=x >= xpos[i],
                                     color=POS_COLOUR, alpha=0.6, lw=0)
                    ax.fill_betweenx(lag[w], xpos[i], x, where=x < xpos[i],
                                     color=NEG_COLOUR, alpha=0.6, lw=0)
                if y_mode == "rank":
                    ax.set_xlim(-2, n + 1)
                    ticks = np.linspace(0, n - 1, min(n, 9)).round().astype(int)
                    ax.set_xticks(ticks)
                    ax.set_xticklabels([f"{baz[order][k]:.0f}" for k in ticks])
                    ax.set_xlabel("Back azimuth (°), traces in back-azimuth order")
                else:
                    ax.set_xlim(-10, 370)
                    ax.set_xticks(np.arange(0, 361, 45))
                    ax.set_xlabel("Back azimuth (°)")
                stack, _ = phase_weighted_stack(arr, settings.pws_order)
                _plot_stack_vertical(axs, lag, stack, w, wc, clip)
                n_far = int(np.sum(dist > 100))
                if n_far:
                    detail = f"; {n - n_far} at 30–90°, {n_far} at 120–180°"
            else:
                ax.text(0.5, 0.5, "no autocorrelations pass the selection",
                        transform=ax.transAxes, ha="center", color="0.4")

            for a in (ax, axs):
                a.set_ylim(ylim[1], ylim[0])
                if comp in expected:
                    a.axhline(expected[comp], color="0.25", lw=0.8, ls="--")
            if comp in expected:
                axs.text(1.05, expected[comp], f"2H/V{'p' if comp == 'Z' else 's'}\n{expected[comp]:.2f} s",
                         transform=axs.get_yaxis_transform(), fontsize=7, va="center", color="0.25")
            axs.axvline(0, color="k", lw=0.5)
            axs.set_xlim(-clip * 1.05, clip * 1.05)
            axs.set_xticks([])
            axs.set_yticklabels([])
            axs.set_title(f"PWS stack\nn = {n}", fontsize=9)
            ax.set_ylabel("Lag time (s)")
            label = "Vertical" if comp == "Z" else "Radial"
            ax.set_title(f"{label} autocorrelations ({ranges_txt[comp]}): "
                         f"n = {n} of {n_avail[comp]}{detail}", fontsize=10, loc="left")

        fig.suptitle(f"{network_label(station['Network Name'])} – {sta}", fontsize=14, fontweight="bold",
                     x=0.125, ha="left", y=0.97)
        fig.text(0.125, 0.94, "Event selection: " + _format_rules(rules), fontsize=8, ha="left")
        tag = f"_{set_name}" if set_name else ""
        suffix = "" if y_mode == "baz" else f"_{y_mode}"
        out = Path(figure_dir) / f"{sta}_AC{tag}{suffix}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        out_files.append(out)
    log.info("  AC %-12s Z %d/%d, R %d/%d", set_name or "", len(data["Z"][0]), n_avail["Z"],
             len(data["R"][0]), n_avail["R"])
    return out_files


def plot_ac_stack_grid(sta_dir, station, columns, settings, title, outfile,
                       ylim=(0.0, 5.0), norm_start=0.5, clip=1.2):
    """
    Grid of phase-weighted stacks: vertical (top row) and radial (bottom row),
    one column per selection.

    columns : list of (label, {"Z": ranges, "R": ranges}, rules)
    Each panel gives n and the correlation r (lags norm_start to ylim[1]) with
    the first column's stack for that component.
    """
    from .autocorrelation import load_station_acs, phase_weighted_stack, select_acs

    lag, data, metrics = load_station_acs(sta_dir)
    expected = _ice_twtt(station)
    w = (lag >= ylim[0]) & (lag <= ylim[1])
    wc = w & (lag >= norm_start)

    fig, axes = plt.subplots(2, len(columns), figsize=(2.5 * len(columns) + 1, 10), sharey=True,
                             squeeze=False, gridspec_kw={"hspace": 0.22, "wspace": 0.08})
    for row, comp in enumerate(("Z", "R")):
        ref = None
        for col, (label, ranges, rules) in enumerate(columns):
            ax = axes[row, col]
            ids, arr = select_acs(data, metrics, comp, ranges[comp], rules)
            n = len(ids)
            txt = f"n = {n}"
            if n:
                stack, _ = phase_weighted_stack(arr, settings.pws_order)
                s = _plot_stack_vertical(ax, lag, stack, w, wc, clip)
                if ref is None:
                    ref = s
                else:
                    txt += f"\nr = {np.corrcoef(s[wc], ref[wc])[0, 1]:.2f}"
            else:
                ax.text(0.5, 0.5, "no events", transform=ax.transAxes, ha="center", color="0.4")
            ax.axvline(0, color="k", lw=0.5)
            if comp in expected:
                ax.axhline(expected[comp], color="0.25", lw=0.8, ls="--")
            ax.set_xlim(-clip * 1.05, clip * 1.05)
            ax.set_xticks([])
            ax.set_ylim(ylim[1], ylim[0])
            ax.set_title(f"{'Vertical' if comp == 'Z' else 'Radial'}: {label}", fontsize=9)
            ax.text(0.04, 0.98, txt, transform=ax.transAxes, va="top", fontsize=8,
                    bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
        axes[row, 0].set_ylabel("Lag time (s)")

    fig.suptitle(f"{network_label(station['Network Name'])} – {station['Station']}: {title}",
                 fontsize=12, fontweight="bold", x=0.08, ha="left", y=0.97)
    fig.text(0.08, 0.935, f"r = correlation with the first column's stack (lags {norm_start:g}–{ylim[1]:g} s); "
             "dashed = ice-only two-way time", fontsize=7)
    Path(outfile).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=200, bbox_inches="tight")
    plt.close(fig)
    log.info("  %s -> %s", title, Path(outfile).name)
    return outfile


def plot_ac_range_comparison(sta_dir, station, figure_dir, settings, rules=None,
                             ranges=((30.0, 90.0), (120.0, 180.0)), **kw):
    """Stacks for each distance range separately and combined (same event rules)."""
    cols = [(f"{lo:g}–{hi:g}°", {"Z": ((lo, hi),), "R": ((lo, hi),)}, rules) for lo, hi in ranges]
    cols.append(("combined", {"Z": tuple(ranges), "R": tuple(ranges)}, rules))
    out = Path(figure_dir) / f"{station['Station']}_AC_distance_comparison.png"
    return plot_ac_stack_grid(sta_dir, station, cols, settings,
                              f"stacks by distance range ({_format_rules(rules)})", out, **kw)


def plot_ac_snr_thresholds(sta_dir, station, figure_dir, settings, snr_column="snr_Z",
                           thresholds=(1, 2, 3, 4, 5), **kw):
    """Stacks (manuscript distance ranges) for increasing event SNR thresholds."""
    cols = [("all", settings.distance_ranges, None)]
    cols += [(f"{snr_column} ≥ {t:g}", settings.distance_ranges, {snr_column: (t, None)})
             for t in thresholds]
    out = Path(figure_dir) / f"{station['Station']}_AC_snr_thresholds_{snr_column}.png"
    return plot_ac_stack_grid(sta_dir, station, cols, settings,
                              f"stacks by {snr_column} threshold", out, **kw)


# ---------------------------------------------------------------------------
# Modelling results
# ---------------------------------------------------------------------------
def _misfit_image(ax, grid, vs, h, summary_prefix, summary, frac, cmap="Greys_r", boot=None,
                  label=None, vmin=None, vmax=None):
    from matplotlib.colors import PowerNorm
    from .modelling import contour_region

    im = ax.imshow(grid.T, origin="lower", aspect="auto", interpolation="bicubic",
                   extent=[vs.min(), vs.max(), h.min(), h.max()], cmap=cmap,
                   norm=PowerNorm(gamma=0.5, vmin=vmin, vmax=vmax))   # None = this grid's range
    region, best = contour_region(grid, frac)
    ax.contour(vs, h, region.T.astype(float), levels=[0.5], colors="white",
               linewidths=1, linestyles="--")
    if boot is not None and len(boot):
        jit = np.random.default_rng(0).normal(0, 1, boot.shape) * [0.25 * (vs[1] - vs[0]), 0.25 * (h[1] - h[0])]
        ax.scatter(*(boot + jit).T, s=3, color=POS_COLOUR, alpha=0.35, lw=0, label="bootstrap")
    ax.scatter(vs[best[0]], h[best[1]], marker="*", s=150, facecolor="white",
               edgecolor="black", lw=1, zorder=5)
    if label:
        s = summary
        p = summary_prefix
        ax.set_title(f"{label}\n$V_S$ {s[p+'best_vs']:.2f} ({s[p+'vs_min']:.2f}–{s[p+'vs_max']:.2f}) km s$^{{-1}}$,  "
                     f"H {s[p+'best_h']:.0f} ({s[p+'h_min']:.0f}–{s[p+'h_max']:.0f}) m",
                     fontsize=8)
    return im


POLARITY_MARKERS = {"positive": "^", "negative": "v"}   # as in the paper figures


def station_polarity(table, station, column="final_class"):
    """
    Radial polarity for one station from the make_polarity.py polarity
    table: {"class", "pick_t"} if a positive or negative class was assigned,
    else None (undeterminable, not in the table, or no table).
    """
    if table is None or column not in table:
        return None
    m = (table["Network Name"] == station["Network Name"]) & (table["Station"] == station["Station"])
    if not m.any():
        return None
    row = table[m].iloc[0]
    if row[column] not in POLARITY_MARKERS:
        return None
    return {"class": row[column], "pick_t": row.get("pick_t", np.nan)}


def load_polarity_table(config):
    """The study's polarity table (per-network files, src/tables.py), or None if not made yet."""
    from .tables import read_table
    t = read_table(config, "polarity")
    return t if len(t) else None


def _panel_label(ax, label, offset=(4, -4), fontsize=None):
    """Panel letter a fixed number of points in from the top-left corner (same in every panel)."""
    ax.annotate(label, xy=(0, 1), xycoords="axes fraction", xytext=offset,
                textcoords="offset points", ha="left", va="top", fontweight="bold",
                fontsize=fontsize, zorder=20)


def _box_behind(ax, inner_ax, pad=0.012, alpha=0.75):
    """Semi-transparent white box in ax behind inner_ax and all its labels."""
    from matplotlib.patches import Rectangle
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    bb = inner_ax.get_tightbbox(renderer).transformed(ax.transAxes.inverted())
    ax.add_patch(Rectangle((bb.x0 - pad, bb.y0 - pad), bb.width + 2 * pad, bb.height + 2 * pad,
                           transform=ax.transAxes, facecolor="white", alpha=alpha,
                           edgecolor="none", zorder=10, clip_on=False))


def plot_station_model(res, station, outfile, rf_xlim=(-0.5, 5.0), depth_max=4.0, fig=None,
                       polarity=None, polarity_marker=True, show_relation=True,
                       panel_labels=("a", "b", "c"), results_in_panel=False, tight_header=False,
                       margins=None, height_ratios=(3, 1)):
    """
    Summary figure for one station (layout after the original publication figure):
    a) joint misfit (Vs vs H) with best model and 5% contour (and bootstrap
       models if computed); b) observed (black) and best-fit synthetic (grey)
       RF; c) vertical and radial AC stacks against depth with the best-fit
       layering and synthetic vertical AC.
    polarity : output of station_polarity(); if given, the radial polarity class
       is marked on the radial AC at the pick depth (triangle up = positive,
       down = negative; polarity_marker=False leaves the triangle out) and
       named under the R trace.
    show_relation : False leaves the Vp(Vs) relation out of the header (Figure 6).
    panel_labels : letters for panels a, b, c (Figure 6 uses d, e, f for its second station).
    results_in_panel : True puts the best-fit text in the lower right of panel a
       instead of under the figure, with the colour bar moved to the lower
       right (Figure 6).
    tight_header : True sets the station name and network just above panel c
       instead of at fixed figure positions (Figure 6).
    margins : optional dict of gridspec margins (top, bottom, left, right) in
       (sub)figure fractions; Figure 6 uses it to close the gap between stations.
    height_ratios : heights of panels a and b (Figure 6 makes a shorter).
    """
    import matplotlib.gridspec as gridspec
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    s, st = res["summary"], res["settings"]
    vs, h = res["vs"], res["h"]
    frac = st["contour_frac"]
    ice = s["ice_thickness"]
    vp_ice, vs_ice = st["ice_vp"], st["ice_vp"] / st["ice_vpvs"]
    best_vs, best_h = s["joint_best_vs"], s["joint_best_h"]

    standalone = fig is None
    if standalone:
        fig = plt.figure(figsize=(9, 6.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[4, 1], height_ratios=list(height_ratios), wspace=0.1, hspace=0.12,
                          **(margins or {}))
    ax1, ax2, ax3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])

    # a) joint misfit
    im = _misfit_image(ax1, res["joint_grid"], vs, h, "joint_", s, frac,
                       boot=res["bootstrap"] if len(res["bootstrap"]) else None)
    if "boot_vs_lo" in s:
        from matplotlib.patches import Rectangle
        ax1.add_patch(Rectangle((s["boot_vs_lo"], s["boot_h_lo"]), s["boot_vs_hi"] - s["boot_vs_lo"],
                                s["boot_h_hi"] - s["boot_h_lo"], fill=False, ec=POS_COLOUR, lw=1.2))
    ax1.set_xlabel("Layer $V_S$ (km s$^{-1}$)")
    ax1.set_ylabel("Layer thickness (m)")
    ax1.xaxis.set_label_position("top")
    ax1.xaxis.tick_top()
    # anchored below the top of the axes so the label and its white box clear the top axis
    if results_in_panel:        # Figure 6: colour bar lower right, results text upper right
        cax = inset_axes(ax1, width="22%", height=0.16, loc="lower right", borderpad=1.2,
                         bbox_to_anchor=(0, 0.06, 1, 0.94), bbox_transform=ax1.transAxes)
    else:
        cax = inset_axes(ax1, width="22%", height="4%", loc="upper right", borderpad=1.2,
                         bbox_to_anchor=(0, 0, 1, 0.95), bbox_transform=ax1.transAxes)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=7.5, length=2, pad=1)
    cb.set_label("joint rms misfit", fontsize=8)
    cb.ax.xaxis.set_label_position("top")
    _box_behind(ax1, cax)          # keeps the colour bar text legible over any misfit colour

    # b) RF fit
    t = res["rf_time"]
    w = (t >= rf_xlim[0]) & (t <= rf_xlim[1])
    win = (t >= st["rf_window"][0]) & (t <= st["rf_window"][1])
    obs = res["rf_obs"] / np.max(np.abs(res["rf_obs"][win]))
    syn = res["rf_syn"] / np.max(np.abs(res["rf_syn"][win]))
    ax2.axvspan(*st["rf_window"], color="0.92", zorder=0, lw=0)
    ax2.plot(t[w], syn[w], color="grey", lw=4, alpha=0.5, zorder=1, label="synthetic")
    ax2.plot(t[w], obs[w], color="black", lw=1.3, zorder=2, label=f"observed (n={s['n_rf']})")
    if "rf_f_eff" in s:
        ax2.text(0.99, 0.97, f"synthetic bandwidth {s['rf_f_eff']:.1f} Hz ({s.get('rf_bandwidth_mode', '')})",
                 transform=ax2.transAxes, ha="right", va="top", fontsize=7, color="0.35")
    ax2.set_xlim(*rf_xlim)
    ax2.set_ylim(-1.6, 1.4)
    ax2.set_xlabel("Time after P (s)")
    ax2.set_ylabel("Norm. amp.")
    ax2.legend(loc="lower right", fontsize=7, frameon=False, ncol=2)

    # c) ACs against depth
    lag = res["ac_lag"]
    aw = lag >= 0
    nw = (lag >= st["ac_window"][0]) & (lag <= st["ac_window"][1])   # normalise as in the misfit
    for top, bot, col in ((0, ice / 1000, "powderblue"),
                          (ice / 1000, (ice + best_h) / 1000, "darksalmon"),
                          ((ice + best_h) / 1000, depth_max, "navajowhite")):
        ax3.axhspan(top, bot, color=col, alpha=0.5, lw=0)
    norm = lambda x: x / max(np.max(np.abs(x[nw])), 1e-20)
    ax3.plot(np.clip(norm(res["ac_syn"]), -1.5, 1.5)[aw], lag[aw] * vp_ice / 2000, color="grey", lw=4, alpha=0.5)
    ax3.plot(np.clip(norm(res["ac_obs"]), -1.5, 1.5)[aw], lag[aw] * vp_ice / 2000, color="black", lw=1.2)
    if np.all(np.isfinite(res["ac_obs_r"])):
        ax3.plot(np.clip(norm(res["ac_obs_r"]), -1.5, 1.5)[aw] + 2.5, lag[aw] * vs_ice / 2000, color="black", lw=1.2)
    ax3.set_ylim(depth_max, 0)
    ax3.set_xlim(-2, 4.2)
    r_label = f"R\nn = {s['n_ac_r']}"
    if polarity is not None and np.all(np.isfinite(res["ac_obs_r"])):
        t_pick = polarity.get("pick_t", np.nan)
        if polarity_marker and np.isfinite(t_pick):
            ax3.plot(4.0, t_pick * vs_ice / 2000, marker=POLARITY_MARKERS[polarity["class"]], ms=7,
                     color="black", zorder=6, clip_on=False)
        r_label += f"\n{polarity['class']}"
    ax3.set_xticks([0, 2.5])
    ax3.set_xticklabels([f"Z\nn = {s['n_ac_z']}", r_label], fontsize=8)
    ax3.yaxis.tick_right()
    ax3.yaxis.set_label_position("right")
    ax3.set_ylabel("Depth (km)")

    for ax, lab in zip((ax1, ax2, ax3), panel_labels):
        _panel_label(ax, lab)
    net = network_label(station['Network Name'])
    net = f"{net}  |  {st['vp_relation']}" if show_relation else net
    if tight_header:            # name and network stacked just above panel c
        ax3.annotate(net, xy=(1, 1), xycoords="axes fraction", xytext=(0, 3), textcoords="offset points",
                     fontsize=9, ha="right", va="bottom")
        ax3.annotate(station["Station"], xy=(1, 1), xycoords="axes fraction", xytext=(0, 14),
                     textcoords="offset points", fontsize=16, fontweight="bold", ha="right", va="bottom")
    else:
        fig.text(0.9, 0.97, station["Station"], fontsize=16, fontweight="bold", ha="right", va="top")
        fig.text(0.9, 0.925, net, fontsize=9, ha="right", va="top")
    unc = (f"$V_S$ = {best_vs:.2f} ({s['unc_vs_lo']:.2f}–{s['unc_vs_hi']:.2f}) km s$^{{-1}}$,  "
           f"H = {best_h:.0f} ({s['unc_h_lo']:.0f}–{s['unc_h_hi']:.0f}) m  [{s['unc_method']}]")
    if "boot_vs_p50" in s and not s["unc_method"].startswith("bootstrap"):
        unc += (f"\nbootstrap: $V_S$ {s['boot_vs_lo']:.2f}–{s['boot_vs_hi']:.2f} km s$^{{-1}}$, "
                f"H {s['boot_h_lo']:.0f}–{s['boot_h_hi']:.0f} m")
    elif "boot_vs_p50" in s:
        unc += (f"\n{100*frac:.0f}% contour: $V_S$ {s['joint_vs_min']:.2f}–{s['joint_vs_max']:.2f} km s$^{{-1}}$, "
                f"H {s['joint_h_min']:.0f}–{s['joint_h_max']:.0f} m")
    if results_in_panel:
        ax1.text(0.985, 0.97, unc, transform=ax1.transAxes, fontsize=7.5, ha="right", va="top", zorder=20,
                 bbox=dict(boxstyle="square,pad=0.3", fc="white", ec="none", alpha=0.75))
    else:
        fig.text(0.125, -0.01, unc, fontsize=8, ha="left", va="top")

    if not standalone:          # drawn into a (sub)figure supplied by the caller
        return fig
    Path(outfile).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return outfile


MISFIT_GRIDS = ("rf_grid", "ac_grid", "joint_grid")


def misfit_scale(res, keys=MISFIT_GRIDS):
    """(vmin, vmax) over the finite values of all the misfit grids, for one shared colour scale."""
    finite = np.concatenate([np.ravel(res[k])[np.isfinite(np.ravel(res[k]))] for k in keys])
    return float(finite.min()), float(finite.max())


def misfit_colorbar(fig, axes, mappable, label="rms misfit"):
    """One vertical colour bar to the right of the last of axes (space taken from all of them)."""
    cb = fig.colorbar(mappable, ax=list(axes), orientation="vertical", location="right",
                      fraction=0.025, pad=0.015, aspect=25)
    cb.set_label(label, fontsize=8)
    cb.ax.tick_params(labelsize=7)
    return cb


def plot_misfit_components(res, station, outfile):
    """
    RF-only, AC-only and joint misfit surfaces side by side (Editor comment 2),
    on one colour scale (min to max over all three grids, one colour bar on the
    right) so they can be compared.
    """
    s, st = res["summary"], res["settings"]
    vs, h = res["vs"], res["h"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True, gridspec_kw={"wspace": 0.06})
    vmin, vmax = misfit_scale(res)     # one colour scale: min and max over all three grids
    for ax, key, pre, lab in zip(axes, MISFIT_GRIDS, ("rf_", "ac_", "joint_"),
                                 ("Receiver function only", "Vertical autocorrelation only",
                                  f"Joint (RF weight {st['rf_weight']:g})")):
        boot = res["bootstrap"] if (pre == "joint_" and len(res["bootstrap"])) else None
        im = _misfit_image(ax, res[key], vs, h, pre, s, st["contour_frac"], boot=boot, label=lab,
                           vmin=vmin, vmax=vmax)
        ax.set_xlabel("Layer $V_S$ (km s$^{-1}$)")
        pct = 100 * s[pre + "region_frac"]
        ax.text(0.98, 0.02, f"{pct:.1f}% of grid within {100*st['contour_frac']:.0f}%",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="white")
    axes[0].set_ylabel("Layer thickness (m)")
    misfit_colorbar(fig, axes, im)
    fig.suptitle(f"{network_label(station['Network Name'])} – {station['Station']} ({st['vp_relation']}): "
                 "misfit by data type", fontsize=11, fontweight="bold", x=0.125, ha="left", y=1.04)
    Path(outfile).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return outfile


# ---------------------------------------------------------------------------
# Radial polarity QC
# ---------------------------------------------------------------------------
_CLASS_COLOURS = {"positive": POS_COLOUR, "negative": NEG_COLOUR, "undeterminable": "0.45"}


def label_baz_ordered(ax, kind, n):
    """y label for a panel of traces evenly spaced in back-azimuth order (not positioned at their back azimuth)."""
    ax.set_ylabel(f"{kind} (n = {n}),\nordered by back azimuth")


def plot_polarity_qc(row, plot, station, outfile, settings, xlim=(-1.5, 1.5), dpi=130):
    """
    Radial polarity QC for one station, time relative to the expected ice-bed
    S two-way time: (top) PWS stack with bootstrap 5-95% envelope, pick window
    and pick; (middle) individual radial ACs sorted by back azimuth;
    (bottom) vertical stack against the P two-way time for context.
    settings is the PolaritySettings used for the classification
    (config.POLARITY): the picking window and the criteria in the header
    come from it.
    """
    cls = row.get("final_class") or row["auto_class"]
    fig, axes = plt.subplots(3, 1, figsize=(7, 8.5), sharex=True,
                             gridspec_kw={"height_ratios": [1.3, 2.2, 0.8], "hspace": 0.08})
    ax0, ax1, ax2 = axes
    title = f"{network_label(station['Network Name'])} – {station['Station']}"
    if plot is None:
        ax0.text(0.5, 0.5, row.get("auto_reason", "no data"), transform=ax0.transAxes, ha="center")
    else:
        lag, t_s, sc = plot["lag"], plot["t_s"], plot["scale"]
        t = lag - t_s
        w = (t >= xlim[0]) & (t <= xlim[1])
        if tuple(plot["window"]) != tuple(settings.window):
            raise ValueError(f"picking window {plot['window']} != settings window {settings.window}")
        if np.isfinite(row["pick_dt"]) and not (settings.window[0] - 1e-9 <= row["pick_dt"]
                                                 <= settings.window[1] + 1e-9):
            log.warning("%s: pick %+.3f s outside the drawn window %s", title, row["pick_dt"], settings.window)
        for ax in (ax0, ax1):   # S-picking window: radial panels only (c is relative to the P time)
            ax.axvspan(*settings.window, color="#f3e3a3", alpha=0.6, lw=0, zorder=0)
        for ax in axes:
            ax.axvline(0, color="k", lw=0.6, ls="--")
        ax0.fill_between(t[w], plot["boot_lo"][w] / sc, plot["boot_hi"][w] / sc, color="0.75", lw=0,
                         label="bootstrap 5–95%")
        _fill_wiggle(ax0, t[w], plot["stack"][w] / sc, 0.0, lw=1.1, alpha=0.8)
        if np.isfinite(row["pick_t"]):
            ax0.plot(row["pick_dt"], row["pick_amp"], "o", ms=7, mfc="none",
                     mec=_CLASS_COLOURS[row["auto_class"]], mew=2, zorder=5)
        ax0.axhline(0, color="k", lw=0.5)
        ax0.set_ylim(-1.3, 1.3)
        ax0.set_ylabel("PWS stack")
        ax0.legend(loc="lower left", fontsize=7, frameon=False)

        R = plot["R"]
        order = np.argsort(plot["baz"])
        norm = R / np.maximum(np.max(np.abs(R[:, w]), axis=1, keepdims=True), 1e-20)
        for k, i in enumerate(order):
            _fill_wiggle(ax1, t[w], k + 0.9 * norm[i, w], k, lw=0.3, alpha=0.6)
        ax1.set_ylim(-1, len(R))
        ticks = np.linspace(0, len(R) - 1, min(len(R), 6)).round().astype(int)
        ax1.set_yticks(ticks)
        ax1.set_yticklabels([f"{plot['baz'][order][k]:.0f}°" for k in ticks], fontsize=7)

        if plot["stack_z"] is not None:
            tz = lag - plot["t_p"]
            wz = (tz >= xlim[0]) & (tz <= xlim[1])
            sz = plot["stack_z"] / max(np.max(np.abs(plot["stack_z"][wz & (lag > 0.5)])), 1e-20)
            ax2.plot(tz[wz], np.clip(sz[wz], -1.3, 1.3), color="0.3", lw=1)
        ax2.set_ylabel("Vertical\n(rel. P TWTT)", fontsize=8)
        ax2.set_yticks([])
        ax2.set_xlabel("Time relative to predicted ice two-way time (s)")
        ax2.set_xlim(*xlim)
        label_baz_ordered(ax1, "Radial ACs", len(R))
    for ax, letter in zip(axes, "abc"):
        ax.text(0.03, 0.97, letter, transform=ax.transAxes, fontsize=12, fontweight="bold",
                va="top", ha="left", zorder=25)

    fig.suptitle(title, fontsize=13, fontweight="bold", x=0.125, ha="left", y=0.952)
    manual = row.get("manual_class")
    manual = manual if isinstance(manual, str) else ""
    if manual and manual != row["auto_class"]:
        txt = f"reviewed: {manual.upper()}  (auto: {row['auto_class'].upper()}, {row.get('auto_reason', '')})"
    else:
        txt = f"auto: {row['auto_class'].upper()}  ({row.get('auto_reason', '')})"
        if manual:
            txt += f";  manual: {manual.upper()}"
    if np.isfinite(row.get("pos_frac", np.nan)):
        txt += f"\npositive in {100 * row['pos_frac']:.0f}% of resamples;  z = {row['z']:.1f};  " \
               f"pick {row['pick_dt']:+.2f} s (±{row['boot_t_std']:.2f})"
    fig.text(0.125, 0.925, txt, fontsize=8, ha="left", va="top", color=_CLASS_COLOURS.get(cls, "k"))
    Path(outfile).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return outfile

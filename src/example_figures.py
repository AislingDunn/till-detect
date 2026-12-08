"""
Station figures used in the tutorial (tutorial/rutford_tutorial.ipynb), which
read the saved receiver functions and modelling results:

    plot_rf_qc           effect of the RF selection rules (config.MODEL.rf_rules)
                         on one station: stacks of accepted and rejected RFs,
                         and every RF in back-azimuth order
    plot_model_examples  the joint-model figure (misfit surface, RF fit, ACs
                         against depth) for one or more stations, one above
                         the other
"""
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .modelling import load_results, results_file
from .plotting import _fill_wiggle, ice_phase_times, plot_station_model, station_polarity
from .receiver_functions import ladder_threshold, load_station_rfs, qc_mask

log = logging.getLogger(__name__)


def _save(fig, outfile, dpi, close):
    if outfile:
        Path(outfile).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(outfile, dpi=dpi, bbox_inches="tight")
        log.info("Saved %s", outfile)
    if close:
        plt.close(fig)


def _station(stations, name):
    m = stations["Station"] == name
    if not m.any():
        raise KeyError(f"station {name} not in the station table")
    return stations[m].iloc[0].to_dict()


def plot_model_examples(stations, base_path, names, relation, outfile=None, dpi=300, close=True,
                        polarity_table=None, a_height=2.8, b_height=1.33):
    """
    The per-station model figure (misfit surface, RF fit, ACs against depth)
    for each station in names, one above the other (panels a-c, d-f, ...).
    polarity_table (radial polarity classes) names the radial polarity under
    the R trace (no triangle, unlike the per-station modelling figures).
    a_height, b_height : heights (inches) of the misfit and RF panels; panel c
    spans both.
    """
    top_in, bottom_in, hspace = 0.544, 0.612, 0.12       # margins (inches) and gap between a and b
    axes_in = a_height + b_height + hspace * (a_height + b_height) / 2
    sub_h = axes_in + top_in + bottom_in
    fig = plt.figure(figsize=(9, sub_h * len(names)))
    subfigs = np.atleast_1d(fig.subfigures(len(names), 1, hspace=0.0))
    letters = "abcdefghijklmnopqrstuvwxyz"
    for i, (sf, name) in enumerate(zip(subfigs, names)):
        st = _station(stations, name)
        res = load_results(results_file(Path(base_path) / st["Network Name"] / name, relation))
        plot_station_model(res, st, None, fig=sf, polarity=station_polarity(polarity_table, st),
                           polarity_marker=False,      # Figure 6: class named under R, no triangle
                           show_relation=False,        # Figure 6: no mudrock/brocher tag
                           panel_labels=tuple(letters[3 * i:3 * i + 3]),
                           results_in_panel=True, tight_header=True,
                           margins=dict(top=1 - top_in / sub_h, bottom=bottom_in / sub_h),
                           height_ratios=(a_height, b_height))
    _save(fig, outfile, dpi, close)
    return fig


# ---------------------------------------------------------------------------
# Receiver-function quality control
# ---------------------------------------------------------------------------
RF_RULE_NAMES = {"snr_Z": "SNR_Z", "snr_R": "SNR_R", "snr_T": "SNR_T", "rf_p_is_max": "P largest",
                 "rf_pre_noise": "pre-P", "rf_late_max": "late", "rf_t_over_r": "T/R", "magnitude": "M",
                 "rf_amp_t0": "R(t=0)",
                 "loo_cc": "LOO cc"}


def _rule_label(col, rule, metrics=None, rules=None):
    """Short readable label for one RF rule and its threshold (unknown columns keep their name)."""
    name = RF_RULE_NAMES.get(col, col)
    if col == "magnitude_ladder":
        return f"M ≥ {ladder_threshold(metrics, rules):g} (ladder)"
    if isinstance(rule, tuple):
        lo, hi = rule
        db = col.startswith("snr")
        fmt = (lambda x: f"{x:g} dB") if db else str
        if lo is not None and hi is not None:
            return f"{lo:g} ≤ {name} ≤ {fmt(hi)}" if db else f"{lo} ≤ {name} ≤ {hi}"
        return f"{name} ≥ {fmt(lo)}" if lo is not None else f"{name} ≤ {fmt(hi)}"
    if rule is True and col in RF_RULE_NAMES:
        return name
    return f"{name} = {rule}"


def rf_rule_passes(metrics, rf_rules):
    """
    Pass/fail of every RF for each rule in rf_rules separately (one qc_mask call
    per rule), as a DataFrame with one boolean column per rule. A magnitude_ladder
    rule is evaluated at the threshold the full rule set selects.
    """
    out = {}
    for col, rule in rf_rules.items():
        if col == "magnitude_ladder":
            thr = ladder_threshold(metrics, rf_rules)
            out[col] = (metrics["magnitude"] >= thr - 1e-9).to_numpy()
            continue
        if col not in metrics:
            raise KeyError(f"RF rule column {col!r} is not in rf_metrics.csv")
        out[col] = qc_mask(metrics, {col: rule})
    return pd.DataFrame(out, index=metrics.index)


RF_RULE_INITIALS = {"snr_Z": "S", "snr_R": "S", "snr_T": "S", "rf_p_is_max": "M", "rf_pre_noise": "P",
                    "rf_late_max": "L", "rf_t_over_r": "T", "magnitude": "Mg", "magnitude_ladder": "Mg",
                    "loo_cc": "C"}


def _rule_initials(rules):
    """One short, unique tag per rule (unknown columns: first letter, numbered if repeated)."""
    out, used = {}, set()
    for col in rules:
        tag = RF_RULE_INITIALS.get(col, col[:1].upper())
        base, k = tag, 2
        while tag in used:
            tag, k = f"{base}{k}", k + 1
        used.add(tag)
        out[col] = tag
    return out


def _rf_qc_stacks(ax, time, X, accepted):
    """Stacks of all / accepted / rejected RFs with ±2 s.e. bands; returns the line handles."""
    handles = []
    for sel, name, kw in ((np.ones(len(X), bool), "all", dict(color="0.5", lw=1.0)),
                          (accepted, "accepted (modelled)", dict(color="k", lw=1.4)),
                          (~accepted, "rejected", dict(color="#e8908a", lw=1.2, ls="--"))):
        n = int(sel.sum())
        if not n:
            continue
        st = X[sel].mean(axis=0)
        if n > 1:
            se = X[sel].std(axis=0, ddof=1) / np.sqrt(n)
            ax.fill_between(time, st - 2 * se, st + 2 * se, color=kw["color"], alpha=0.25, lw=0)
        handles.append(ax.plot(time, st, **kw, label=f"{name} (n = {n})")[0])
    ax.axhline(0, color="k", lw=0.5)
    return handles


def _rf_qc_section(ax, time, X, rows, ypos, accepted, scale):
    """Accepted RFs as red/blue wiggles, rejected in grey, at the given rows."""
    for i, y in zip(rows, ypos):
        if accepted[i]:
            _fill_wiggle(ax, time, y + scale * X[i], y, lw=0.3, alpha=0.6)
        else:
            ax.plot(time, y + scale * X[i], color="0.55", lw=0.3)
            ax.fill_between(time, y, y + scale * X[i], color="0.75", alpha=0.6, lw=0)


def plot_rf_qc(sta_dir, station_label, rf_rules, xlim=(-2.0, 10.0), ice_thickness=None, outfile=None,
               dpi=300, close=True, annotate_failures=False, show_transverse=False, ice_velocities=None):
    """
    Effect of the RF selection used for the modelled stack (rf_rules =
    config.MODEL.rf_rules) on one station, panels sharing the time axis:
      a) stacks of all, accepted (the modelled stack) and rejected RFs with
         ±2 standard-error bands, and the predicted ice phases if
         ice_thickness (m) is given;
      b) every radial RF, accepted (top, red/blue fill) and rejected (grey,
         below), each group in back-azimuth order, with a common amplitude
         scale as in plot_rf_section.
    show_transverse: add the transverse RFs to the right, c) stacks (y axis
    shared with a) and d) individual RFs (same rows as b), with the radial
    amplitude scale so the two components compare directly.
    annotate_failures: label each rejected RF at the right of the record
    section(s) with the initials of the rules it fails (key below; for checking).
    Returns (fig, table): per rule, the number of RFs failing it and failing
    only it. Pass xlim=config.RF_PLOT_XLIM.
    ice_velocities: (vp, vs) of the ice in km/s for the predicted phases (default:
    ice_phase_times' 3.841 / 1.97, as the Rutford figures).
    """
    rf_rules = dict(rf_rules)
    time, R, T, metrics = load_station_rfs(sta_dir)
    passes = rf_rule_passes(metrics, rf_rules)
    accepted = passes.all(axis=1).to_numpy() if len(rf_rules) else np.ones(len(R), bool)
    full = qc_mask(metrics, rf_rules)
    assert np.array_equal(accepted, full), "per-rule passes do not reproduce qc_mask with all rules"
    labels = {c: _rule_label(c, r, metrics, rf_rules) for c, r in rf_rules.items()}
    fails = ~passes.to_numpy()
    n_fail_only = ((fails.sum(axis=1) == 1)[:, None] & fails).sum(axis=0)
    table = pd.DataFrame({"rule": [labels[c] for c in rf_rules], "column": list(rf_rules),
                          "n_failing": fails.sum(axis=0), "n_failing_only_this": n_fail_only})

    baz = metrics["back_azimuth"].to_numpy()
    acc_idx = np.flatnonzero(accepted)[np.argsort(baz[accepted], kind="stable")]
    rej_idx = np.flatnonzero(~accepted)[np.argsort(baz[~accepted], kind="stable")]
    gap = 2.0                                               # rows between the groups
    rows = np.concatenate([rej_idx, acc_idx])
    ypos = np.concatenate([np.arange(len(rej_idx)), len(rej_idx) + gap + np.arange(len(acc_idx))])
    y_split = len(rej_idx) - 0.5 + gap / 2
    y_top = ypos[-1] + 2 if len(ypos) else 1

    if show_transverse:
        fig, axes = plt.subplots(2, 2, figsize=(14, 11), sharex=True, sharey="row",
                                 gridspec_kw={"height_ratios": [1.0, 3.5], "hspace": 0.05, "wspace": 0.07})
        (ax_a, ax_c), (ax_b, ax_d) = axes
        comps = ((R, ax_a, ax_b), (T, ax_c, ax_d))
    else:
        fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(8, 11), sharex=True,
                                         gridspec_kw={"height_ratios": [1.0, 3.5], "hspace": 0.05})
        ax_c = ax_d = None
        comps = ((R, ax_a, ax_b),)
    w = (time >= xlim[0]) & (time <= xlim[1])
    stack_axes = [c[1] for c in comps]
    section_axes = [c[2] for c in comps]

    # a (c): stacks
    lim = 0.0
    for X, ax_s, _ in comps:
        handles = _rf_qc_stacks(ax_s, time, X, accepted)
        if ax_s is ax_a:
            # label, then line; rows right-aligned so the lines line up at the right
            ax_a.legend(handles=handles, loc="lower right", fontsize=7, frameon=False, markerfirst=False,
                        alignment="right", handletextpad=1.5)
        for sel in (np.ones(len(X), bool), accepted, ~accepted):
            if sel.sum():
                lim = max(lim, 1.15 * np.max(np.abs(X[sel][:, w].mean(axis=0))))
    lim = lim or 1.0
    ax_a.set_ylim(-lim, lim)
    ax_a.set_ylabel("Stack amp. (±2 s.e.)")

    # b (d): record sections, radial amplitude scale for both components
    scale = 1.5 / max(np.percentile(np.abs(R[:, w]), 99.5), 1e-12) if len(R) else 1.0
    for X, _, ax_s in comps:
        _rf_qc_section(ax_s, time, X, rows, ypos, accepted, scale)
        ax_s.axhline(y_split, color="k", lw=1.0)
        ax_s.set_xlabel("Time after P (s)")
    ticks = []
    for idx, y0 in ((rej_idx, 0), (acc_idx, len(rej_idx) + gap)):
        if len(idx):
            k = np.unique(np.linspace(0, len(idx) - 1, min(len(idx), 5)).round().astype(int))
            ticks += [(y0 + kk, f"{baz[idx[kk]]:.0f}") for kk in k]
    ax_b.set_yticks([t for t, _ in ticks])
    ax_b.set_yticklabels([l for _, l in ticks], fontsize=8)
    ax_b.set_ylim(-1.5, y_top)
    ax_b.set_ylabel("Back azimuth (°), traces in back-azimuth order")
    ax_b.set_xlim(*xlim)
    if show_transverse:
        ax_a.set_title("Radial", fontsize=11, loc="right")
        ax_c.set_title("Transverse", fontsize=11, loc="right")
        for ax in (ax_c, ax_d):
            ax.tick_params(axis="y", labelleft=False)

    if annotate_failures and (~accepted).any():
        ax_r = section_axes[-1]                     # rightmost record section
        tags = _rule_initials(rf_rules)
        cols = list(rf_rules)
        y0, y1 = ax_r.get_ylim()
        pitch_pt = ax_r.get_position().height * fig.get_figheight() * 72 / (y1 - y0)   # one row, in points
        fs = float(np.clip(0.85 * pitch_pt, 2.0, 7.0))
        for i, y in zip(rows, ypos):
            if not accepted[i]:
                why = ",".join(tags[c] for j, c in enumerate(cols) if fails[i, j])
                ax_r.text(1.005, y, why, transform=ax_r.get_yaxis_transform(), ha="left", va="center",
                          fontsize=fs, color="#b03a2e", clip_on=False)
        key = ";  ".join(f"{tags[c]} = {labels[c]}" for c in cols)
        panel = "d" if show_transverse else "b"
        ax_r.text(1.0, -0.07, f"Rejected RFs fail (right of panel {panel}):  {key}", transform=ax_r.transAxes,
                  ha="right", va="top", fontsize=7, color="#b03a2e")

    for ax in stack_axes + section_axes:          # t = 0 (P onset) in every panel
        ax.axvline(0, color="k", lw=0.6, ls="--")
    n_label_rows = 0
    if ice_thickness and accepted.any() and "ray_param_s_per_km" in metrics:
        # ice-phase markers on the radial panels; labels above panel a (never covered by data),
        # moved up a line when they would overlap the previous label
        p = float(np.nanmedian(metrics["ray_param_s_per_km"].to_numpy()[accepted]))
        fs_ph = 7
        s_per_pt = (xlim[1] - xlim[0]) / (ax_a.get_position().width * fig.get_figwidth() * 72)
        row_end = []                               # right end (s) of the last label in each row
        for name, t in ice_phase_times(ice_thickness, p, *(ice_velocities or ())).items():
            if not xlim[0] < t < xlim[1]:
                continue
            for ax in (ax_a, ax_b):
                ax.axvline(t, color="0.3", lw=0.6, ls=":")
            half = 0.5 * 0.6 * fs_ph * len(name) * s_per_pt + 0.05      # approx. half label width (s)
            r = next((k for k, end in enumerate(row_end) if t - half > end), len(row_end))
            if r == len(row_end):
                row_end.append(-np.inf)
            row_end[r] = t + half
            ax_a.annotate(name, (t, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 2 + r * (fs_ph + 2)),
                          textcoords="offset points", ha="center", va="bottom", fontsize=fs_ph, color="0.3",
                          annotation_clip=False)
        n_label_rows = len(row_end)

    letters = ((ax_a, "a"), (ax_b, "b")) + (((ax_c, "c"), (ax_d, "d")) if show_transverse else ())
    for ax, lab in letters:
        ax.text(0.02, 0.98, lab, transform=ax.transAxes, fontsize=16, fontweight="bold", va="top",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85), zorder=30)
    fig.align_ylabels((ax_a, ax_b))
    # title just above the phase labels (each row: 2 pt offset + 7 pt text + 2 pt spacing) or panel a
    above_pt = (2 + n_label_rows * 9 if n_label_rows else 0) + 3
    fig.suptitle(station_label, fontsize=13, fontweight="bold", x=ax_a.get_position().x0, ha="left",
                 y=ax_a.get_position().y1 + above_pt / 72 / fig.get_figheight(), va="bottom")
    _save(fig, outfile, dpi, close)
    return fig, table

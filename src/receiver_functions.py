"""
P-wave receiver functions: calculation, per-RF quality metrics, storage,
and threshold-based selection and stacking.

Every RF is calculated and saved, whatever its quality. Quality control
happens at stacking time with `qc_mask`, so thresholds can be changed and
their effect on the stack (and the number of RFs passing each test)
reported without recalculating anything.

Per-station output (<station_path>/RECEIVER_FUNCTIONS/)
------------------------------------------------------
    rf_data.npz         time, event_id, R, T, Z  (n_events x n_samples)
    rf_metrics.csv      events.csv columns + processing status + metrics
    rf_settings.json    settings used

Metric columns
--------------
    snr_<def>_<Z|R|T>   waveform SNR (dB) for each definition in
                        settings.snr_definitions, on the filtered data
                        before deconvolution
    rf_p_amp, rf_p_time largest positive R-RF amplitude in p_window, and its time
    rf_p_is_max         True if that P pulse is the largest |R-RF| value in the
                        modelling window (a well-behaved RF should satisfy this)
    rf_pre_noise        RMS of R-RF before onset / max |R-RF| in modelling window
                        (acausal energy indicates an unstable deconvolution)
    rf_late_max         max |R-RF| after late_window start / max in modelling window
                        (ringing)
    rf_t_over_r         RMS(T-RF) / RMS(R-RF) in the modelling window
    rf_z_peak           Z-RF amplitude at t=0 (normalisation check; ~1)
    rf_amp_t0           R-RF amplitude at t=0 / max |R-RF| in the modelling window
                        (positive = positive direct P at the onset). Not stored:
                        added by load_station_rfs from the saved RFs.
"""
import json
import logging
import time as timer
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from rf import RFStream

from .preprocess import PreprocessSettings, load_event_table, load_inventory, prepare_zrt, snr_db

log = logging.getLogger(__name__)


@dataclass
class RFSettings:
    distance_range: tuple = (30.0, 90.0)
    # Filtering before deconvolution
    highpass: float = 0.05
    highpass_corners: int = 4
    taper: float = 0.05
    sampling_rate: float | None = 40.0      # resample to this (None = keep)
    # Data window (s relative to predicted P) passed to the deconvolution
    cut: tuple = (-60.0, 100.0)
    # Multitaper deconvolution (rf package conventions)
    gauss: float = 4.0        # rf multitaper: Gaussian std in Hz (see rf docs)
    source_window: tuple = (-10.0, 30.0, 5.0)   # start, end, taper (s)
    noise_window: tuple = (-45.0, -5.0)          # fixed pre-event noise window (clear of the 5% end tapers)
    mt_K: int = 3
    mt_tband: float = 4.0
    mt_T: float = 10.0
    mt_olap: float = 0.75
    # Moveout correction (rf package RFStream.moveout, as in the original
    # scripts): every RF is stretched to one reference slowness, and the
    # synthetics are computed at that same slowness (see rf_reference_slowness).
    moveout: bool = True
    moveout_phase: str = "Ps"
    moveout_ref: float = 6.4             # s/deg (rf default; = 0.0576 s/km)
    moveout_model: str = "iasp91"        # rf model name or path to a SimpleModel file
    # Stored RF window
    save_window: tuple = (-10.0, 30.0)
    # SNR definitions: name -> (noise window, signal window), s relative to P.
    # Defaults: 10 s before vs 10 s after P (the original definition);
    # config_Rutford.py uses a 0-5 s signal window.
    snr_definitions: dict = field(default_factory=lambda: {
        "snr": ((-10.0, 0.0), (0.0, 10.0)),
        "snrlong": ((-45.0, -5.0), (0.0, 10.0)),
    })
    # Metric windows (s)
    p_window: tuple = (-0.5, 0.5)
    model_window: tuple = (-0.5, 3.5)    # matches the 3.5 s modelling window
    late_window_start: float = 5.0

    def to_json(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2, default=str))


# ---------------------------------------------------------------------------
# Single event
# ---------------------------------------------------------------------------
def filter_for_rf(st_zrt, settings):
    """Detrend, taper, high-pass, resample and cut a ZRT stream."""
    st = st_zrt.copy()
    st.detrend("demean")
    st.detrend("linear")
    st.taper(settings.taper)
    st.filter("highpass", freq=settings.highpass,
              corners=settings.highpass_corners, zerophase=True)
    if settings.sampling_rate and st[0].stats.sampling_rate != settings.sampling_rate:
        st.resample(settings.sampling_rate)
    onset = st[0].stats.onset
    st.trim(onset + settings.cut[0], onset + settings.cut[1])
    n = min(tr.stats.npts for tr in st)
    for tr in st:
        tr.data = tr.data[:n]
    return st


def compute_rf(st_zrt, settings):
    """
    Receiver functions for one event from a ZRT velocity stream that has
    rf-style stats (onset, back_azimuth, ...).

    Returns (rf_stream, snr_metrics). rf_stream holds Z, R and T RFs cut to
    settings.save_window, normalised so the Z-RF peak is 1.
    """
    st = filter_for_rf(st_zrt, settings)

    snr = {}
    for name, (nwin, swin) in settings.snr_definitions.items():
        for tr in st:
            snr[f"{name}_{tr.stats.channel[-1]}"] = snr_db(tr, nwin, swin)

    # order Z, R, T so noise and response traces line up
    order = {"Z": 0, "R": 1, "T": 2}
    st.traces.sort(key=lambda tr: order[tr.stats.channel[-1]])

    rfst = RFStream(st)
    noise = rfst.copy().trim2(*settings.noise_window, reftime="onset")
    rfst.deconvolve(
        method="multitaper", source_components="Z",
        winsrc=settings.source_window, noise=noise,
        gauss=settings.gauss, K=settings.mt_K, tband=settings.mt_tband,
        T=settings.mt_T, olap=settings.mt_olap,
    )
    if getattr(settings, "moveout", False):
        rfst.moveout(phase=settings.moveout_phase, ref=settings.moveout_ref,
                     model=settings.moveout_model)
    rfst.trim2(*settings.save_window, reftime="onset")
    return rfst, snr


def rf_time_axis(npts, delta, settings):
    return settings.save_window[0] + np.arange(npts) * delta


def rf_quality(time, r, t, z, settings):
    """Quality metrics for one event's RFs (see module docstring)."""
    def win(a, b):
        return (time >= a) & (time <= b)

    pw = win(*settings.p_window)
    mw = win(*settings.model_window)
    ref = np.max(np.abs(r[mw]))
    i = np.argmax(r[pw])
    p_amp = r[pw][i]
    rms = lambda x: float(np.sqrt(np.mean(x ** 2))) if len(x) else np.nan

    return {
        "rf_p_amp": float(p_amp),
        "rf_p_time": float(time[pw][i]),
        "rf_p_is_max": bool(p_amp > 0 and p_amp >= 0.999 * ref),
        "rf_pre_noise": rms(r[win(settings.save_window[0], -1.0)]) / ref,
        "rf_late_max": float(np.max(np.abs(r[win(settings.late_window_start,
                                                 settings.save_window[1])]))) / ref,
        "rf_t_over_r": rms(t[mw]) / rms(r[mw]),
        "rf_z_peak": float(z[np.argmin(np.abs(time))]),
    }


# ---------------------------------------------------------------------------
# One station
# ---------------------------------------------------------------------------
def process_station_rfs(sta_dir, settings, pre_settings=None, overwrite=False, debug=False):
    """
    Calculate and save RFs for every downloaded event in the distance range.

    Returns the metrics table (one row per candidate event, including events
    that failed, with the reason in `rf_status`). With debug=True the first
    failure is raised instead, with its full traceback.
    """
    pre_settings = pre_settings or PreprocessSettings()
    sta_dir = Path(sta_dir)
    out_dir = sta_dir / "RECEIVER_FUNCTIONS"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_file, metrics_file = out_dir / "rf_data.npz", out_dir / "rf_metrics.csv"

    if data_file.exists() and metrics_file.exists() and not overwrite:
        log.info("  RFs exist; skipping (use --overwrite to recalculate)")
        return pd.read_csv(metrics_file)

    events = load_event_table(sta_dir, status="ok")
    dmin, dmax = settings.distance_range
    events = events[(events["distance_deg"] >= dmin) & (events["distance_deg"] <= dmax)]
    events = events.reset_index(drop=True)
    log.info("  %d downloaded events in %g-%g deg", len(events), dmin, dmax)
    if events.empty:
        return events

    inventory = load_inventory(sta_dir)
    rows, R, T, Z, ids = [], [], [], [], []
    time = None
    t_start = timer.time()
    n_total = len(events)

    for k, (_, ev) in enumerate(events.iterrows(), 1):
        if k == 1 or k % 25 == 0 or k == n_total:
            elapsed = timer.time() - t_start
            eta = elapsed / max(k - 1, 1) * (n_total - k + 1) if k > 1 else float("nan")
            log.info("  event %d/%d (%d ok so far, %.0f s elapsed, ~%.0f s left)",
                     k, n_total, len(ids), elapsed, eta)
        rec = ev.to_dict()
        try:
            st = prepare_zrt(sta_dir, ev, inventory, pre_settings)
            rfst, snr = compute_rf(st, settings)
            rec.update(snr)

            traces = {tr.stats.channel[-1]: tr for tr in rfst}
            npts = min(tr.stats.npts for tr in rfst)
            t_axis = rf_time_axis(npts, traces["Z"].stats.delta, settings)
            if time is None:
                time = t_axis
            elif len(t_axis) != len(time):
                raise ValueError(f"RF length {len(t_axis)} != {len(time)}")

            r, t, z = (traces[c].data[:npts] for c in "RTZ")
            rec.update(rf_quality(time, r, t, z, settings))
            if not np.all(np.isfinite(r)):
                raise ValueError("non-finite RF")
            R.append(r); T.append(t); Z.append(z); ids.append(ev["event_id"])
            rec["rf_status"] = "ok"
        except Exception as exc:
            if debug:
                raise
            rec["rf_status"] = f"error:{type(exc).__name__}:{exc}"[:200]
            log.warning("  %s failed: %s", ev["event_id"], rec["rf_status"])
            log.debug("  traceback for %s", ev["event_id"], exc_info=True)
        rows.append(rec)

    metrics = pd.DataFrame(rows)
    if ids:
        np.savez_compressed(data_file, time=time, event_id=np.array(ids),
                            R=np.array(R), T=np.array(T), Z=np.array(Z))
    metrics.to_csv(metrics_file, index=False)
    settings.to_json(out_dir / "rf_settings.json")
    log.info("  %d RFs saved, %d failed", len(ids), len(metrics) - len(ids))
    failed = metrics.loc[metrics["rf_status"] != "ok", "rf_status"]
    if len(failed):
        log.info("  failure reasons:\n%s", failed.value_counts().to_string())
    return metrics


# ---------------------------------------------------------------------------
# Loading, QC and stacking
# ---------------------------------------------------------------------------
def rf_reference_slowness(sta_dir):
    """
    Reference slowness (s/km) the station's saved RFs were moveout-corrected
    to, from rf_settings.json; None if they were not corrected.
    """
    f = Path(sta_dir) / "RECEIVER_FUNCTIONS" / "rf_settings.json"
    try:
        saved = json.loads(f.read_text())
    except (OSError, ValueError):
        return None
    if not saved.get("moveout"):
        return None
    from rf.util import DEG2KM
    return float(saved.get("moveout_ref", 6.4)) / DEG2KM


def load_station_rfs(sta_dir):
    """
    Returns (time, R, T, metrics), with metrics restricted to successful RFs
    and in the same row order as R and T.

    If the RFs were moveout-corrected, "ray_param_s_per_km" is set to the
    reference slowness (the effective slowness of every corrected RF), so
    stacks, predicted phase times and the synthetics all use it. The event's
    own value is kept in "ray_param_s_per_km_event".
    """
    out_dir = Path(sta_dir) / "RECEIVER_FUNCTIONS"
    d = np.load(out_dir / "rf_data.npz")
    metrics = pd.read_csv(out_dir / "rf_metrics.csv")
    metrics = metrics.set_index("event_id").loc[d["event_id"]].reset_index()
    if "rf_amp_t0" not in metrics:                 # computed from the saved RFs (no recalculation)
        mw = (d["time"] >= -0.5) & (d["time"] <= 3.5)   # RFSettings.model_window default
        ref = np.max(np.abs(d["R"][:, mw]), axis=1)
        i0 = int(np.argmin(np.abs(d["time"])))
        metrics["rf_amp_t0"] = d["R"][:, i0] / np.where(ref > 0, ref, np.nan)
    p_ref = rf_reference_slowness(sta_dir)
    if p_ref is not None and "ray_param_s_per_km" in metrics:
        metrics["ray_param_s_per_km_event"] = metrics["ray_param_s_per_km"]
        metrics["ray_param_s_per_km"] = p_ref
    return d["time"], d["R"], d["T"], metrics


def qc_mask(metrics, rules, base_mask=None):
    """
    Boolean mask of RFs (or events) passing all rules.

    rules : dict  column -> (min, max) (either may be None)
                  or column -> value for exact matches (e.g. True)
                  or "magnitude_ladder" -> {"thresholds": (5.8, 5.7, ..., 5.0),
                                            "min_events": 50}
    Example: {"snr_Z": (5, None), "rf_p_is_max": True, "rf_pre_noise": (None, 0.3)}

    magnitude_ladder keeps events with magnitude >= the HIGHEST threshold for
    which at least min_events rows (within base_mask, if given) pass all the
    other rules; if none reaches min_events, the lowest threshold is used.
    """
    rules = dict(rules or {})
    ladder = rules.pop("magnitude_ladder", None)
    mask = np.ones(len(metrics), dtype=bool)
    for col, rule in rules.items():
        vals = metrics[col]
        if isinstance(rule, tuple):
            lo, hi = rule
            if lo is not None:
                mask &= (vals >= lo).to_numpy()
            if hi is not None:
                mask &= (vals <= hi).to_numpy()
        else:
            mask &= (vals == rule).to_numpy()
    if ladder is not None:
        thr = _ladder_choice(metrics, mask if base_mask is None else mask & np.asarray(base_mask), ladder)
        mask &= (metrics["magnitude"] >= thr - 1e-9).to_numpy()
    return mask


def _ladder_choice(metrics, passing, ladder):
    thresholds = sorted(ladder["thresholds"], reverse=True)
    mags = metrics["magnitude"].to_numpy(float)
    for thr in thresholds:
        if int(np.sum(passing & (mags >= thr - 1e-9))) >= ladder["min_events"]:
            return float(thr)
    return float(thresholds[-1])


def ladder_threshold(metrics, rules, base_mask=None):
    """Magnitude threshold a magnitude_ladder rule selects (NaN if the rules have none)."""
    rules = dict(rules or {})
    ladder = rules.pop("magnitude_ladder", None)
    if ladder is None:
        return float("nan")
    passing = qc_mask(metrics, rules)
    if base_mask is not None:
        passing &= np.asarray(base_mask)
    return _ladder_choice(metrics, passing, ladder)


def apply_qc(time, R, metrics, rules, loo_window=(-0.5, 3.5)):
    """
    qc_mask plus optional leave-one-out correlation.

    If rules contain "loo_cc", each RF is correlated with the stack of the
    other RFs that pass all the remaining rules, and that rule is then
    applied. Returns (mask, metrics) where metrics gains a loo_cc column.
    """
    rules = dict(rules)
    loo_rule = rules.pop("loo_cc", None)
    mask = qc_mask(metrics, rules)
    if loo_rule is not None:
        metrics = metrics.copy()
        metrics["loo_cc"] = loo_correlation(R, time, loo_window, mask)
        mask &= qc_mask(metrics, {"loo_cc": loo_rule})
    return mask, metrics


def qc_report(metrics, rules):
    """Number of RFs remaining after each rule is applied in turn."""
    out = [("all RFs", len(metrics))]
    applied = {}
    for col, rule in rules.items():
        applied[col] = rule
        out.append((f"{col} {rule}", int(qc_mask(metrics, applied).sum())))
    return pd.DataFrame(out, columns=["rule", "n_remaining"])


def stack_rfs(rfs, mask=None):
    """Linear stack (mean) of the selected RFs."""
    rfs = rfs if mask is None else rfs[mask]
    return rfs.mean(axis=0) if len(rfs) else None


def loo_correlation(rfs, time, window=(-0.5, 3.5), mask=None):
    """
    Correlation of each RF with the stack of all the others (leave-one-out)
    in the given window. Returned for every RF; only RFs in `mask` contribute
    to the reference stacks.
    """
    mask = np.ones(len(rfs), bool) if mask is None else np.asarray(mask)
    w = (time >= window[0]) & (time <= window[1])
    x = rfs[:, w]
    total, n = x[mask].sum(axis=0), mask.sum()
    cc = np.full(len(rfs), np.nan)
    for i in range(len(rfs)):
        ref = (total - x[i]) / (n - 1) if mask[i] else total / n
        if n - mask[i] < 1:
            continue
        cc[i] = np.corrcoef(x[i], ref)[0, 1]
    return cc

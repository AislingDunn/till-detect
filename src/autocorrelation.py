"""
Teleseismic P-wave coda autocorrelation (after Pham & Tkalcic, 2017, 2018, and their
code https://github.com/tsonpham/PCodaAutocorrelation), and
ice thickness from the vertical autocorrelation with a bootstrap pick
uncertainty (manuscript Eq. 2; see the section at the end of this module).

Per event and component: spectral whitening -> autocorrelation -> taper ->
band-pass -> taper. Per station: phase-weighted stack. No SNR rejection is
applied; SNR is stored for every event so it can be explored later, as for
the receiver functions.

Distance ranges
---------------
ACs are calculated for every range in settings.compute_ranges, but stacks
and the main figures use settings.distance_ranges (manuscript: vertical
30-90 and 120-180 deg; radial 30-90 deg only). Saving the extra radial ACs
allows the effect of the 120-180 deg events to be tested.

Per-station output (<station_path>/AUTOCORRELATIONS/)
----------------------------------------------------
    ac_data.npz       lag, event_id_Z, Z, event_id_R, R (each n_events x n_lags)
    ac_metrics.csv    one row per candidate event: geometry, status, SNR
    ac_stacks.npz     lag, stack_Z, stack_R, coherence_Z, coherence_R, n_Z, n_R
    ac_settings.json  settings used
"""
import json
import logging
import time as timer
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve, hilbert

from .preprocess import PreprocessSettings, load_event_table, load_inventory, prepare_zrt, snr_db
from .receiver_functions import qc_mask

log = logging.getLogger(__name__)


@dataclass
class ACSettings:
    # Ranges used in the stacks and main figures
    distance_ranges: dict = field(default_factory=lambda: {
        "Z": ((30.0, 90.0), (120.0, 180.0)),
        "R": ((30.0, 90.0),),
    })
    # Ranges for which ACs are calculated and saved (a superset, so stacks
    # with other ranges can be compared without recalculating)
    compute_ranges: dict = field(default_factory=lambda: {
        "Z": ((30.0, 90.0), (120.0, 180.0)),
        "R": ((30.0, 90.0), (120.0, 180.0)),
    })
    window: tuple = (-10.0, 100.0)           # s relative to predicted P
    sampling_rate: float | None = 40.0       # resample to this (None = keep)
    # Spectral whitening width (Hz) per component (manuscript: Z 0.5, R 1.0).
    # "auto": set per station from the expected ice thickness H (Pham &
    # Tkalcic, 2018): Z = Vp / 2H, R = Vp / 4H, rounded to whitening_round.
    whitening_width: dict = field(default_factory=lambda: {"Z": 0.5, "R": 1.0})
    whitening_vp: float = 3841.0             # m/s, for "auto"
    whitening_round: float = 0.2             # Hz, for "auto" (also the minimum width)
    # "auto" radial width: "ice" = Vp / 4H rounded (above); "half_vertical" = half the
    # resolved vertical width (continental, 2026-11-30)
    whitening_radial: str = "ice"
    # Autocorrelation routine (2026-11-30):
    #   "current"   : demean + linear detrend, one-sided spectrum smoothed with mirrored ends
    #                 (default; results as before)
    #   "published" : exactly the published compute_auto / spectral_whitening (as in
    #                 SUBGLACIAL_SEDIMENT/SCRIPTS/autocorrelation_functions.py): no detrend,
    #                 two-sided spectrum smoothed by a boxcar (fftconvolve "same"), bins with
    #                 weight < 1e-10 zeroed, and the one-sided part taken as [N-1:2N] of the
    #                 shifted spectrum, i.e. starting one bin below 0 Hz, as published
    ac_routine: str = "current"
    bandpass: tuple = (1.0, 5.0)
    bandpass_corners: int = 4
    taper_s: float = 0.5                     # post-autocorrelation taper length
    max_lag: float = 10.0                    # stored lag range (s)
    pws_order: float = 1.0                   # phase-weighted stack exponent
    # SNR (dB), noise / signal windows (s relative to P), stored per event as
    #   snr_<Z|R>     : waveform after preprocessing, before band-pass (manuscript)
    #   snrband_<Z|R> : same windows, 1-5 Hz band-passed (the AC band)
    snr_windows: tuple = ((-10.0, 0.0), (0.0, 10.0))
    # Event selection for the saved stacks (ac_stacks.npz), applied per EVENT
    # to the metrics table: an event that passes contributes its Z AC and, if
    # in the radial distance range, its R AC. e.g. {"snr_Z": (5.0, None)}
    stack_rules: dict = field(default_factory=dict)

    def to_json(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2, default=str))


def resolve_whitening(settings, ice_thickness):
    """
    Settings with numeric whitening widths: components set to "auto" get
    Vp / 2H (vertical) or Vp / 4H (radial), rounded to settings.whitening_round.
    Returns settings unchanged if no component is "auto".
    """
    from dataclasses import replace
    ww = dict(settings.whitening_width)
    if not any(v == "auto" for v in ww.values()):
        return settings
    if ice_thickness is None or not np.isfinite(ice_thickness) or ice_thickness <= 0:
        raise ValueError("whitening_width 'auto' needs an expected ice thickness")
    r = settings.whitening_round
    for c, factor in (("Z", 2.0), ("R", 4.0)):
        if ww.get(c) == "auto":
            ww[c] = round(float(max(r, round(settings.whitening_vp / (factor * ice_thickness) / r) * r)), 6)
    if (getattr(settings, "whitening_radial", "ice") == "half_vertical"
            and dict(settings.whitening_width).get("R") == "auto" and isinstance(ww.get("Z"), (int, float))):
        ww["R"] = round(float(ww["Z"]) / 2.0, 6)
    return replace(settings, whitening_width=ww)


def station_ac_settings(settings, sta_dir):
    """
    Settings as used for this station's saved ACs: "auto" whitening widths are
    replaced by the values stored in AUTOCORRELATIONS/ac_settings.json, so
    synthetic ACs are processed exactly like the data.
    """
    from dataclasses import replace
    if not any(v == "auto" for v in settings.whitening_width.values()):
        return settings
    f = Path(sta_dir) / "AUTOCORRELATIONS" / "ac_settings.json"
    saved = json.loads(f.read_text())["whitening_width"]
    ww = {c: (float(saved[c]) if v == "auto" else v) for c, v in settings.whitening_width.items()}
    return replace(settings, whitening_width=ww)


# ---------------------------------------------------------------------------
# Core operations
# ---------------------------------------------------------------------------
def _moving_average(x, n):
    """Centred moving average, mirrored at the ends to avoid edge effects."""
    pad = n // 2
    xp = np.pad(x, pad, mode="reflect")
    return fftconvolve(xp, np.ones(n) / n, mode="same")[pad:pad + len(x)]


def whitened_spectrum(data, delta, width_hz):
    """
    One-sided spectrum (zero-padded to 2N) divided by its running-average
    amplitude over width_hz.
    """
    n = len(data)
    spec = np.fft.rfft(data, 2 * n)
    df = 1.0 / (2 * n * delta)
    win = int(0.5 * width_hz / df) * 2 + 1
    amp = _moving_average(np.abs(spec), win)
    amp = np.maximum(amp, 1e-10 * amp.max())
    return spec / amp


def autocorrelate(data, delta, width_hz, routine="current"):
    """Autocorrelation of the whitened trace, lags 0..(N-1)*delta (routine: ACSettings.ac_routine)."""
    if routine == "published":
        spec = published_whitened_spectrum(data, delta, width_hz)
    elif routine == "current":
        spec = whitened_spectrum(data, delta, width_hz)
    else:
        raise ValueError(f"unknown ac_routine {routine!r}")
    return np.fft.irfft(np.abs(spec) ** 2)[: len(data)]


def published_whitened_spectrum(data, delta, width_hz):
    """
    spectral_whitening() of the published autocorrelation code, unchanged: two-sided
    spectrum (zero-padded to 2N, fftshift-ed) divided by its boxcar-smoothed amplitude,
    returned as elements [N-1:2N] of the shifted array (as published).
    """
    n = len(data)
    carr = np.fft.fftshift(np.fft.fft(data, 2 * n))
    spec_step = (0.5 / delta) / n
    if width_hz is not None:
        winlen = int(0.5 * width_hz / spec_step) * 2 + 1
        weight = fftconvolve(np.abs(carr), np.ones(winlen) / winlen, "same")
        carr = carr / weight
        carr[weight < 1e-10] = 0
    return carr[n - 1:2 * n]


def compute_ac(tr, settings, component):
    """
    Autocorrelation of one prepared trace (an ObsPy Trace already cut to the
    analysis window). Returns an ObsPy Trace of lags 0..max_lag.
    """
    tr = tr.copy()
    routine = getattr(settings, "ac_routine", "current")
    if routine != "published":                  # the published compute_auto does not detrend
        tr.detrend("demean")
        tr.detrend("linear")
    tr.data = autocorrelate(tr.data.astype(float), tr.stats.delta,
                            settings.whitening_width[component], routine)
    frac = settings.taper_s / (tr.stats.npts * tr.stats.delta)
    tr.taper(type="cosine", max_percentage=frac)
    tr.filter("bandpass", freqmin=settings.bandpass[0], freqmax=settings.bandpass[1],
              corners=settings.bandpass_corners, zerophase=True)
    tr.taper(type="cosine", max_percentage=frac)
    n = int(round(settings.max_lag / tr.stats.delta)) + 1
    tr.data = tr.data[:n]
    return tr


def phase_weighted_stack(acs, order=1.0):
    """
    Phase-weighted stack (Schimmel & Paulssen, 1997).
    Returns (stack, coherence) where coherence is |mean unit phasor|.
    """
    acs = np.asarray(acs, float)
    if len(acs) == 0:
        return None, None
    analytic = hilbert(acs, axis=1)
    mag = np.abs(analytic)
    phasor = np.divide(analytic, mag, out=np.zeros_like(analytic), where=mag > 0)
    coherence = np.abs(phasor.mean(axis=0))
    return acs.mean(axis=0) * coherence ** order, coherence


def in_ranges(distance, ranges):
    return any(lo <= distance <= hi for lo, hi in ranges)


# ---------------------------------------------------------------------------
# One station
# ---------------------------------------------------------------------------
def process_station_acs(sta_dir, settings, pre_settings=None, overwrite=False, debug=False):
    """Autocorrelations for every downloaded event in the component's distance ranges."""
    pre_settings = pre_settings or PreprocessSettings()
    sta_dir = Path(sta_dir)
    out_dir = sta_dir / "AUTOCORRELATIONS"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_file, metrics_file = out_dir / "ac_data.npz", out_dir / "ac_metrics.csv"

    if data_file.exists() and metrics_file.exists() and not overwrite:
        log.info("  ACs exist; skipping calculation (use --overwrite to recalculate)")
        return pd.read_csv(metrics_file)

    events = load_event_table(sta_dir, status="ok")
    all_ranges = [r for rs in settings.compute_ranges.values() for r in rs]
    events = events[events["distance_deg"].apply(lambda d: in_ranges(d, all_ranges))]
    events = events.reset_index(drop=True)
    log.info("  %d downloaded events in AC distance ranges", len(events))
    if events.empty:
        return events

    inventory = load_inventory(sta_dir)
    acs = {"Z": [], "R": []}
    ids = {"Z": [], "R": []}
    rows, lag = [], None
    t_start = timer.time()

    for k, (_, ev) in enumerate(events.iterrows(), 1):
        if k == 1 or k % 25 == 0 or k == len(events):
            log.info("  event %d/%d (Z %d, R %d so far, %.0f s elapsed)",
                     k, len(events), len(ids["Z"]), len(ids["R"]), timer.time() - t_start)
        rec = ev.to_dict()
        comps = [c for c in ("Z", "R") if in_ranges(ev["distance_deg"], settings.compute_ranges[c])]
        for c in ("Z", "R"):
            rec[f"use_{c}"] = in_ranges(ev["distance_deg"], settings.distance_ranges[c])
        try:
            st = prepare_zrt(sta_dir, ev, inventory, pre_settings)
            if settings.sampling_rate and st[0].stats.sampling_rate != settings.sampling_rate:
                st.detrend("demean")
                st.taper(0.05)
                st.resample(settings.sampling_rate)
            onset = st[0].stats.onset
            st.trim(onset + settings.window[0], onset + settings.window[1])

            for c in ("Z", "R"):          # SNR for both, whatever the range
                tr = st.select(component=c)[0].copy()
                tr.detrend("demean")
                rec[f"snr_{c}"] = snr_db(tr, *settings.snr_windows)
                band = tr.copy().filter("bandpass", freqmin=settings.bandpass[0],
                                        freqmax=settings.bandpass[1], corners=4, zerophase=True)
                rec[f"snrband_{c}"] = snr_db(band, *settings.snr_windows)

            for c in comps:
                tr = st.select(component=c)[0]
                ac = compute_ac(tr, settings, c)
                if lag is None:
                    lag = np.arange(ac.stats.npts) * ac.stats.delta
                if ac.stats.npts != len(lag) or not np.all(np.isfinite(ac.data)):
                    raise ValueError(f"bad AC for {c} (npts {ac.stats.npts})")
                acs[c].append(ac.data)
                ids[c].append(ev["event_id"])
            rec["ac_status"] = "ok"
        except Exception as exc:
            if debug:
                raise
            rec["ac_status"] = f"error:{type(exc).__name__}:{exc}"[:200]
            log.warning("  %s failed: %s", ev["event_id"], rec["ac_status"])
        rows.append(rec)

    metrics = pd.DataFrame(rows)
    if lag is not None:
        np.savez_compressed(data_file, lag=lag,
                            event_id_Z=np.array(ids["Z"]), Z=np.array(acs["Z"]),
                            event_id_R=np.array(ids["R"]), R=np.array(acs["R"]))
    metrics.to_csv(metrics_file, index=False)
    if lag is not None:
        save_station_stacks(sta_dir, settings)
    settings.to_json(out_dir / "ac_settings.json")
    log.info("  %d vertical and %d radial ACs saved", len(ids["Z"]), len(ids["R"]))
    failed = metrics.loc[metrics["ac_status"] != "ok", "ac_status"]
    if len(failed):
        log.info("  failure reasons:\n%s", failed.value_counts().to_string())
    return metrics


# ---------------------------------------------------------------------------
# Loading and stacking
# ---------------------------------------------------------------------------
def load_station_acs(sta_dir):
    """
    Returns (lag, data, metrics) where data = {"Z": (ids, array), "R": (ids, array)}
    and metrics is indexed by event_id.
    """
    out_dir = Path(sta_dir) / "AUTOCORRELATIONS"
    d = np.load(out_dir / "ac_data.npz")
    metrics = pd.read_csv(out_dir / "ac_metrics.csv").set_index("event_id")
    data = {c: (d[f"event_id_{c}"], d[c]) for c in ("Z", "R")}
    return d["lag"], data, metrics


def resolve_ac_rules(data, metrics, rules):
    """
    Replace a magnitude_ladder rule by a fixed {"magnitude": (threshold, None)}.

    The threshold is chosen on the VERTICAL events (vertical ACs within the
    vertical distance ranges, column use_Z) passing the other rules, so the
    vertical and radial stacks use the same events, as for the other rules.
    """
    if not rules or "magnitude_ladder" not in rules:
        return rules
    from .receiver_functions import ladder_threshold
    ids = data["Z"][0]
    rows = metrics.loc[ids].reset_index() if len(ids) else metrics.iloc[:0].reset_index()
    base = rows["use_Z"].astype(bool).to_numpy() if "use_Z" in rows else None
    thr = ladder_threshold(rows, rules, base) if len(rows) else float(min(rules["magnitude_ladder"]["thresholds"]))
    out = {k: v for k, v in rules.items() if k != "magnitude_ladder"}
    lo = out.get("magnitude", (None, None))[0]
    out["magnitude"] = (thr if lo is None else max(lo, thr), out.get("magnitude", (None, None))[1])
    return out


def select_acs(data, metrics, comp, ranges, rules=None):
    """
    ACs of one component whose events lie in the given distance ranges and
    (if rules are given) pass the event rules, e.g. {"snr_Z": (5, None)}.
    Rules are evaluated per event, so a vertical-SNR rule also selects the
    radial ACs of the same events (a magnitude_ladder is resolved on the
    vertical events, see resolve_ac_rules).
    """
    ids, arr = data[comp]
    if len(ids) == 0:
        return ids, arr
    rules = resolve_ac_rules(data, metrics, rules)
    rows = metrics.loc[ids]
    keep = np.array([in_ranges(d, ranges) for d in rows["distance_deg"]], bool)
    if rules:
        keep &= qc_mask(rows.reset_index(), rules)
    return ids[keep], arr[keep]


def save_station_stacks(sta_dir, settings):
    """Write ac_stacks.npz using settings.distance_ranges and settings.stack_rules."""
    lag, data, metrics = load_station_acs(sta_dir)
    rules = resolve_ac_rules(data, metrics, settings.stack_rules)
    out = {"lag": lag, "stack_rules": json.dumps(settings.stack_rules),
           "magnitude_threshold": (rules["magnitude"][0] if "magnitude_ladder" in (settings.stack_rules or {})
                                   else np.nan)}
    for c in ("Z", "R"):
        ids, arr = select_acs(data, metrics, c, settings.distance_ranges[c], rules)
        stack, coh = phase_weighted_stack(arr, settings.pws_order)
        out[f"stack_{c}"] = stack if stack is not None else np.full_like(lag, np.nan)
        out[f"coherence_{c}"] = coh if coh is not None else np.full_like(lag, np.nan)
        out[f"n_{c}"] = len(ids)
        out[f"event_id_{c}"] = ids
    np.savez(Path(sta_dir) / "AUTOCORRELATIONS" / "ac_stacks.npz", **out)


# ---------------------------------------------------------------------------
# Ice thickness from the vertical autocorrelation (bootstrap pick uncertainty)
# ---------------------------------------------------------------------------
# Ice thickness from the vertical autocorrelation, with a bootstrap travel-time
# uncertainty.
# 
# Method (per station)
# --------------------
# 1. Vertical ACs that enter the saved stack (AC distance ranges + stack rules).
# 2. Expected P two-way time from radar: t_radar = 2 H_radar / Vp.
# 3. Pick: the most negative value of the phase-weighted stack within
#    settings.window of t_radar, refined to sub-sample precision by fitting a
#    parabola through the minimum and its two neighbours.
# 4. Bootstrap: resample the events with replacement n_bootstrap times,
#    re-stack and re-pick. delta_t = standard deviation of the bootstrap picks
#    (percentiles are also reported).
# 5. Ice thickness Z_AC = Vp t / 2 with the manuscript's Eq. 2:
#        delta_Z = Z_AC * sqrt((delta_t / t)^2 + (delta_v / Vp)^2)

@dataclass
class ACThicknessSettings:
    vp: float = 3841.0              # m/s
    dvp: float = 15.0               # m/s, uncertainty on Vp (active-source seismics)
    window: tuple = (-0.2, 0.4)     # s around the radar-predicted P two-way time
    n_bootstrap: int = 1000
    interval: tuple = (2.5, 97.5)   # bootstrap percentiles reported
    subsample: bool = True          # parabolic refinement of the pick
    min_events: int = 5
    seed: int = 42
    # delta_t for stations with too few events to bootstrap (< min_events):
    #   "mean"   - mean delta_t of the bootstrapped stations
    #   "median" - median delta_t of the bootstrapped stations
    #   "scaled" - median of (delta_t * sqrt(n)) over bootstrapped stations,
    #              divided by sqrt(n) of the station (noise ~ 1/sqrt(n))
    #   None     - leave the uncertainty blank
    few_event_dt: str | None = "mean"


def pick_trough(lag, stack, t_expected, window, subsample=True):
    """Time of the most negative stack value within window of t_expected."""
    idx = np.nonzero((lag >= t_expected + window[0]) & (lag <= t_expected + window[1]))[0]
    if len(idx) == 0:
        return np.nan
    i = idx[np.argmin(stack[idx])]
    if not subsample or i == 0 or i == len(stack) - 1:
        return float(lag[i])
    y0, y1, y2 = stack[i - 1], stack[i], stack[i + 1]
    denom = y0 - 2 * y1 + y2
    shift = 0.5 * (y0 - y2) / denom if denom != 0 else 0.0
    return float(lag[i] + np.clip(shift, -0.5, 0.5) * (lag[1] - lag[0]))


def thickness_uncertainty(t, dt, vp, dvp):
    """Manuscript Eq. 2: delta_Z = Z sqrt((dt/t)^2 + (dv/v)^2), Z = v t / 2."""
    z = vp * t / 2.0
    return z, z * np.sqrt((dt / t) ** 2 + (dvp / vp) ** 2)


def pick_ice_thickness(sta_dir, radar_thickness, ac_settings, s):
    """
    Bootstrap pick of the vertical ice-bed reflection for one station.
    Returns a dict of results (NaN where not possible).
    """
    lag, data, metrics = load_station_acs(sta_dir)
    ids, Z = select_acs(data, metrics, "Z", ac_settings.distance_ranges["Z"], ac_settings.stack_rules)
    t_radar = 2.0 * radar_thickness / s.vp
    out = {"n_Z": len(ids), "t_radar": t_radar, "pick_t": np.nan, "pick_t_boot_mean": np.nan,
           "pick_t_std": np.nan, "pick_t_lo": np.nan, "pick_t_hi": np.nan,
           "ac_thickness": np.nan, "ac_thickness_unc": np.nan, "ac_thickness_unc_t_only": np.nan,
           "thickness_diff": np.nan, "pick_at_window_edge": False}
    if len(ids) == 0:
        out["pick_note"] = "no vertical ACs pass the stack rules"
        return out

    stack, _ = phase_weighted_stack(Z, ac_settings.pws_order)
    t = pick_trough(lag, stack, t_radar, s.window, s.subsample)
    edge = (t - t_radar <= s.window[0] + 0.025) or (t - t_radar >= s.window[1] - 0.025)

    if len(ids) < s.min_events:
        # pick the stack, but too few events for a meaningful bootstrap
        z = s.vp * t / 2.0
        out.update(pick_t=t, ac_thickness=z, thickness_diff=z - radar_thickness,
                   pick_at_window_edge=bool(edge),
                   pick_note=f"only {len(ids)} vertical ACs: no bootstrap uncertainty")
        return out

    rng = np.random.default_rng(s.seed)
    boots = np.empty(s.n_bootstrap)
    for b in range(s.n_bootstrap):
        bs, _ = phase_weighted_stack(Z[rng.integers(0, len(Z), len(Z))], ac_settings.pws_order)
        boots[b] = pick_trough(lag, bs, t_radar, s.window, s.subsample)
    dt = float(np.nanstd(boots))
    lo, hi = np.nanpercentile(boots, s.interval)

    z, dz = thickness_uncertainty(t, dt, s.vp, s.dvp)
    out.update(pick_t=t, pick_t_boot_mean=float(np.nanmean(boots)), pick_t_std=dt,
               pick_t_lo=float(lo), pick_t_hi=float(hi),
               ac_thickness=z, ac_thickness_unc=dz,
               ac_thickness_unc_t_only=z * dt / t,
               thickness_diff=z - radar_thickness, pick_at_window_edge=bool(edge),
               pick_note="pick at edge of search window" if edge else "")
    return out


def load_ac_thickness(config, csv=None):
    """
    The study's vertical-AC thickness table (one vertical_ac_thickness.csv per
    network, src/tables.py), with the few-event uncertainty filled from all the
    study's bootstrapped stations (fill_few_event_uncertainty), as when it was
    one table. Empty DataFrame if no network has it yet.
    """
    from .tables import read_table
    t = read_table(config, "ac_thickness", csv=csv)
    if len(t) and "pick_t_std" in t:
        t = fill_few_event_uncertainty(t, config.AC_THICKNESS)
    return t


def fill_few_event_uncertainty(table, s):
    """
    Assign delta_t (and Eq. 2 delta_Z) to picks made from fewer than
    s.min_events ACs, using the bootstrapped stations (settings.few_event_dt).
    Adds dt_source: "bootstrap", the rule used, or "" (no pick).
    """
    t = table.copy()
    boot = t["pick_t_std"].notna() & (t["n_Z"] >= s.min_events)
    t["dt_source"] = np.where(boot, "bootstrap", "")
    need = t["pick_t"].notna() & ~boot
    if not need.any() or s.few_event_dt is None or not boot.any():
        return t
    ref = t.loc[boot]
    if s.few_event_dt == "mean":
        dt = pd.Series(ref["pick_t_std"].mean(), index=t.index[need])
        label = f"mean of {boot.sum()} bootstrapped stations"
    elif s.few_event_dt == "median":
        dt = pd.Series(ref["pick_t_std"].median(), index=t.index[need])
        label = f"median of {boot.sum()} bootstrapped stations"
    elif s.few_event_dt == "scaled":
        k = float(np.median(ref["pick_t_std"] * np.sqrt(ref["n_Z"])))
        dt = k / np.sqrt(t.loc[need, "n_Z"].clip(lower=1))
        label = f"scaled 1/sqrt(n) from {boot.sum()} bootstrapped stations"
    else:
        raise ValueError(f"unknown few_event_dt {s.few_event_dt!r}")
    t.loc[need, "pick_t_std"] = dt
    z, dz = thickness_uncertainty(t.loc[need, "pick_t"], dt, s.vp, s.dvp)
    t.loc[need, "ac_thickness_unc"] = dz
    t.loc[need, "ac_thickness_unc_t_only"] = z * dt / t.loc[need, "pick_t"]
    t.loc[need, "dt_source"] = label
    return t

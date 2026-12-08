"""
Joint receiver function / vertical autocorrelation modelling of a single
subglacial layer beneath the ice.

Two modes (settings.ice_mode)
-----------------------------
    "fixed" : ice thickness is known (radar, e.g. Rutford) and the grid is
              layer Vs x layer thickness H (2 parameters).
    "free"  : ice thickness is a third grid parameter (continental study).
              The ice search range spans Bedmap3 +/- uncertainty,
              BedMachine +/- uncertainty and the provisional AC ice
              thickness (ice_search_range()), with settings.ice_n values.

Design
------
1. For each station, a LIBRARY of synthetics is computed once: for every
   grid model, the radial RF and the vertical autocorrelation, processed to
   match the observations:
     * RF  : spectral division of PyRaysum R by Z, then the same Gaussian
             low-pass as the rf multitaper deconvolution (settings.gauss).
             Filters applied to both components before deconvolution cancel.
     * AC  : the PyRaysum vertical trace (no random source) passed through the
             SAME compute_ac() used for the data (whitening width, taper,
             band-pass from the AC settings), on a trace of the same length.
   Synthetics use the RF moveout reference slowness (median ray parameter if
   the RFs are not moveout-corrected), separately for the RF
   events and for the vertical-AC events.
2. Misfits for any observed stack are then array operations, so RF-only,
   AC-only and joint misfit surfaces, weighting tests and bootstrap
   resampling are cheap.

Layer Vp and density come from Vs via settings.vp_relation:
    "mudrock" : Vp = 1.16 Vs + 1.36 km/s (Castagna et al., 1985),
                rho = 1.741 Vp^0.25 g/cc (Gardner et al., 1974)
    "brocher" : Vp(Vs) and rho(Vp) of Brocher (2005)

Per-station output (<station>/MODELLING/)
----------------------------------------
    library_<relation>.npz   synthetics (reused unless settings change)
    results_<relation>.npz   misfit grids, best models, uncertainty, data
                             (grids are (Vs, H) in fixed mode and
                             (Vs, H, ice) in free mode)
"""
import hashlib
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
import dataclasses
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import Trace
from scipy import ndimage as ndi
from scipy.optimize import curve_fit

from .autocorrelation import (compute_ac, load_station_acs, phase_weighted_stack,
                              resolve_ac_rules, select_acs, station_ac_settings)
from .receiver_functions import ladder_threshold, load_station_rfs, qc_mask

log = logging.getLogger(__name__)


@dataclass
class ModelSettings:
    vp_relation: str = "mudrock"                 # "mudrock" or "brocher"
    vs_grid: tuple = (0.05, 3.0, 0.05)           # km/s: start, stop, step (inclusive)
    h_grid: tuple = (0.0, 500.0, 10.0)           # m: start, stop, step (inclusive)
    # "step": grids are (start, stop, step); "count": (start, stop, n values)
    grid_spacing: str = "step"
    # Ice thickness: "fixed" (radar; 2 parameters) or "free" (3 parameters)
    ice_mode: str = "fixed"
    ice_n: int = 20                              # free: number of ice thickness values
    ice_ac_vp: tuple = (3710.0, 3910.0)          # free: Vp range (m/s) turning the provisional
                                                 # AC two-way time into a thickness range
    ice_ac_extra_below_rule: str = "always"      # free: "always" apply ice_ac_extra_below (default), or
                                                 # "if_disagree" = only if the AC range (ice_ac_vp) overlaps
                                                 # none of the products' thickness +/- uncertainty ranges
    ice_ac_extra_below: float = 300.0            # free: lower the AC bound by this (m), as
                                                 # sediment makes the AC overestimate ice
    ice_grids: tuple | None = None               # free: products (config.ICE_GRIDS names) in the
                                                 # ice range; None = all of them
    # Extend the layer-thickness grid if the best model is at its maximum
    h_extend: bool = False
    h_extend_by: float = 500.0                   # m added per extension
    h_extend_max: float = 3000.0                 # m, never beyond this
    h_extend_tol: int = 1                        # "at the maximum" = within this many cells
    # Expanding search (off by default; continental): start with layer thickness up to
    # h_stages[0]; whenever the best model or its 5% misfit contour reaches the top of the
    # thickness grid, extend it to the next stage. In free-ice mode, likewise extend the ice
    # axis by ice_expand_step (at the original ice spacing) on any side the best model or the
    # contour reaches, at most ice_expand_max beyond the original range (and never below 100 m).
    # Repeats until neither touches an edge or the limits are reached.
    expand_search: bool = False
    h_stages: tuple = (300.0, 500.0, 1000.0)     # m
    ice_expand_step: float = 100.0               # m added per ice extension
    ice_expand_max: float = 1000.0               # m, total extension allowed on each side
    ice_vp: float = 3841.0                       # m/s
    ice_vpvs: float = 1.95
    ice_rho: float = 917.0                       # kg/m3
    basement: tuple = (5200.0, 2800.0, 2700.0)   # Vp, Vs (m/s), rho (kg/m3): Table 1
    basement_thickness: float | None = None      # m; None = basement is a half-space
    basement_thickness_no_layer: float | None = None   # m; basement thickness when the layer is 0 m thick (old continental code: 40000, 70000 otherwise); None = basement_thickness
    halfspace: tuple | None = None               # Vp, Vs, rho below the basement (e.g. mantle)
    # Synthetics
    dt: float = 0.025                            # s (40 Hz, as the data): output sampling
    npts: int = 4400                             # 110 s at dt, the AC window length
    synth_dt: float | None = 0.005               # s: PyRaysum sampling (arrival times are placed
                                                 # on samples, so finer sampling avoids timing
                                                 # steps); resampled to dt before the AC. None = dt
    shift: float = 10.0                          # P arrival time in the trace (s)
    mults: int = 2                               # PyRaysum: all first-order multiples
    gauss: float = 4.0                           # RF Gaussian (rf convention, Hz)
    # Source wavelet convolved with the synthetic traces before the vertical AC
    # (the RF is a deconvolution, so the source cancels there). None = impulse
    # response (default, results as before); ("ricker", f0 Hz, duration s) =
    # the old continental code's fixed wavelet ("random_source_waveform" in
    # SUBGLACIAL_SEDIMENT/SCRIPTS/autocorrelation_functions.py: Ricker, 0.2 Hz, 10 s)
    synth_source: tuple | None = None
    # Slowness (s/km) of the synthetic vertical ACs: None = median ray parameter of the
    # stacked vertical ACs (default, results as before); a number = that fixed value for
    # every station (the old continental code used 0.06)
    ac_slowness: float | None = None
    rf_slowness: float | None = None             # fixed slowness (s/km) of the synthetic RFs (old continental method: 0.06); None = the RFs' (moveout) slowness
    # Time axis of the synthetic RF library and the observed RF stack: None = the RF data's own
    # axis (default; results as before). (start, end, dt) s = that axis, e.g. (-5, 10, 0.005) for
    # the old continental method, whose unsmoothed (gauss -> large) synthetics are low-passed at
    # PyRaysum's 0.005 s sampling: on the data's 0.025 s axis they would alias before the filter.
    rf_time_axis: tuple | None = None
    # The same for the synthetic AC library and the observed AC stacks: None = the AC data's lag
    # axis (default). (start, end, dt) s, e.g. (0, 10, 0.005): the old method resamples its 0.005 s
    # synthetic ACs straight to 100 points, so a 0.025 s axis in between changes its misfits.
    ac_lag_axis: tuple | None = None
    # Scaling of each selected radial RF before stacking (and in the bootstrap): None =
    # as computed (vertical-RF peak = 1; default, results as before); "p" = divided by
    # its own direct-P amplitude (rf_p_amp: largest positive value within +/-0.5 s of P),
    # so every event contributes equally in shape
    rf_normalise: str | None = None
    # Misfit
    rf_window: tuple = (0.0, 3.5)                # s after P; end "auto" = scaled with ice:
    rf_window_phase: str = "PpPs"                # "auto" end: this ice phase ("Ps", "PpPs",
    rf_window_buffer: float = 0.5                # "PpSs+PsPs") for the thickest ice searched
    rf_window_round: float = 0.5                 # + buffer (s), rounded up to this (s)
    rf_window_ice: str = "max"                   # "auto" end: ice thickness used - "max" = thickest ice
                                                 # searched (default); "ac" = the station's provisional
                                                 # AC thickness (ice_info provisional_thickness; free mode)
    ac_window: tuple = (0.0, 4.0)                # s lag (zero-lag peak suppressed by the AC taper)
    # Bandwidth of the synthetic RFs at fitting time:
    #   "fit"  : extra Gaussian width fitted over the whole RF window (match_rf_bandwidth)
    #   "auto" : extra Gaussian smoothing so the synthetic direct-P pulse matches
    #            the width of the observed stack's direct-P pulse
    #   float  : target Gaussian width in Hz (rf convention), e.g. 2.0
    #   ("butterworth", f, corners[, "scipy" | "obspy"]) : zero-phase Butterworth low-pass at f Hz on top of
    #            the synthetics (as the old continental code: lowpass(freq=2, corners=2,
    #            zerophase=True) on the PyRaysum RFs)
    #   None   : synthetics as computed (settings.gauss)
    rf_bandwidth: object = "auto"
    rf_sigma_grid: tuple = tuple(np.round(np.arange(0.0, 0.1501, 0.01), 3))   # s; extra widths tried by "fit"
    p_fit_window: tuple = (-0.2, 0.2)            # s; where to look for the direct-P peak
    # Bandwidth of the synthetic vertical ACs at fitting time (the AC analogue of
    # rf_bandwidth). Noise and the steep fall of real source spectra leave the
    # top of the AC band noise-dominated, so whitened data ACs are lower in
    # frequency than the noise-free synthetics.
    #   None   : synthetics as computed (default; results as before)
    #   "auto" : Gaussian smoothing of the synthetic ACs (in lag), its width a
    #            nuisance parameter fitted to the observed stack (the value
    #            in ac_sigma_grid giving the lowest AC misfit; 0 = none)
    #   float  : fixed smoothing width (Gaussian standard deviation, s)
    ac_bandwidth: object = None
    ac_sigma_grid: tuple = tuple(np.round(np.arange(0.0, 0.1501, 0.01), 3))   # s
    ac_fit_window: tuple = (0.5, 4.0)            # s lag; spectral centroid (diagnostic only)
    rf_weight: float = 0.5                       # joint = w*RF + (1-w)*AC
    # Scale the RF and AC misfits to equal influence before weighting (2026-11-30):
    #   None    : joint = w*RF + (1-w)*AC as computed (default; results as before)
    #   "min"   : each misfit divided by its own minimum over the grid (relative misfit)
    #   "noise" : each misfit divided by its noise level, the median rms misfit between
    #             the observed stack and n_noise event resamples of it
    # The scaled weights are renormalised to sum to 1, so the joint misfit stays in rms units.
    joint_normalise: str | None = None
    # Misfit sampling (2026-12-01): None = every sample of the observed stack in the window
    # (default; results as before); N = as the original continental code: synthetic and observed
    # traces linearly resampled to N points across each window (old code: 100), with its
    # normalisation - RF: synthetic by its maximum over the whole trace, observed by its maximum
    # in the window; AC: synthetic by its maximum over the N resampled points, observed by its
    # maximum over the whole stored trace.
    misfit_samples: int | None = None
    # Radial-AC misfit (2026-12-01): True = the synthetics also carry the radial AC (same
    # PyRaysum run, through the data's radial AC processing), smoothed to the observed radial
    # stack as ac_bandwidth, and its misfit grid is saved (ac_r_grid, ac_syn_r, summary acr_*).
    # It is NOT part of the joint misfit, so the fit is unchanged; the saved grids allow a
    # refit that includes it. Default False (results and libraries as before).
    ac_radial_misfit: bool = False
    ac_radial_window: tuple = (0.0, "auto")      # s lag; "auto" end = ice S two-way time (vertical
    ac_radial_buffer: float = 0.5                # incidence) of the thickest ice searched + buffer,
    ac_radial_round: float = 0.5                 # rounded up to this (s)
    # Radial AC IN the joint misfit (2026-12-01): None = not in the joint (default; results as
    # before). A fraction w: joint = w_rf*RF + w_z*(vertical AC) + w*(radial AC), with w_rf and w_z
    # sharing the other 1 - w in the rf_weight proportion (w = 1/3 with rf_weight 0.5 = equal
    # thirds), each term scaled as joint_normalise ("min" or None). The bootstrap resamples the
    # radial ACs too. Needs ac_radial_misfit=True; stations without a radial stack keep the
    # RF + vertical-AC joint. Fit-time only: the libraries are reused.
    ac_radial_weight: float | None = None
    # Observed stacks from elsewhere (2026-12-01): None = the stacks of this station's
    # selected RFs and ACs (default). A path template with {network} and {station}, e.g. the
    # original continental code's <sta>_RF_AC_results.npz (time_obs/data_obs = radial RF,
    # autocorr_time/autocorr_data = vertical AC), replaces both stacks (interpolated onto the
    # library's time axes; the RF window is clipped to the stored RF). The direct-P width for
    # rf_bandwidth="auto" is fitted with the stored RF mirrored about 0 s when it starts at 0 s.
    # No individual traces, so no bootstrap, and no radial stack, so no radial-AC misfit (keep
    # ac_radial_misfit as the main config anyway, so the main tree's libraries are reused).
    obs_stacks: str | None = None
    # With obs_stacks: path template ({network}, {station}) of the matching observed RADIAL AC
    # (two-column text: lag s, amplitude), stored as the results' ac_obs_r for the figures only
    # (not fitted: the radial misfit needs individual traces' processing). None = no radial AC.
    obs_stacks_radial: str | None = None
    n_noise: int = 200
    rf_rules: dict = field(default_factory=dict) # RF selection for the observed stack
    # Uncertainty
    contour_frac: float = 0.05                   # models within 5% of the minimum
    bootstrap: bool = False
    n_bootstrap: int = 500
    boot_interval: tuple = (2.5, 97.5)           # percentiles reported (95%)
    # Which ranges are reported as THE uncertainty (unc_* columns, figure
    # annotation, comparison error bars): "contour" (within contour_frac of
    # the minimum) or "bootstrap" (requires bootstrap=True)
    uncertainty: str = "contour"
    seed: int = 42
    n_workers: int | None = None                 # None = SLURM/CPU count

    def _axis(self, g):
        if self.grid_spacing == "count":
            return np.round(np.linspace(g[0], g[1], int(g[2])), 6)
        return np.round(np.arange(g[0], g[1] + 1e-9, g[2]), 6)

    def grids(self):
        return self._axis(self.vs_grid), self._axis(self.h_grid)

    def h_step(self):
        h = self.grids()[1]
        return float(h[1] - h[0]) if len(h) > 1 else float(self.h_extend_by)

    def library_key(self, ice_thickness, p_rf, p_ac, ac_settings):
        """Hash of everything that changes the synthetics (ice_thickness: value or array)."""
        keys = ("vp_relation", "vs_grid", "h_grid", "ice_vp", "ice_vpvs", "ice_rho",
                "basement", "dt", "npts", "synth_dt", "shift", "mults", "gauss")
        d = {k: getattr(self, k) for k in keys}
        if np.ndim(ice_thickness) == 0:
            ice = round(float(ice_thickness), 2)
        else:
            ice = [round(float(x), 2) for x in ice_thickness]
        ac = asdict(ac_settings)
        for k in ("whitening_vp", "whitening_round"):   # only act through the (resolved) widths
            ac.pop(k, None)
        if ac.get("ac_routine", "current") == "current":  # in the key only when used: existing libraries stay valid
            ac.pop("ac_routine", None)
        if "snr_windows" in ac:   # event selection only (acts through p_ac): key as the default, so libraries stay valid
            ac["snr_windows"] = type(ac_settings).__dataclass_fields__["snr_windows"].default
        d.update(ice=ice, p_rf=round(float(p_rf), 5), p_ac=round(float(p_ac), 5), ac=ac)
        # options added for the continental study: only in the key when used, so
        # existing (fixed-mode) libraries stay valid
        if self.expand_search:                     # initial grid differs (first thickness stage)
            d["expand_search"] = [list(self.h_stages)]
        for k in ("basement_thickness", "halfspace", "synth_source", "rf_time_axis", "ac_lag_axis",
                  "basement_thickness_no_layer"):
            if getattr(self, k) is not None:
                d[k] = getattr(self, k)
        if self.ac_radial_misfit:          # radial synthetics: the radial whitening width matters
            d["ac_radial"] = True
        else:
            for k in ("whitening_radial",):    # radial width only: not used by the (vertical) synthetics
                ac.pop(k, None)
        if self.grid_spacing != "step":
            d["grid_spacing"] = self.grid_spacing
        return hashlib.md5(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()


# ---------------------------------------------------------------------------
# Rock-physics relations (velocities in km/s, density in g/cc)
# ---------------------------------------------------------------------------
def brocher_vp(vs):
    return 0.9409 + 2.0947 * vs - 0.8206 * vs**2 + 0.2683 * vs**3 - 0.0251 * vs**4


def brocher_rho(vp):
    return 1.6612 * vp - 0.4721 * vp**2 + 0.0671 * vp**3 - 0.0043 * vp**4 + 0.000106 * vp**5


def layer_properties(vs_kms, relation):
    """(Vp m/s, Vs m/s, rho kg/m3) of the subglacial layer for a given Vs."""
    if relation == "mudrock":
        vp = 1.16 * vs_kms + 1.36
        rho = 1.741 * vp ** 0.25
    elif relation == "brocher":
        vp = brocher_vp(vs_kms)
        rho = brocher_rho(vp)
    else:
        raise ValueError(f"unknown vp_relation {relation!r}")
    return vp * 1000.0, vs_kms * 1000.0, rho * 1000.0


# ---------------------------------------------------------------------------
# Forward modelling
# ---------------------------------------------------------------------------
def build_model(vs_kms, h_m, ice_thickness, s):
    from pyraysum import Model
    ivp, ivs = s.ice_vp, s.ice_vp / s.ice_vpvs
    bvp, bvs, brho = s.basement
    thick, rho, vp, vs = [ice_thickness], [s.ice_rho], [ivp], [ivs]
    if h_m > 0:
        lvp, lvs, lrho = layer_properties(vs_kms, s.vp_relation)
        thick.append(h_m); rho.append(lrho); vp.append(lvp); vs.append(lvs)
    if s.basement_thickness is not None and s.halfspace is not None:
        bth = s.basement_thickness
        if h_m <= 0 and s.basement_thickness_no_layer is not None:
            bth = s.basement_thickness_no_layer
        thick.append(bth); rho.append(brho); vp.append(bvp); vs.append(bvs)
        hvp, hvs, hrho = s.halfspace
        thick.append(0.0); rho.append(hrho); vp.append(hvp); vs.append(hvs)
    else:
        thick.append(0.0); rho.append(brho); vp.append(bvp); vs.append(bvs)
    return Model(thick, rho, vp, vs)


def synthetic_rf(stream, gauss):
    """
    Radial RF from PyRaysum R and Z by spectral division and the rf-package
    Gaussian low-pass. Returns (time, rf) with t = 0 at the direct P.
    """
    r = stream.select(component="R")[0].data.astype(float)
    z = stream.select(component="Z")[0].data.astype(float)
    dt = stream[0].stats.delta
    n = len(r)
    f = np.fft.fftfreq(n, dt)
    rf = np.real(np.fft.ifft(np.fft.fft(r) / np.fft.fft(z) * np.exp(-0.5 * (f / gauss) ** 2)))
    rf = np.roll(rf, n // 2)
    time = (np.arange(n) - n // 2) * dt
    return time, rf


def synthetic_ac(stream, ac_settings, dt, component="Z"):
    """
    Vertical AC of the PyRaysum Z trace through the data AC routine, after
    resampling to the data sampling interval dt (FFT resampling, as applied
    to the data).
    """
    z = stream.select(component=component)[0]
    tr = Trace(z.data.astype(float), header={"delta": z.stats.delta})
    if abs(tr.stats.delta - dt) > 1e-9:
        tr.resample(1.0 / dt)
    ac = compute_ac(tr, ac_settings, component)
    return np.arange(ac.stats.npts) * ac.stats.delta, ac.data


def source_wavelet(spec, dt):
    """Source wavelet for ModelSettings.synth_source: ("ricker", f0 Hz, duration s)."""
    kind, f0, duration = spec
    if kind != "ricker":
        raise ValueError(f"unknown synth_source {spec!r}")
    t = np.linspace(-duration / 2, duration / 2, int(duration / dt))
    a = (np.pi * f0 * t) ** 2
    return (1 - 2 * a) * np.exp(-a)


def _with_source(stream, spec):
    """Each trace convolved (full length, as the old code) with the source wavelet."""
    from scipy.signal import fftconvolve
    st = stream.copy()
    for tr in st:
        tr.data = fftconvolve(tr.data.astype(float), source_wavelet(spec, tr.stats.delta), mode="full")
    return st


def forward(vs_kms, h_m, ice_thickness, p_rf, p_ac, s, ac_settings):
    """Synthetic RF and vertical AC for one model."""
    from pyraysum import Control, Geometry, prs
    model = build_model(vs_kms, h_m, ice_thickness, s)
    geom = Geometry([0.0, 0.0], [p_rf, p_ac])
    fine = s.synth_dt or s.dt
    npts = int(round(s.npts * s.dt / fine))
    rc = Control(npts=npts, dt=fine, mults=s.mults, rot=1, align=1, shift=s.shift, verbose=0)
    res = prs.run(model, geom, rc, mode="bare")
    t_rf, rf = synthetic_rf(res.streams[0], s.gauss)          # interpolated to the data later
    ac_stream = res.streams[1] if s.synth_source is None else _with_source(res.streams[1], s.synth_source)
    t_ac, ac = synthetic_ac(ac_stream, ac_settings, s.dt)
    if getattr(s, "ac_radial_misfit", False):
        _, ac_r = synthetic_ac(ac_stream, ac_settings, s.dt, "R")
        return t_rf, rf, t_ac, ac, ac_r
    return t_rf, rf, t_ac, ac


def _forward_chunk(args):
    params, p_rf, p_ac, s, ac_s, rf_t, ac_t = args
    rfs, acs, acrs = [], [], []
    for vs, h, ice in params:
        out = forward(vs, h, ice, p_rf, p_ac, s, ac_s)
        t_rf, rf, t_ac, ac = out[:4]
        rfs.append(np.interp(rf_t, t_rf, rf))
        acs.append(np.interp(ac_t, t_ac, ac))
        if len(out) > 4:
            acrs.append(np.interp(ac_t, t_ac, out[4]))
    return np.array(rfs), np.array(acs), (np.array(acrs) if acrs else None)


def _n_workers(s):
    return s.n_workers or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))


def _run_models(vs, h, ice, p_rf, p_ac, s, ac_settings, rf_time, ac_lag):
    """Synthetics for every (vs, h, ice) combination: arrays (n_vs, n_h, n_ice, n_samples)."""
    params = [(v, hh, ii) for v in vs for hh in h for ii in ice]
    n_workers = _n_workers(s)
    chunks = np.array_split(np.arange(len(params)), max(1, min(len(params), n_workers * 4)))
    jobs = [([params[i] for i in c], p_rf, p_ac, s, ac_settings, rf_time, ac_lag)
            for c in chunks if len(c)]
    log.info("  forward modelling %d models on %d worker(s)", len(params), n_workers)
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            out = list(ex.map(_forward_chunk, jobs))
    else:
        out = [_forward_chunk(j) for j in jobs]
    shape = (len(vs), len(h), len(ice), -1)
    rf = np.concatenate([o[0] for o in out]).reshape(shape)
    ac = np.concatenate([o[1] for o in out]).reshape(shape)
    ac_r = np.concatenate([o[2] for o in out]).reshape(shape) if out[0][2] is not None else None
    return rf, ac, ac_r


def compute_library(ice_thickness, p_rf, p_ac, s, ac_settings, rf_time, ac_lag, h=None):
    """
    Synthetics for every grid model, sampled on the observed RF time axis and
    AC lag axis. ice_thickness is a value (fixed mode: arrays (n_vs, n_h,
    n_samples)) or an array of values (free mode: (n_vs, n_h, n_ice, n_samples)).
    """
    vs, h0 = s.grids()
    h = h0 if h is None else np.asarray(h)
    ice = np.atleast_1d(np.asarray(ice_thickness, float))
    rf, ac, ac_r = _run_models(vs, h, ice, p_rf, p_ac, s, ac_settings, rf_time, ac_lag)
    lib = {"vs": vs, "h": h, "rf_time": rf_time, "ac_lag": ac_lag}
    if np.ndim(ice_thickness) == 0:
        lib.update(rf=rf[:, :, 0], ac=ac[:, :, 0])
        if ac_r is not None:
            lib["ac_r"] = ac_r[:, :, 0]
    else:
        lib.update(ice=ice, rf=rf, ac=ac)
        if ac_r is not None:
            lib["ac_r"] = ac_r
    return lib


def extend_library(lib, new_h, ice_thickness, p_rf, p_ac, s, ac_settings):
    """Add layer thicknesses new_h to a library (ice_thickness as for compute_library)."""
    ice = np.atleast_1d(np.asarray(ice_thickness, float))
    rf, ac, ac_r = _run_models(lib["vs"], new_h, ice, p_rf, p_ac, s, ac_settings, lib["rf_time"], lib["ac_lag"])
    if np.ndim(ice_thickness) == 0:
        rf, ac = rf[:, :, 0], ac[:, :, 0]
        ac_r = ac_r[:, :, 0] if ac_r is not None else None
    out = dict(lib)
    out["h"] = np.concatenate([lib["h"], new_h])
    out["rf"] = np.concatenate([lib["rf"], rf], axis=1)
    out["ac"] = np.concatenate([lib["ac"], ac], axis=1)
    if ac_r is not None:
        out["ac_r"] = np.concatenate([lib["ac_r"], ac_r], axis=1)
    return out


def extend_library_ice(lib, new_ice, p_rf, p_ac, s, ac_settings):
    """Add ice thicknesses new_ice (free mode) to a library, keeping the ice axis sorted."""
    new_ice = np.atleast_1d(np.asarray(new_ice, float))
    rf, ac, ac_r = _run_models(lib["vs"], lib["h"], new_ice, p_rf, p_ac, s, ac_settings, lib["rf_time"], lib["ac_lag"])
    ice = np.concatenate([lib["ice"], new_ice])
    order = np.argsort(ice)
    out = dict(lib)
    out["ice"] = np.round(ice[order], 2)
    out["rf"] = np.concatenate([lib["rf"], rf], axis=2)[:, :, order]
    out["ac"] = np.concatenate([lib["ac"], ac], axis=2)[:, :, order]
    if ac_r is not None:
        out["ac_r"] = np.concatenate([lib["ac_r"], ac_r], axis=2)[:, :, order]
    return out


def _expansions(joint, h, ice, s, ice0):
    """
    Grid extensions needed by the expanding search: (new layer thicknesses, new ice values).
    An edge counts if the best model or the 5% misfit contour reaches it.
    """
    region, best = contour_region(joint, s.contour_frac)
    new_h, new_ice = np.array([]), np.array([])
    if best[1] == len(h) - 1 or region[:, -1, ...].any():
        nxt = [st for st in s.h_stages if st > h[-1] + 1e-6]
        if nxt:
            step = h[1] - h[0]
            new_h = np.round(np.arange(h[-1] + step, nxt[0] + 1e-6, step), 6)
    if ice is not None and len(ice) > 1:
        di = float(ice[1] - ice[0])
        n_add = max(1, int(np.ceil(s.ice_expand_step / di - 1e-9)))
        add = []
        if (best[2] == 0 or region[:, :, 0].any()) and ice[0] - di >= max(ice0[0] - s.ice_expand_max, 100.0) - 1e-6:
            lo = max(ice0[0] - s.ice_expand_max, 100.0)
            add += [v for v in ice[0] - di * np.arange(1, n_add + 1) if v >= lo - 1e-6]
        if (best[2] == len(ice) - 1 or region[:, :, -1].any()) and ice[-1] + di <= ice0[-1] + s.ice_expand_max + 1e-6:
            add += [v for v in ice[-1] + di * np.arange(1, n_add + 1) if v <= ice0[-1] + s.ice_expand_max + 1e-6]
        new_ice = np.round(np.array(add, float), 2)
    return new_h, new_ice


# ---------------------------------------------------------------------------
# Free ice thickness: search range and RF window
# ---------------------------------------------------------------------------
def ac_margin(ac_lo, ac_hi, products, s):
    """
    Extra margin (m) below the AC thickness range for the ice search: s.ice_ac_extra_below,
    unless s.ice_ac_extra_below_rule == "if_disagree" and the AC range [ac_lo, ac_hi] overlaps
    the range (thickness +/- uncertainty) of at least one product, in which case 0.
    """
    if s.ice_ac_extra_below_rule == "always":
        return s.ice_ac_extra_below
    if s.ice_ac_extra_below_rule != "if_disagree":
        raise ValueError(f"unknown ice_ac_extra_below_rule {s.ice_ac_extra_below_rule!r}")
    agree = any(ac_lo <= hi and lo <= ac_hi for lo, hi in products)
    return 0.0 if agree else s.ice_ac_extra_below


def ice_search_range(provisional_twtt, grid_values, s):
    """
    (min, max) of the ice thickness search (manuscript section 4): the
    extremes of each ice-thickness product +/- its uncertainty and of the
    provisional AC thickness, t * Vp / 2 for Vp in s.ice_ac_vp, with the
    lower AC bound reduced by s.ice_ac_extra_below.

    grid_values : dict name -> (thickness, uncertainty); NaNs are ignored.
    """
    vals, products = [], []
    for name in (s.ice_grids if s.ice_grids is not None else list(grid_values)):
        th, unc = grid_values.get(name, (np.nan, np.nan))
        if np.isfinite(th):
            unc = unc if np.isfinite(unc) else 0.0
            vals += [th - unc, th + unc]
            products.append((th - unc, th + unc))
    if provisional_twtt is not None and np.isfinite(provisional_twtt):
        ac_lo, ac_hi = provisional_twtt * s.ice_ac_vp[0] / 2.0, provisional_twtt * s.ice_ac_vp[1] / 2.0
        extra = ac_margin(ac_lo, ac_hi, products, s)
        vals += [ac_lo - extra, ac_hi]
    if not vals:
        raise ValueError("no gridded or provisional AC ice thickness to set the search range")
    return max(float(min(vals)), 1.0), float(max(vals))


def resolve_rf_window(s, ice_max, p_rf):
    """RF misfit window: settings.rf_window, with an "auto" end scaled to the thickest ice."""
    start, end = s.rf_window
    if end != "auto":
        return float(start), float(end)
    vp, vs = s.ice_vp / 1000.0, s.ice_vp / s.ice_vpvs / 1000.0
    hk = ice_max / 1000.0
    qp, qs = np.sqrt(1 / vp**2 - p_rf**2), np.sqrt(1 / vs**2 - p_rf**2)
    t = {"Ps": hk * (qs - qp), "PpPs": hk * (qs + qp), "PpSs+PsPs": 2 * hk * qs}[s.rf_window_phase]
    r = s.rf_window_round
    return float(start), float(np.ceil((t + s.rf_window_buffer) / r) * r)


def resolve_ac_radial_window(s, ice_max):
    """Radial-AC misfit window: s.ac_radial_window, an "auto" end after the ice S two-way time."""
    start, end = s.ac_radial_window
    if end != "auto":
        return float(start), float(end)
    t = 2.0 * ice_max / (s.ice_vp / s.ice_vpvs)
    r = s.ac_radial_round
    return float(start), float(np.ceil((t + s.ac_radial_buffer) / r) * r)


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------
def observed_rfs(sta_dir, rules, return_info=False, normalise=None):
    """
    Selected individual RFs, their stack, and the ray parameter for the
    synthetics: the moveout reference slowness if the RFs were corrected
    (load_station_rfs), otherwise the median of the selected events.
    normalise="p": each selected RF divided by its direct-P amplitude (rf_p_amp)
    before stacking (ModelSettings.rf_normalise).
    """
    time, R, _, metrics = load_station_rfs(sta_dir)
    if "ray_param_s_per_km_event" not in metrics:
        log.warning("  %s: RFs are not moveout-corrected; synthetics use the median "
                    "ray parameter (re-run make_rfs --overwrite to apply the correction)",
                    Path(sta_dir).name)
    mask = qc_mask(metrics, rules) if rules else np.ones(len(R), bool)
    if not mask.any():
        raise ValueError("no RFs pass the modelling selection rules")
    p = float(np.nanmedian(metrics.loc[mask, "ray_param_s_per_km"]))
    sel = R[mask]
    if normalise == "p":
        amp = metrics.loc[mask, "rf_p_amp"].to_numpy(float)
        if np.any(~np.isfinite(amp) | (amp <= 0)):
            raise ValueError("rf_normalise='p' needs a positive direct-P amplitude (rf_p_amp) for every selected RF")
        sel = sel / amp[:, None]
    elif normalise is not None:
        raise ValueError(f"unknown rf_normalise {normalise!r}")
    if return_info:
        return time, sel, sel.mean(axis=0), p, {"rf_magnitude_threshold": ladder_threshold(metrics, rules)}
    return time, sel, sel.mean(axis=0), p


def external_stacks(template, sta_dir, rf_time, ac_lag):
    """
    Observed RF and vertical-AC stacks from ModelSettings.obs_stacks, on rf_time / ac_lag
    (NaN outside the stored range). Returns (rf, rf_for_p_width, ac, rf_end, path).
    """
    sta_dir = Path(sta_dir)
    path = Path(template.format(network=sta_dir.parent.name, station=sta_dir.name))
    if not path.exists():
        raise FileNotFoundError(f"no external stacks for {sta_dir.parent.name}/{sta_dir.name}: {path}")
    d = np.load(path)
    t, r = np.asarray(d["time_obs"], float), np.asarray(d["data_obs"], float)
    a_t, a = np.asarray(d["autocorr_time"], float), np.asarray(d["autocorr_data"], float)
    rf = np.interp(rf_time, t, r, left=np.nan, right=np.nan)
    rf_p = rf.copy()
    if t[0] >= -1e-9:                               # stored from 0 s: mirror for the P-width fit only
        neg = rf_time < t[0]
        rf_p[neg] = np.interp(-rf_time[neg], t, r, right=np.nan)
    ac = np.interp(ac_lag, a_t, a, left=np.nan, right=np.nan)
    return rf, rf_p, ac, float(t[-1]), str(path)


def observed_acs(sta_dir, ac_settings, return_radial=False):
    """Individual vertical/radial ACs used in the saved stacks, stacks, median p (vertical).
    return_radial: also return the individual radial ACs (last)."""
    lag, data, metrics = load_station_acs(sta_dir)
    rules = resolve_ac_rules(data, metrics, ac_settings.stack_rules)
    ids_z, z = select_acs(data, metrics, "Z", ac_settings.distance_ranges["Z"], rules)
    ids_r, r = select_acs(data, metrics, "R", ac_settings.distance_ranges["R"], rules)
    if len(ids_z) == 0:
        raise ValueError("no vertical ACs pass the stack rules")
    p = float(np.nanmedian(metrics.loc[ids_z, "ray_param_s_per_km"]))
    stack_z, _ = phase_weighted_stack(z, ac_settings.pws_order)
    stack_r = phase_weighted_stack(r, ac_settings.pws_order)[0] if len(ids_r) else None
    if return_radial:
        return lag, z, stack_z, stack_r, p, len(ids_z), len(ids_r), r
    return lag, z, stack_z, stack_r, p, len(ids_z), len(ids_r)


# ---------------------------------------------------------------------------
# Misfit and uncertainty
# ---------------------------------------------------------------------------
def _normalise(x, axis=-1):
    m = np.max(np.abs(x), axis=axis, keepdims=True)
    return x / np.where(m > 0, m, 1.0)


def rms_misfit(lib, obs):
    """
    RMS misfit between each library waveform and one or many observations,
    after normalising each by its maximum absolute amplitude.
    lib: (..., m); obs: (m,) or (b, m). Returns (...) or (b, ...).
    """
    L = _normalise(lib)
    O = _normalise(np.atleast_2d(obs))
    m = L.shape[-1]
    Lf = L.reshape(-1, m)
    sq = (O ** 2).sum(1)[:, None] + (Lf ** 2).sum(1)[None, :] - 2 * O @ Lf.T
    out = np.sqrt(np.maximum(sq, 0) / m).reshape((O.shape[0],) + L.shape[:-1])
    return out[0] if np.ndim(obs) == 1 else out


def _interp_matrix(t, tq):
    """(len(tq), len(t)) matrix of linear-interpolation weights from axis t onto tq."""
    t, tq = np.asarray(t, float), np.asarray(tq, float)
    j = np.clip(np.searchsorted(t, tq), 1, len(t) - 1)
    f = np.clip((tq - t[j - 1]) / (t[j] - t[j - 1]), 0.0, 1.0)
    W = np.zeros((len(tq), len(t)))
    W[np.arange(len(tq)), j - 1] = 1.0 - f
    W[np.arange(len(tq)), j] += f
    return W


class WindowMisfit:
    """
    RMS misfit of every library waveform to an observed trace over one window, prepared once
    for the library (reused for the bootstrap). kind: "rf" or "ac" (normalisation conventions
    when s.misfit_samples is set; see ModelSettings.misfit_samples). Without misfit_samples
    this is rms_misfit on the window's samples.
    """

    def __init__(self, lib, t, w, s, kind):
        self.w, self.kind, self.n = w, kind, s.misfit_samples
        if not self.n:
            self.L = _normalise(lib[..., w])
            return
        tw = np.asarray(t)[w]
        self.W = _interp_matrix(t, np.linspace(tw[0], tw[-1], int(self.n)))
        if kind == "rf":
            L = _normalise(lib) @ self.W.T                # synthetic: max over the whole trace
        elif kind == "ac":
            L = _normalise(lib @ self.W.T)                # synthetic: max over the resampled points
        else:
            raise ValueError(kind)
        self.L = L

    def _obs(self, obs):
        obs = np.asarray(obs, float)
        if not self.n:
            return _normalise(obs[self.w])
        if self.kind == "rf":
            o = obs / np.nanmax(np.abs(obs[self.w]))      # observed RF: max in the window
        else:
            o = obs / np.nanmax(np.abs(obs))              # observed AC: max over the whole (stored) trace
        # NaN = outside an external stack's stored range (obs_stacks): zero weight in the
        # resampling matrix there, so set to 0 (NaN * 0 would spread). No-op without NaNs.
        return np.where(np.isfinite(o), o, 0.0) @ self.W.T

    def __call__(self, obs):
        O = self._obs(obs)
        m = self.L.shape[-1]
        Lf = self.L.reshape(-1, m)
        sq = (O ** 2).sum() + (Lf ** 2).sum(1) - 2 * Lf @ O
        return np.sqrt(np.maximum(sq, 0) / m).reshape(self.L.shape[:-1])


def fit_p_pulse_sigma(time, rf, window, floor=0.2):
    """
    Width (Gaussian standard deviation, s) of the direct-P pulse of an RF.

    Only the main lobe is fitted: from the largest positive value within
    `window`, samples are included outwards while they stay above
    `floor` x peak, so separate wiggles before or after the pulse (noise,
    early conversions) are excluded.
    """
    w = np.nonzero((time >= window[0]) & (time <= window[1]))[0]
    if len(w) < 3:
        return np.nan
    i = w[np.argmax(rf[w])]
    y = rf / rf[i]
    lo = i
    while lo - 1 >= 0 and y[lo - 1] > floor:
        lo -= 1
    hi = i
    while hi + 1 < len(y) and y[hi + 1] > floor:
        hi += 1
    if hi - lo < 2:
        return np.nan
    t, yy = time[lo:hi + 1], y[lo:hi + 1]
    gauss = lambda x, a, t0, sig: a * np.exp(-0.5 * ((x - t0) / sig) ** 2)
    try:
        (a, t0, sig), _ = curve_fit(gauss, t, yy, p0=(1.0, time[i], 0.08),
                                    bounds=([0, time[i] - 0.1, 0.01], [2, time[i] + 0.1, 0.5]))
        return float(sig)
    except Exception:
        return np.nan


def _ac_power(lag, ac, window, band):
    """Normalised power spectra (..., nf) of AC segments in `window`, within `band` (Hz)."""
    w = (lag >= window[0]) & (lag <= window[1])
    seg = ac[..., w] * np.hanning(int(w.sum()))
    n = 4 * int(w.sum())
    f = np.fft.rfftfreq(n, lag[1] - lag[0])
    P = np.abs(np.fft.rfft(seg, n, axis=-1)) ** 2
    b = (f >= band[0]) & (f <= band[1])
    P = P[..., b]
    return f[b], P / np.maximum(P.sum(axis=-1, keepdims=True), 1e-30)


def ac_spectral_centroid(lag, ac, window, band):
    """Power-weighted mean frequency (Hz) of an AC (or ACs) within `band`."""
    f, P = _ac_power(lag, ac, window, band)
    return (P * f).sum(axis=-1)


def match_ac_bandwidth(ac_lib, lag, s, obs_ac, band, ac_w=None):
    """
    Smooth the synthetic ACs (Gaussian in lag, standard deviation sigma) to
    match the bandwidth of the observed stack (s.ac_bandwidth; see ModelSettings).

    "auto": sigma is a nuisance parameter fitted to the data: the library is
    smoothed by each sigma in s.ac_sigma_grid and the sigma giving the lowest
    AC misfit of any model is used. Fitting it, rather than measuring the
    observed spectrum, keeps the choice independent of the layer model (a
    reflection sequence changes the spectrum too). sigma = 0 (no smoothing)
    is always a candidate, so noise-free data are left unchanged when that fits best.
    Returns (smoothed library, info dict).
    """
    info = {"ac_bandwidth_mode": str(s.ac_bandwidth),
            "ac_f_obs": float(ac_spectral_centroid(lag, obs_ac, s.ac_fit_window, band))}
    if s.ac_bandwidth is None:
        return ac_lib, {**info, "ac_sigma_extra": 0.0}
    dt = lag[1] - lag[0]
    smooth = lambda sig: ac_lib if sig <= 0 else ndi.gaussian_filter1d(ac_lib, sig / dt, axis=-1, mode="nearest")
    if s.ac_bandwidth == "auto":
        if ac_w is None:
            ac_w = (lag >= s.ac_window[0]) & (lag <= s.ac_window[1])
        best = (np.inf, 0.0, ac_lib)
        for sig in s.ac_sigma_grid:
            L = smooth(float(sig))
            m = float(np.min(rms_misfit(L[..., ac_w], obs_ac[ac_w])))
            if m < best[0] - 1e-12:
                best = (m, float(sig), L)
        _, sig, out = best
    else:
        sig = float(s.ac_bandwidth)
        out = smooth(sig)
    flat = out.reshape(-1, out.shape[-1])
    info.update(ac_sigma_extra=sig, ac_f_eff=float(np.median(ac_spectral_centroid(lag, flat, s.ac_fit_window, band))))
    return out, info


def match_rf_bandwidth(rf_lib, dt, s, obs_time, obs_rf, rf_w=None):
    """
    Smooth the synthetic RFs so their bandwidth matches the observations.
    Returns (smoothed library, info dict). Gaussians combine as
    sigma_total^2 = sigma_syn^2 + sigma_extra^2, with sigma_t = 1 / (2 pi f).
    rf_bandwidth = "fit": the extra Gaussian width (s.rf_sigma_grid) giving the lowest RF
    misfit of any model over the fitting window rf_w (the whole RF window, not only
    the direct-P pulse), as match_ac_bandwidth does for the ACs.
    """
    sig_syn = 1.0 / (2 * np.pi * s.gauss)
    info = {"rf_bandwidth_mode": str(s.rf_bandwidth), "rf_sigma_syn": sig_syn}
    if s.rf_bandwidth == "fit":
        if rf_w is None:
            end = s.rf_window[1] if not isinstance(s.rf_window[1], str) else 4.0
            rf_w = (obs_time >= s.rf_window[0]) & (obs_time <= end)
        best = (np.inf, 0.0, rf_lib)
        for sig in s.rf_sigma_grid:
            L = rf_lib if sig <= 0 else ndi.gaussian_filter1d(rf_lib, float(sig) / dt, axis=-1, mode="nearest")
            m = float(np.min(rms_misfit(L[..., rf_w], obs_rf[rf_w])))
            if m < best[0] - 1e-12:
                best = (m, float(sig), L)
        _, sig, out = best
        sig_tot = np.hypot(sig_syn, sig)
        return out, {**info, "rf_f_eff": 1.0 / (2 * np.pi * sig_tot), "rf_sigma_extra": sig}
    if isinstance(s.rf_bandwidth, (tuple, list)):
        kind, f, corners = s.rf_bandwidth[:3]
        impl = s.rf_bandwidth[3] if len(s.rf_bandwidth) > 3 else "scipy"
        if kind != "butterworth":
            raise ValueError(f"unknown rf_bandwidth {s.rf_bandwidth!r}")
        if impl == "obspy":                    # ObsPy lowpass(zerophase=True), as the old continental code:
            from obspy.signal.filter import lowpass      # forward + backward, no edge padding
            out = np.apply_along_axis(lambda x: lowpass(x, float(f), 1.0 / dt, corners=int(corners), zerophase=True),
                                      -1, np.asarray(rf_lib, float))
            return out, {**info, "rf_f_eff": float(f), "rf_sigma_extra": np.nan}
        if impl != "scipy":
            raise ValueError(f"unknown Butterworth implementation {impl!r}")
        from scipy.signal import butter, sosfiltfilt
        sos = butter(int(corners), float(f), btype="low", fs=1.0 / dt, output="sos")
        return sosfiltfilt(sos, rf_lib, axis=-1), {**info, "rf_f_eff": float(f), "rf_sigma_extra": np.nan}
    if s.rf_bandwidth is None:
        return rf_lib, {**info, "rf_f_eff": s.gauss, "rf_sigma_extra": 0.0}
    if s.rf_bandwidth == "auto":
        sig_target = fit_p_pulse_sigma(obs_time, obs_rf, s.p_fit_window)
        info["rf_sigma_obs"] = sig_target
    else:
        sig_target = 1.0 / (2 * np.pi * float(s.rf_bandwidth))
    if not np.isfinite(sig_target):
        log.warning("  could not measure the observed direct-P width; synthetics left at %.1f Hz", s.gauss)
        return rf_lib, {**info, "rf_f_eff": s.gauss, "rf_sigma_extra": 0.0}
    if sig_target <= sig_syn:
        return rf_lib, {**info, "rf_f_eff": s.gauss, "rf_sigma_extra": 0.0}
    sig_extra = np.sqrt(sig_target**2 - sig_syn**2)
    out = ndi.gaussian_filter1d(rf_lib, sig_extra / dt, axis=-1, mode="nearest")
    return out, {**info, "rf_f_eff": 1.0 / (2 * np.pi * sig_target), "rf_sigma_extra": sig_extra}


def contour_region(grid, frac):
    """Connected region around the minimum where misfit <= (1+frac) * minimum (any dimension)."""
    best = np.unravel_index(np.argmin(grid), grid.shape)
    labels, _ = ndi.label(grid <= (1 + frac) * grid[best])
    return labels == labels[best], best


def summarise_grid(grid, vs, h, frac, ice=None):
    region, best = contour_region(grid, frac)
    idx = np.nonzero(region)
    out = {"best_vs": float(vs[best[0]]), "best_h": float(h[best[1]]), "min_misfit": float(grid[best]),
           "vs_min": float(vs[idx[0]].min()), "vs_max": float(vs[idx[0]].max()),
           "h_min": float(h[idx[1]].min()), "h_max": float(h[idx[1]].max()),
           "region_frac": float(region.mean())}
    if ice is not None:
        out.update(best_ice=float(ice[best[2]]), ice_min=float(ice[idx[2]].min()),
                   ice_max=float(ice[idx[2]].max()))
    return out


def _axes(lib):
    return [lib["vs"], lib["h"]] + ([lib["ice"]] if "ice" in lib else [])


def bootstrap_models(lib, rf_sel, rf_w, ac_sel, ac_w, s, ac_settings, noise=None, radial=None):
    """Best-fit (Vs, H[, ice]) for each of s.n_bootstrap event resamples.
    radial: (smoothed radial-AC library, window, individual radial ACs) to include the radial
    AC in the joint (s.ac_radial_weight); its events are resampled too."""
    rng = np.random.default_rng(s.seed)
    axes = _axes(lib)
    rf_mf = WindowMisfit(lib["rf"], lib.get("rf_time"), rf_w, s, "rf")
    ac_mf = WindowMisfit(lib["ac"], lib.get("ac_lag"), ac_w, s, "ac")
    out = np.empty((s.n_bootstrap, len(axes)))
    if radial is not None:
        acr_mf, r_sel = WindowMisfit(radial[0], lib.get("ac_lag"), radial[1], s, "ac"), radial[2]
    for b in range(s.n_bootstrap):
        rf_stack = rf_sel[rng.integers(0, len(rf_sel), len(rf_sel))].mean(axis=0)
        ac_stack, _ = phase_weighted_stack(ac_sel[rng.integers(0, len(ac_sel), len(ac_sel))],
                                           ac_settings.pws_order)
        rf_g, ac_g = rf_mf(rf_stack), ac_mf(ac_stack)
        if radial is not None:
            acr_stack, _ = phase_weighted_stack(r_sel[rng.integers(0, len(r_sel), len(r_sel))],
                                                ac_settings.pws_order)
            acr_g = acr_mf(acr_stack)
            w_rf, w_ac, w_r = joint_weights(rf_g, ac_g, s, noise, acr_g)
            joint = w_rf * rf_g + w_ac * ac_g + w_r * acr_g
        else:
            w_rf, w_ac = joint_weights(rf_g, ac_g, s, noise)
            joint = w_rf * rf_g + w_ac * ac_g
        idx = np.unravel_index(np.argmin(joint), joint.shape)
        out[b] = [a[i] for a, i in zip(axes, idx)]
    return out


# ---------------------------------------------------------------------------
# One station
# ---------------------------------------------------------------------------
def _savez(path, **arrays):
    """np.savez_compressed, replacing a symlink by a new file instead of writing through it
    (alternative result trees, e.g. networks_alt/, link to the main tree's libraries)."""
    path = Path(path)
    if path.is_symlink():
        path.unlink()
    np.savez_compressed(path, **arrays)


def results_file(sta_dir, relation):
    return Path(sta_dir) / "MODELLING" / f"results_{relation}.npz"


def stack_noise(rf_sel, rf_w, ac_sel, ac_w, s, ac_settings):
    """
    Noise level of each observed stack in misfit units: the median rms misfit between
    the stack and s.n_noise event resamples of it (RF mean stack; AC phase-weighted).
    """
    rng = np.random.default_rng(s.seed + 1)
    rf_full = rf_sel.mean(axis=0)[rf_w]
    ac_full = phase_weighted_stack(ac_sel, ac_settings.pws_order)[0][ac_w]
    rf_n, ac_n = [], []
    for _ in range(s.n_noise):
        rf_n.append(float(np.ravel(rms_misfit(rf_full, rf_sel[rng.integers(0, len(rf_sel), len(rf_sel))].mean(axis=0)[rf_w]))[0]))
        b = phase_weighted_stack(ac_sel[rng.integers(0, len(ac_sel), len(ac_sel))], ac_settings.pws_order)[0]
        ac_n.append(float(np.ravel(rms_misfit(ac_full, b[ac_w]))[0]))
    return float(np.median(rf_n)), float(np.median(ac_n))


def joint_weights(rf_grid, ac_grid, s, noise=None, acr_grid=None):
    """
    Effective (RF, AC) weights of the joint misfit, summing to 1 (see joint_normalise):
    s.rf_weight and 1 - s.rf_weight, each divided by its misfit scale and renormalised.
    With acr_grid and s.ac_radial_weight: (RF, vertical AC, radial AC) weights, the same way
    (see ModelSettings.ac_radial_weight).
    """
    if acr_grid is not None and s.ac_radial_weight:
        wr = float(s.ac_radial_weight)
        w = [s.rf_weight * (1.0 - wr), (1.0 - s.rf_weight) * (1.0 - wr), wr]
        if s.joint_normalise == "min":
            w = [x / float(np.min(g)) for x, g in zip(w, (rf_grid, ac_grid, acr_grid))]
        elif s.joint_normalise is not None:
            raise ValueError("ac_radial_weight needs joint_normalise 'min' or None")
        tot = sum(w)
        return tuple(x / tot for x in w)
    w_rf, w_ac = s.rf_weight, 1.0 - s.rf_weight
    if s.joint_normalise is None:
        return w_rf, w_ac
    if s.joint_normalise == "min":
        a, b = float(np.min(rf_grid)), float(np.min(ac_grid))
    elif s.joint_normalise == "noise":
        if noise is None:
            raise ValueError("joint_normalise='noise' needs the stack noise levels")
        a, b = noise
    else:
        raise ValueError(f"unknown joint_normalise {s.joint_normalise!r}")
    w_rf, w_ac = w_rf / a, w_ac / b
    return w_rf / (w_rf + w_ac), w_ac / (w_rf + w_ac)


def _misfit_grids(lib, rf_stack, ac_stack, rf_w, ac_w, s, noise=None):
    rf_grid = WindowMisfit(lib["rf"], lib.get("rf_time"), rf_w, s, "rf")(rf_stack)
    ac_grid = WindowMisfit(lib["ac"], lib.get("ac_lag"), ac_w, s, "ac")(ac_stack)
    w_rf, w_ac = joint_weights(rf_grid, ac_grid, s, noise)
    return rf_grid, ac_grid, w_rf * rf_grid + w_ac * ac_grid


def model_station(sta_dir, ice_thickness, s, ac_settings, overwrite=False, refit=False,
                  ice_info=None):
    """
    Library (cached) + misfit grids + uncertainty for one station.
    Skips if results exist, unless overwrite (recompute everything) or
    refit (reuse the library, recompute misfits/uncertainty).

    ice_thickness : fixed mode - the ice thickness (m)
                    free mode  - (min, max) of the ice search range (m)
    ice_info      : optional dict stored in the summary (e.g. gridded and
                    provisional AC thicknesses that set the range)
    """
    sta_dir = Path(sta_dir)
    out_dir = sta_dir / "MODELLING"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_file = results_file(sta_dir, s.vp_relation)
    if res_file.exists() and not (overwrite or refit):
        log.info("  results exist (%s); skipping modelling", res_file.name)
        return res_file

    free = s.ice_mode == "free"
    if s.ice_mode not in ("fixed", "free"):
        raise ValueError(f"unknown ice_mode {s.ice_mode!r}")
    if free:
        lo, hi = ice_thickness
        ice_axis = np.round(np.linspace(lo, hi, s.ice_n), 2)
        ice_arg, ice_max = ice_axis, float(hi)
    else:
        ice_arg = ice_max = float(ice_thickness)

    ac_settings = station_ac_settings(ac_settings, sta_dir)
    no_data = not ((sta_dir / "RECEIVER_FUNCTIONS" / "rf_data.npz").exists()
                   and (sta_dir / "AUTOCORRELATIONS" / "ac_data.npz").exists())
    if no_data and not (s.obs_stacks and s.rf_time_axis is not None and s.rf_slowness is not None
                        and s.ac_slowness is not None and not s.bootstrap):
        raise ValueError("no RF or AC data for this station")
    if no_data:
        # External stacks only (obs_stacks; e.g. the old continental method): no individual traces.
        # The axes are set (rf_time_axis; AC lag 0-10 s at 0.025 s as the AC data) and the
        # synthetic slownesses fixed; the stacks come from external_stacks below.
        log.info("  no RF/AC data of this pipeline: external stacks only")
        t0, t1, dt_ax = s.rf_time_axis
        rf_time = np.round(np.arange(t0, t1 + dt_ax / 2, dt_ax), 6)
        rf_sel, rf_stack, p_rf, rf_info = np.zeros((0, len(rf_time))), np.zeros(len(rf_time)), s.rf_slowness, {}
        a0, a1, adt = s.ac_lag_axis or (0.0, 10.0, 0.025)
        ac_lag = np.round(np.arange(a0, a1 + adt / 2, adt), 6)
        ac_sel, ac_stack, ac_stack_r = np.zeros((0, len(ac_lag))), np.zeros(len(ac_lag)), None
        p_ac, n_z, n_r, r_sel = s.ac_slowness, 0, 0, np.zeros((0, len(ac_lag)))
    else:
        rf_time, rf_sel, rf_stack, p_rf, rf_info = observed_rfs(sta_dir, s.rf_rules, return_info=True, normalise=s.rf_normalise)
    if s.rf_time_axis is not None and not no_data:                 # library / stack on a set RF time axis
        t0, t1, dt_ax = s.rf_time_axis
        new_t = np.round(np.arange(t0, t1 + dt_ax / 2, dt_ax), 6)
        rf_sel = np.stack([np.interp(new_t, rf_time, x) for x in rf_sel])
        rf_stack = np.interp(new_t, rf_time, rf_stack)
        rf_time = new_t
    if not no_data:
        ac_lag, ac_sel, ac_stack, ac_stack_r, p_ac, n_z, n_r, r_sel = observed_acs(sta_dir, ac_settings, return_radial=True)
        if s.ac_lag_axis is not None:              # library / stacks on a set AC lag axis
            a0, a1, adt = s.ac_lag_axis
            new_l = np.round(np.arange(a0, a1 + adt / 2, adt), 6)
            on = lambda x: np.interp(new_l, ac_lag, x)
            ac_sel = np.stack([on(x) for x in ac_sel]) if len(ac_sel) else np.zeros((0, len(new_l)))
            r_sel = np.stack([on(x) for x in r_sel]) if len(r_sel) else np.zeros((0, len(new_l)))
            ac_stack = on(ac_stack)
            ac_stack_r = on(ac_stack_r) if ac_stack_r is not None else None
            ac_lag = new_l
    if s.ac_slowness is not None:                   # fixed synthetic AC slowness (old continental method)
        p_ac = float(s.ac_slowness)
    if s.rf_slowness is not None:                   # fixed synthetic RF slowness (old continental method)
        p_rf = float(s.rf_slowness)
    rf_stack_p = rf_stack                           # RF used for the direct-P width (rf_bandwidth "auto")
    ext_rf_end = None
    if s.obs_stacks:                                # stacks from elsewhere (e.g. the original code's)
        if s.bootstrap:
            raise ValueError("obs_stacks has no individual traces: set bootstrap=False")
        rf_stack, rf_stack_p, ac_stack, ext_rf_end, ext_path = external_stacks(s.obs_stacks, sta_dir, rf_time, ac_lag)
        ac_stack_r = None
        if s.obs_stacks_radial:                     # display only (results ac_obs_r)
            rp = Path(s.obs_stacks_radial.format(network=sta_dir.parent.name, station=sta_dir.name))
            if rp.exists():
                rd = np.loadtxt(rp, comments="#")
                amp = np.nanmax(np.abs(rd[:, 1]))
                ac_stack_r = np.interp(ac_lag, rd[:, 0], rd[:, 1] / (amp if amp > 0 else 1.0), left=np.nan, right=np.nan)
        log.info("  observed stacks replaced by %s (RF stored to %.2f s)", ext_path, ext_rf_end)
    ice_for_window = ice_max
    if s.rf_window_ice == "ac":                     # window from the AC-predicted ice thickness
        h_ac = (ice_info or {}).get("provisional_thickness")
        if h_ac is not None and np.isfinite(float(h_ac)):
            ice_for_window = float(h_ac)
        else:
            log.warning("  no provisional AC thickness: RF window from the thickest ice searched")
    elif s.rf_window_ice != "max":
        raise ValueError(f"unknown rf_window_ice {s.rf_window_ice!r}")
    rf_window = resolve_rf_window(s, ice_for_window, p_rf)
    if ext_rf_end is not None and rf_window[1] > ext_rf_end:
        log.info("  RF window end %.2f s clipped to the stored RF (%.2f s)", rf_window[1], ext_rf_end)
        rf_window = (rf_window[0], ext_rf_end)
    if free:
        log.info("  %d RFs (median p %.4f s/km), %d vertical ACs (median p %.4f s/km), "
                 "ice %.0f-%.0f m (%d values); RF window %.1f-%.1f s",
                 len(rf_sel), p_rf, n_z, p_ac, ice_axis[0], ice_axis[-1], len(ice_axis), *rf_window)
    else:
        log.info("  %d RFs (median p %.4f s/km), %d vertical ACs (median p %.4f s/km), ice %.0f m",
                 len(rf_sel), p_rf, n_z, p_ac, ice_max)

    lib_file = out_dir / f"library_{s.vp_relation}.npz"
    key = s.library_key(ice_arg, p_rf, p_ac, ac_settings)
    names = (("vs", "h", "rf", "ac", "rf_time", "ac_lag") + (("ice",) if free else ())
             + (("ac_r",) if s.ac_radial_misfit else ()))
    lib = None
    cached = None
    if lib_file.exists() and not overwrite:
        try:
            cached = np.load(lib_file)
            cached["key"]
        except Exception as exc:                    # unreadable (e.g. truncated) cache: recompute
            log.warning("  synthetic library unreadable (%s); recomputing", exc)
            cached = None
    if cached is not None:
        if str(cached["key"]) == key:
            lib = {k: cached[k] for k in names}
            log.info("  reusing synthetic library")
        else:
            log.info("  library settings changed; recomputing")
    if lib is None:
        h_first = None
        if s.expand_search:                         # start at the first thickness stage
            h_all = s.grids()[1]
            h_first = h_all[h_all <= s.h_stages[0] + 1e-6]
        lib = compute_library(ice_arg, p_rf, p_ac, s, ac_settings, rf_time, ac_lag, h=h_first)
        _savez(lib_file, key=key, **lib)
    raw_rf, raw_ac = lib["rf"], lib["ac"]

    rf_w = (rf_time >= rf_window[0]) & (rf_time <= rf_window[1])
    ac_w = (ac_lag >= s.ac_window[0]) & (ac_lag <= s.ac_window[1])
    noise = stack_noise(rf_sel, rf_w, ac_sel, ac_w, s, ac_settings) if s.joint_normalise == "noise" else None
    has_r = bool(s.ac_radial_misfit and ac_stack_r is not None and n_r and np.all(np.isfinite(ac_stack_r)))
    radial_joint = bool(s.ac_radial_weight) and has_r       # radial AC in the joint misfit
    if s.ac_radial_weight and not s.ac_radial_misfit:
        raise ValueError("ac_radial_weight needs ac_radial_misfit=True")
    if s.ac_radial_weight and not has_r:
        log.warning("  no radial AC stack: joint without the radial AC")
    if has_r:
        acr_window = resolve_ac_radial_window(s, ice_max)
        acr_w = (ac_lag >= acr_window[0]) & (ac_lag <= acr_window[1])

    # Fit, extending the layer-thickness grid while the best model sits at its maximum
    while True:
        lib = dict(lib)
        lib["rf"], bw = match_rf_bandwidth(raw_rf, rf_time[1] - rf_time[0], s, rf_time, rf_stack_p, rf_w)
        lib["ac"], abw = match_ac_bandwidth(raw_ac, ac_lag, s, ac_stack, ac_settings.bandpass, ac_w)
        rf_grid, ac_grid, joint = _misfit_grids(lib, rf_stack, ac_stack, rf_w, ac_w, s, noise)
        if radial_joint:
            acr_lib, rbw = match_ac_bandwidth(lib["ac_r"], ac_lag, s, ac_stack_r, ac_settings.bandpass, acr_w)
            acr_grid = WindowMisfit(acr_lib, ac_lag, acr_w, s, "ac")(ac_stack_r)
            w3 = joint_weights(rf_grid, ac_grid, s, noise, acr_grid)
            joint = w3[0] * rf_grid + w3[1] * ac_grid + w3[2] * acr_grid
        if s.expand_search:
            new_h, new_ice = _expansions(joint if joint.ndim == 3 else joint[:, :, None], lib["h"],
                                         lib.get("ice") if free else None, s, ice_axis if free else None)
            if not len(new_h) and not len(new_ice):
                break
            lib["rf"], lib["ac"] = raw_rf, raw_ac
            if len(new_h):
                log.info("  best model or 5%% contour at the layer-thickness maximum (%.0f m): extending to %.0f m",
                         lib["h"][-1], new_h[-1])
                lib = extend_library(lib, new_h, lib["ice"] if free else ice_arg, p_rf, p_ac, s, ac_settings)
            if len(new_ice):
                log.info("  best model or 5%% contour at the ice-thickness edge: adding %s m",
                         ", ".join(f"{v:.0f}" for v in new_ice))
                lib = extend_library_ice(lib, new_ice, p_rf, p_ac, s, ac_settings)
            raw_rf, raw_ac = lib["rf"], lib["ac"]
            _savez(lib_file, key=key, **{k: lib[k] for k in names})
            continue
        ih = np.unravel_index(np.argmin(joint), joint.shape)[1]
        h = lib["h"]
        if not (s.h_extend and ih >= len(h) - 1 - s.h_extend_tol and h[-1] < s.h_extend_max):
            break
        step = s.h_step()
        new_h = np.round(np.arange(h[-1] + step, min(h[-1] + s.h_extend_by, s.h_extend_max) + 1e-6, step), 6)
        if not len(new_h):
            break
        log.info("  best layer thickness at the grid maximum (%.0f m): extending to %.0f m", h[-1], new_h[-1])
        lib["rf"], lib["ac"] = raw_rf, raw_ac
        lib = extend_library(lib, new_h, ice_arg, p_rf, p_ac, s, ac_settings)
        raw_rf, raw_ac = lib["rf"], lib["ac"]
        _savez(lib_file, key=key, **{k: lib[k] for k in names})
    log.info("  synthetic RF bandwidth: %s -> effective %.2f Hz", s.rf_bandwidth, bw["rf_f_eff"])
    if not radial_joint:
        acr_grid = acr_syn = None
    acr_info = {}
    if s.ac_radial_misfit:                          # saved; in the joint only with ac_radial_weight
        if has_r:
            if not radial_joint:
                acr_lib, rbw = match_ac_bandwidth(lib["ac_r"], ac_lag, s, ac_stack_r, ac_settings.bandpass, acr_w)
                acr_grid = WindowMisfit(acr_lib, ac_lag, acr_w, s, "ac")(ac_stack_r)
            acr_info = {"acr_window_start": acr_window[0], "acr_window_end": acr_window[1],
                        "acr_sigma_extra": rbw.get("ac_sigma_extra"), "acr_f_obs": rbw.get("ac_f_obs")}
            log.info("  radial-AC misfit (%s): window %.1f-%.1f s, smoothing %.3f s",
                     f"in the joint, weight {s.ac_radial_weight:.3g}" if radial_joint else "not in the joint",
                     acr_window[0], acr_window[1], acr_info["acr_sigma_extra"])
        else:
            log.warning("  no radial AC stack: radial-AC misfit not computed")
    if s.ac_bandwidth is not None:
        log.info("  synthetic AC bandwidth: %s -> smoothing %.3f s (spectral centroid: observed %.2f Hz, "
                 "smoothed synthetics %.2f Hz)", s.ac_bandwidth, abw["ac_sigma_extra"], abw["ac_f_obs"],
                 abw.get("ac_f_eff", np.nan))

    vs, h = lib["vs"], lib["h"]
    ice = lib.get("ice")
    summary = {}
    grids = [("joint", joint), ("rf", rf_grid), ("ac", ac_grid)]
    if acr_grid is not None:
        grids.append(("acr", acr_grid))
    for name, grid in grids:
        for k, v in summarise_grid(grid, vs, h, s.contour_frac, ice).items():
            summary[f"{name}_{k}"] = v

    pars = ("vs", "h", "ice") if free else ("vs", "h")
    boot = np.empty((0, len(pars)))
    if s.bootstrap:
        log.info("  bootstrapping %d resamples", s.n_bootstrap)
        boot = bootstrap_models(lib, rf_sel, rf_w, ac_sel, ac_w, s, ac_settings, noise,
                                radial=(acr_lib, acr_w, r_sel) if radial_joint else None)
        for i, name in enumerate(pars):
            lo_, med, hi_ = np.percentile(boot[:, i], [s.boot_interval[0], 50, s.boot_interval[1]])
            summary.update({f"boot_{name}_lo": float(lo_), f"boot_{name}_p50": float(med),
                            f"boot_{name}_hi": float(hi_), f"boot_{name}_std": float(boot[:, i].std()),
                            f"boot_{name}_mean": float(boot[:, i].mean())})
        summary["boot_vs_h_corr"] = float(np.corrcoef(boot[:, :2].T)[0, 1]) if boot[:, :2].std(0).min() > 0 else 0.0

    # Reported uncertainty
    if s.uncertainty == "bootstrap":
        if not s.bootstrap:
            raise ValueError("uncertainty='bootstrap' requires bootstrap=True")
        summary["unc_method"] = f"bootstrap {s.boot_interval[0]:g}-{s.boot_interval[1]:g}% (n={s.n_bootstrap})"
        for name in pars:
            summary[f"unc_{name}_lo"] = summary[f"boot_{name}_lo"]
            summary[f"unc_{name}_hi"] = summary[f"boot_{name}_hi"]
    else:
        summary["unc_method"] = f"within {100 * s.contour_frac:g}% of minimum misfit"
        for name in pars:
            summary[f"unc_{name}_lo"] = summary[f"joint_{name}_min"]
            summary[f"unc_{name}_hi"] = summary[f"joint_{name}_max"]

    best = np.unravel_index(np.argmin(joint), joint.shape)
    # RF and AC misfits at the joint best model (to compare Vp relations: tables.relation_scores)
    summary.update(joint_rf_misfit=float(rf_grid[best]), joint_ac_misfit=float(ac_grid[best]))
    if acr_grid is not None:
        summary.update(joint_acr_misfit=float(acr_grid[best]), **acr_info)
        acr_syn = acr_lib[best]
    summary.update(bw)
    summary.update(abw)
    if radial_joint:
        w_rf, w_ac, w_r = joint_weights(rf_grid, ac_grid, s, noise, acr_grid)
        summary.update(joint_w_acr=w_r, ac_radial_weight=float(s.ac_radial_weight))
    else:
        w_rf, w_ac = joint_weights(rf_grid, ac_grid, s, noise)
        summary["ac_radial_weight"] = 0.0
    summary.update(joint_normalise=str(s.joint_normalise), joint_w_rf=w_rf, joint_w_ac=w_ac)
    if noise is not None:
        summary.update(rf_noise=noise[0], ac_noise=noise[1])
    summary.update(rf_info)
    if s.obs_stacks:
        summary.update(obs_stacks=ext_path, obs_rf_end=ext_rf_end)
    summary["ac_magnitude_threshold"] = float("nan") if no_data else ac_magnitude_threshold(sta_dir, ac_settings)
    summary.update(ice_mode=s.ice_mode, p_rf=p_rf, p_ac=p_ac, n_rf=len(rf_sel), n_ac_z=n_z, n_ac_r=n_r,
                   vp_relation=s.vp_relation, rf_window_start=rf_window[0], rf_window_end=rf_window[1],
                   h_grid_max=float(h[-1]))
    if free:
        summary.update(ice_thickness=summary["joint_best_ice"], ice_search_min=float(ice[0]),
                       ice_search_max=float(ice[-1]), ice_search_n=len(ice))
    else:
        summary["ice_thickness"] = ice_max
    summary.update({k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                    for k, v in (ice_info or {}).items()})
    saved = dataclasses.replace(s, rf_window=rf_window)
    _savez(
        res_file, vs=vs, h=h, ice=(ice if free else np.array([ice_max])),
        rf_grid=rf_grid, ac_grid=ac_grid, joint_grid=joint,
        rf_time=rf_time, rf_obs=rf_stack, rf_syn=lib["rf"][best],
        ac_lag=ac_lag, ac_obs=ac_stack,
        ac_obs_r=(ac_stack_r if ac_stack_r is not None else np.full_like(ac_lag, np.nan)),
        ac_syn=lib["ac"][best], bootstrap=boot,
        **({"ac_r_grid": acr_grid, "ac_syn_r": acr_syn} if acr_grid is not None else {}),
        summary=json.dumps(summary), settings=json.dumps(asdict(saved), default=str))
    msg = (f"  best joint model: Vs {summary['joint_best_vs']:.2f} km/s ({summary['unc_vs_lo']:.2f}-"
           f"{summary['unc_vs_hi']:.2f}), H {summary['joint_best_h']:.0f} m ({summary['unc_h_lo']:.0f}-"
           f"{summary['unc_h_hi']:.0f})")
    if free:
        msg += (f", ice {summary['joint_best_ice']:.0f} m ({summary['unc_ice_lo']:.0f}-"
                f"{summary['unc_ice_hi']:.0f})")
    log.info("%s [%s]", msg, summary["unc_method"])
    return res_file


def ac_magnitude_threshold(sta_dir, ac_settings):
    """Magnitude threshold chosen by a magnitude_ladder stack rule (NaN if none)."""
    if "magnitude_ladder" not in (ac_settings.stack_rules or {}):
        return float("nan")
    _, data, metrics = load_station_acs(sta_dir)
    rules = resolve_ac_rules(data, metrics, ac_settings.stack_rules)
    return float(rules["magnitude"][0])


def load_results(res_file):
    d = np.load(res_file)
    out = {k: d[k] for k in d.files if k not in ("summary", "settings")}
    out["summary"] = json.loads(str(d["summary"]))
    out["settings"] = json.loads(str(d["settings"]))
    if "ice" not in out:                      # results from before the free-ice option
        out["ice"] = np.array([out["summary"]["ice_thickness"]])
    return out


def slice_at_best_ice(res):
    """
    2-D (Vs, H) view of free-mode results at the best-fit ice thickness, so
    the fixed-mode figures can be reused. Fixed-mode results are returned as is.
    """
    if res["joint_grid"].ndim == 2:
        return res
    k = int(np.unravel_index(np.argmin(res["joint_grid"]), res["joint_grid"].shape)[2])
    out = dict(res)
    for g in ("rf_grid", "ac_grid", "joint_grid", "ac_r_grid"):
        if g in res:
            out[g] = res[g][:, :, k]
    out["bootstrap"] = res["bootstrap"][:, :2] if len(res["bootstrap"]) else res["bootstrap"]
    return out
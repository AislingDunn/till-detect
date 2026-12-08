"""
Preprocessing shared by receiver functions and autocorrelations:
reading the outputs of retrieval, response removal, rotation, event
metadata on traces, and windowed SNR.

Everything after `rotate_to_zrt` works on a ZRT velocity stream, so
synthetic data can join the
workflow at that point and go through identical processing.
"""
import fnmatch
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import UTCDateTime, read, read_inventory

log = logging.getLogger(__name__)


@dataclass
class PreprocessSettings:
    # RFs (Z deconvolved from R) and whitened autocorrelations are largely
    # insensitive to an instrument response shared by all components, so
    # response removal can be switched off to avoid amplifying low-frequency
    # noise on 4.5 Hz geophones. Data then stay in counts.
    remove_response: bool = True
    output: str = "VEL"
    # Low corners of the pre-filter (Hz). High corners are set from each
    # trace's sampling rate so they always sit below Nyquist.
    pre_filt_low: tuple = (0.02, 0.04)
    pre_filt_high_frac: tuple = (0.40, 0.45)   # fractions of sampling rate
    water_level: float = 60.0
    taper: float = 0.05
    # Known polarity reversals not described by the StationXML, as
    # {trace-id glob pattern: factor}, applied to the raw data before
    # anything else, e.g. {"9B.*..DPZ": -1}. Empty = no flips.
    polarity_flips: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Reading retrieval outputs
# ---------------------------------------------------------------------------
def load_event_table(sta_dir, status="ok"):
    """events.csv for a station, optionally only rows with the given status."""
    table = pd.read_csv(Path(sta_dir) / "events.csv")
    if status is not None:
        table = table[table["status"] == status]
    return table.reset_index(drop=True)


def load_inventory(sta_dir):
    return read_inventory(str(Path(sta_dir) / "station.xml"))


def read_event_stream(sta_dir, row):
    return read(str(Path(sta_dir) / row["file"]))


def apply_polarity_flips(st, flips):
    """Multiply traces whose id matches a pattern in `flips` by its factor."""
    for tr in st:
        for pattern, factor in flips.items():
            if fnmatch.fnmatch(tr.id, pattern):
                tr.data = tr.data * factor
                tr.stats.polarity_factor = factor
                break
    return st


# ---------------------------------------------------------------------------
# Response removal and rotation
# ---------------------------------------------------------------------------
def remove_response(st, inventory, settings):
    """Demean, detrend, taper and remove the instrument response."""
    st = st.copy()
    st.detrend("demean")
    st.detrend("linear")
    st.taper(settings.taper)
    if not settings.remove_response:
        return st
    for tr in st:
        fs = tr.stats.sampling_rate
        pre_filt = (*settings.pre_filt_low,
                    settings.pre_filt_high_frac[0] * fs,
                    settings.pre_filt_high_frac[1] * fs)
        tr.remove_response(inventory=inventory, output=settings.output,
                           pre_filt=pre_filt, water_level=settings.water_level)
    return st


def rotate_to_zrt(st, inventory, back_azimuth):
    """
    Rotate to Z, R, T. Z12 (or misoriented ZNE) is first rotated to ZNE
    using the azimuth/dip in the StationXML.
    """
    st = st.copy()
    if len({tr.stats.sampling_rate for tr in st}) != 1:
        raise ValueError("components have different sampling rates")

    # common time span and length (needed by the rotation)
    t0 = max(tr.stats.starttime for tr in st)
    t1 = min(tr.stats.endtime for tr in st)
    st.trim(t0, t1)
    n = min(tr.stats.npts for tr in st)
    for tr in st:
        tr.data = tr.data[:n]

    st.rotate("->ZNE", inventory=inventory)
    st.rotate("NE->RT", back_azimuth=back_azimuth)
    return st


def set_event_stats(st, row):
    """
    Attach event/station geometry from events.csv to every trace, using the
    attribute names expected by the rf package.
    """
    onset = UTCDateTime(row["arrival_time"])
    for tr in st:
        s = tr.stats
        s.onset = onset
        s.event_id = row["event_id"]
        s.event_time = UTCDateTime(row["origin_time"])
        s.event_latitude = row["event_lat"]
        s.event_longitude = row["event_lon"]
        s.event_depth = row["event_depth_km"]
        s.event_magnitude = row["magnitude"]
        s.back_azimuth = row["back_azimuth"]
        s.distance = row["distance_deg"]
        s.slowness = row["ray_param_s_per_deg"]
        s.inclination = row["incidence_angle"]
        s.phase = row["phase"]
    return st


def prepare_zrt(sta_dir, row, inventory, settings):
    """Read one event and return a ZRT velocity stream with event stats."""
    st = read_event_stream(sta_dir, row)
    st = apply_polarity_flips(st, settings.polarity_flips)
    st = remove_response(st, inventory, settings)
    st = rotate_to_zrt(st, inventory, row["back_azimuth"])
    return set_event_stats(st, row)


# ---------------------------------------------------------------------------
# Signal-to-noise
# ---------------------------------------------------------------------------
def window_rms(tr, t1, t2):
    """RMS of a trace between t1 and t2 seconds relative to its onset."""
    onset = tr.stats.onset
    data = tr.slice(onset + t1, onset + t2).data
    return float(np.sqrt(np.mean(data.astype(float) ** 2))) if len(data) else np.nan


def snr_db(tr, noise_window, signal_window):
    noise = window_rms(tr, *noise_window)
    signal = window_rms(tr, *signal_window)
    if not noise or np.isnan(noise) or np.isnan(signal):
        return np.nan
    return 20.0 * np.log10(signal / noise)

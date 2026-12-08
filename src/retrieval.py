"""
Functions for retrieving teleseismic event catalogues, station metadata and
event waveforms.

Design principles
-----------------
* Retrieval does NO quality control. Every catalogue event that meets the
  magnitude / distance / time criteria is downloaded. SNR, response removal,
  rotation and RF/AC QC all happen at the processing stage, where each
  event's metrics and pass/fail are recorded. Thresholds can then be changed
  and reported (number of events passing each step) without re-downloading.
* Waveforms are stored as raw counts in their original components (ZNE or
  Z12), one MiniSEED file per event, with the station's StationXML saved
  alongside. Nothing irreversible is applied.
* For each station, events.csv records every event with its geometry
  (distance, back azimuth, predicted arrival, ray parameter, incidence angle)
  and download status. The ray parameters are needed for the ray-parameter
  checks, and the table gives the event counts per station.

Per-station output
------------------
<station_path>/
    catalog.xml               QuakeML of all candidate events
    station.xml               StationXML with responses
    events.csv                one row per event: geometry + download status
    retrieval_settings.json   settings used for this retrieval
    EVENTS/<event_id>.mseed   raw 3-component waveforms
"""
import json
import time
import logging
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import Catalog, UTCDateTime, read_events, read_inventory
from obspy.clients.fdsn import Client
from obspy.clients.fdsn.header import FDSNNoDataException
from obspy.geodetics import gps2dist_azimuth
from obspy.taup import TauPyModel
from obspy.taup.taup_geo import calc_dist

from .utils import station_time_span

log = logging.getLogger(__name__)

# Statuses that will not change on a re-run, so are not retried by default
PERMANENT_STATUSES = {"ok", "no_data", "no_arrival", "no_channels"}


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
@dataclass
class RetrievalSettings:
    event_client: str = "ISC"
    event_catalog: str | None = None
    min_magnitude: float = 5.0
    # If fewer than min_events events are retrieved successfully (status ok)
    # at min_magnitude, events down to fallback_min_magnitude are added.
    # None disables the fallback.
    min_events: int = 5
    fallback_min_magnitude: float | None = 4.8
    distance_ranges: tuple = ((30.0, 90.0), (120.0, 180.0))
    earth_model: str = "iasp91"
    phases: tuple = ("P", "PKIKP")
    t_before: float = 60.0
    t_after: float = 150.0
    band_priority: tuple = ("HH", "BH", "EH", "SH", "DP", "GP", "CH", "DH", "GL")
    min_coverage: float = 0.95
    catalog_chunk_days: int = 365
    # Rate limiting (HTTP 429 "Too Many Requests"): pause between requests,
    # and on a 429 wait and retry, doubling the wait each time
    request_pause: float = 1.0          # s between event-service requests
    retry_wait: float = 60.0            # s before the first retry
    max_retries: int = 6                # 60+120+...+1920 s: about an hour in total
    default_data_client: str = "EARTHSCOPE"
    data_client_aliases: dict = field(default_factory=dict)

    def to_json(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2, default=str))


# ---------------------------------------------------------------------------
# Cached clients / models (created on first use, not at import)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def get_client(name, timeout=120):
    return Client(name, timeout=timeout)


@lru_cache(maxsize=None)
def get_taup_model(name="iasp91"):
    return TauPyModel(model=name)


def data_client_name(station, settings):
    """FDSN data centre for a station, from its 'Client' column."""
    raw = str(station.get("Client", "") or "").strip()
    if not raw:
        return settings.default_data_client
    return settings.data_client_aliases.get(raw.upper(), raw)


# ---------------------------------------------------------------------------
# Event catalogue
# ---------------------------------------------------------------------------
def _with_retries(func, settings, *args, **kwargs):
    """Call func, waiting and retrying when the service is rate limiting (HTTP 429)."""
    from obspy.clients.fdsn.header import FDSNTooManyRequestsException
    wait = settings.retry_wait
    for attempt in range(settings.max_retries + 1):
        try:
            return func(*args, **kwargs)
        except FDSNTooManyRequestsException:
            if attempt == settings.max_retries:
                raise
            log.warning("  rate limited by the server (HTTP 429); waiting %.0f s before retrying "
                        "(%d/%d)", wait, attempt + 1, settings.max_retries)
            time.sleep(wait)
            wait *= 2


def fetch_catalog(lat, lon, starttime, endtime, settings, min_magnitude=None):
    """
    Query the event service for all events in each distance range.

    Requests are split into chunks of settings.catalog_chunk_days to stay
    within service limits for long deployments.
    """
    client = get_client(settings.event_client)
    catalog = Catalog()

    for rmin, rmax in settings.distance_ranges:
        t0 = starttime
        while t0 < endtime:
            t1 = min(t0 + settings.catalog_chunk_days * 86400, endtime)
            kwargs = dict(
                starttime=t0, endtime=t1,
                latitude=lat, longitude=lon,
                minradius=rmin, maxradius=rmax,
                minmagnitude=settings.min_magnitude if min_magnitude is None else min_magnitude,
            )
            if settings.event_catalog:
                kwargs["catalog"] = settings.event_catalog
            try:
                catalog += _with_retries(client.get_events, settings, **kwargs)
            except FDSNNoDataException:
                pass
            time.sleep(settings.request_pause)
            t0 = t1

    # Remove duplicates (events on chunk boundaries)
    seen, unique = set(), Catalog()
    for ev in catalog:
        rid = str(ev.resource_id)
        if rid not in seen:
            seen.add(rid)
            unique.append(ev)
    unique.events.sort(key=lambda e: (e.preferred_origin() or e.origins[0]).time)
    return unique


def load_or_fetch_catalog(station, sta_dir, starttime, endtime, settings, overwrite=False,
                          min_magnitude=None, filename="catalog.xml"):
    """Catalogue for one magnitude threshold, cached in sta_dir/filename."""
    cat_file = Path(sta_dir) / filename
    if cat_file.exists() and not overwrite:
        cat = read_events(str(cat_file))
        log.info("  read %d events from existing %s", len(cat), cat_file.name)
        return cat

    mag = settings.min_magnitude if min_magnitude is None else min_magnitude
    cat = fetch_catalog(station["Latitude"], station["Longitude"], starttime, endtime, settings, mag)
    if len(cat):
        cat.write(str(cat_file), format="QUAKEML")
    log.info("  fetched %d events (M >= %g) from %s", len(cat), mag, settings.event_client)
    return cat


# ---------------------------------------------------------------------------
# Event geometry
# ---------------------------------------------------------------------------
def event_id(origin_time):
    """Event identifier used for file names (same format as before)."""
    return origin_time.strftime("%Y%m%dT%H%M%S")


def event_geometry(sta_lat, sta_lon, event, model, phases):
    """
    Geometry and predicted first arrival for one event at one station.

    Returns a dict, or None if no arrival is predicted for the phase list.
    Ray parameter is returned in s/km (as used by PyRaysum and rf) and s/deg.
    """
    origin = event.preferred_origin() or event.origins[0]
    mag = event.preferred_magnitude() or (event.magnitudes[0] if event.magnitudes else None)

    depth_known = origin.depth is not None
    depth_km = max(origin.depth / 1000.0, 0.0) if depth_known else 10.0

    # Distance on the ellipsoid, as TauP's own geographic routines do
    radius = model.model.radius_of_planet
    dist_deg = calc_dist(origin.latitude, origin.longitude, sta_lat, sta_lon,
                         radius, 0.0033528106647474805)
    dist_m, _, baz = gps2dist_azimuth(origin.latitude, origin.longitude, sta_lat, sta_lon)

    arrivals = model.get_travel_times(source_depth_in_km=depth_km,
                                      distance_in_degree=dist_deg,
                                      phase_list=list(phases))
    if not arrivals:
        return None
    arr = arrivals[0]  # earliest

    return {
        "event_id": event_id(origin.time),
        "resource_id": str(event.resource_id),
        "origin_time": str(origin.time),
        "event_lat": origin.latitude,
        "event_lon": origin.longitude,
        "event_depth_km": depth_km,
        "depth_known": depth_known,
        "magnitude": mag.mag if mag else np.nan,
        "magnitude_type": (mag.magnitude_type if mag else "") or "",
        "distance_deg": dist_deg,
        "distance_km": dist_m / 1000.0,
        "back_azimuth": baz,
        "phase": arr.name,
        "arrival_time": str(origin.time + arr.time),
        "ray_param_s_per_km": arr.ray_param / radius,
        "ray_param_s_per_deg": arr.ray_param_sec_degree,
        "incidence_angle": arr.incident_angle,
    }


# ---------------------------------------------------------------------------
# Station metadata and channel choice
# ---------------------------------------------------------------------------
def load_or_fetch_inventory(client, station, sta_dir, starttime, endtime, overwrite=False, settings=None):
    inv_file = Path(sta_dir) / "station.xml"
    if inv_file.exists() and not overwrite:
        return read_inventory(str(inv_file))

    get = (lambda **kw: _with_retries(client.get_stations, settings, **kw)) if settings else client.get_stations
    inv = get(
        network=station["Network Code"], station=station["Station"],
        location="*", channel="*",
        starttime=starttime, endtime=endtime, level="response",
    )
    inv.write(str(inv_file), format="STATIONXML")
    return inv


def is_three_component(codes):
    """
    True for the component-code sets that ObsPy's "->ZNE" rotation accepts
    using StationXML azimuth/dip: Z+N+E, Z+1+2, or 1+2+3 (e.g. GRIST GL1/GL2/GL3,
    where GL1 is vertical and the others are horizontals at arbitrary azimuths).
    """
    codes = set(codes)
    return ("Z" in codes and ({"N", "E"} <= codes or {"1", "2"} <= codes)) or {"1", "2", "3"} <= codes


def choose_channels(inventory, net, sta, time, band_priority):
    """
    Pick one three-component channel group active at `time`.

    Groups channels by (location, band+instrument code), keeps complete
    three-component groups (see is_three_component), and ranks by
    band_priority then sampling rate.
    Returns (location, channel_pattern, sampling_rate) or None.
    """
    inv = inventory.select(network=net, station=sta, time=time)
    groups = {}
    for network in inv:
        for station in network:
            for ch in station:
                key = (ch.location_code, ch.code[:2])
                groups.setdefault(key, {})[ch.code[2]] = ch

    candidates = []
    for (loc, prefix), comps in groups.items():
        keys = set(comps)
        if not is_three_component(keys):
            continue
        rate = max((c.sample_rate or 0.0) for c in comps.values())
        rank = band_priority.index(prefix) if prefix in band_priority else len(band_priority)
        candidates.append((rank, -rate, loc, prefix))

    if not candidates:
        return None
    candidates.sort()
    rank, neg_rate, loc, prefix = candidates[0]
    return loc, prefix + "?", -neg_rate


# ---------------------------------------------------------------------------
# Waveforms
# ---------------------------------------------------------------------------
def download_event_waveforms(client, net, sta, loc, chan, t1, t2, outfile, min_coverage, settings=None):
    """
    Download, check and save raw waveforms for one event.

    Returns (status, n_traces). Status is one of:
    ok, no_data, gaps, incomplete, missing_components, error:<message>
    """
    try:
        if settings is not None:
            st = _with_retries(client.get_waveforms, settings, net, sta, loc, chan, t1, t2)
        else:
            st = client.get_waveforms(net, sta, loc, chan, t1, t2)
    except FDSNNoDataException:
        return "no_data", 0
    except Exception as exc:  # network errors etc. are retried on re-run
        return f"error:{type(exc).__name__}", 0

    st.merge(method=1, fill_value=None)
    if any(np.ma.isMaskedArray(tr.data) and np.ma.is_masked(tr.data) for tr in st):
        return "gaps", len(st)

    if not is_three_component({tr.stats.channel[-1] for tr in st}):
        return "missing_components", len(st)

    window = t2 - t1
    for tr in st:
        if (tr.stats.endtime - tr.stats.starttime) < min_coverage * window:
            return "incomplete", len(st)

    for tr in st:  # plain arrays for MiniSEED writing
        tr.data = np.asarray(tr.data)
    st.write(str(outfile), format="MSEED")
    return "ok", len(st)


# ---------------------------------------------------------------------------
# One station, end to end
# ---------------------------------------------------------------------------
def _event_table(catalog, station, settings, magnitude_threshold, existing_ids=()):
    """events.csv rows for a catalogue (geometry, empty status columns)."""
    model = get_taup_model(settings.earth_model)
    rows = []
    for ev in catalog:
        geom = event_geometry(station["Latitude"], station["Longitude"], ev, model, settings.phases)
        if geom is None:
            origin = ev.preferred_origin() or ev.origins[0]
            geom = {"event_id": event_id(origin.time), "resource_id": str(ev.resource_id),
                    "origin_time": str(origin.time), "status": "no_arrival"}
        rows.append(geom)
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table["magnitude_threshold"] = magnitude_threshold

    # unique event_ids (two events in the same second, or clashing with existing ones)
    taken = set(existing_ids)
    ids = []
    for eid in table["event_id"]:
        new, k = eid, 1
        while new in taken:
            k += 1
            new = f"{eid}_{k}"
        taken.add(new)
        ids.append(new)
    table["event_id"] = ids

    for col in ("status", "location", "channels", "sampling_rate", "n_traces", "file"):
        if col not in table:
            table[col] = ""
        table[col] = table[col].fillna("").astype(object)
    return table


def _previous_run(table_file, overwrite):
    """Statuses and channel details from an earlier events.csv, keyed by resource_id."""
    if not table_file.exists() or overwrite:
        return None
    old = pd.read_csv(table_file, dtype=str, keep_default_na=False)
    return old.drop_duplicates("resource_id").set_index("resource_id")


def _apply_previous(table, old):
    if old is None or table.empty:
        return
    for col in ("location", "channels", "sampling_rate", "n_traces"):
        if col in old:
            vals = table["resource_id"].map(old[col])
            fill = (table[col] == "") & vals.notna()
            table.loc[fill, col] = vals[fill]


def _download_table(table, old, client, inventory, net, sta, sta_dir, settings, overwrite, retry_failed):
    """Download waveforms for every row of table (in place)."""
    ev_dir = Path(sta_dir) / "EVENTS"
    previous = old["status"].to_dict() if (old is not None and "status" in old) else {}
    for i, row in table.iterrows():
        if row["status"] == "no_arrival":
            continue
        outfile = ev_dir / f"{row['event_id']}.mseed"
        table.at[i, "file"] = str(outfile.relative_to(sta_dir))
        if outfile.exists() and not overwrite:
            table.at[i, "status"] = "ok"
            continue
        prev = previous.get(row["resource_id"], "")
        if prev in PERMANENT_STATUSES and prev != "ok" and not retry_failed:
            table.at[i, "status"] = prev
            continue
        arrival = UTCDateTime(row["arrival_time"])
        chosen = choose_channels(inventory, net, sta, arrival, settings.band_priority)
        if chosen is None:
            table.at[i, "status"] = "no_channels"
            continue
        loc, chan, rate = chosen
        status, ntr = download_event_waveforms(
            client, net, sta, loc, chan,
            arrival - settings.t_before, arrival + settings.t_after,
            outfile, settings.min_coverage, settings,
        )
        table.loc[i, ["status", "location", "channels", "sampling_rate", "n_traces"]] = [
            status, loc, chan, rate, ntr]


def retrieve_station(station, sta_dir, settings, overwrite=False,
                     catalog_only=False, retry_failed=False):
    """
    Catalogue, metadata and waveforms for one station.

    Events with M >= settings.min_magnitude are retrieved first. If fewer than
    settings.min_events of them are retrieved successfully, events down to
    settings.fallback_min_magnitude are added (catalogue cached separately in
    catalog_M<value>.xml). The threshold used is recorded per event
    (magnitude_threshold) and per station (retrieval_info.json).

    Re-running is safe: existing catalogues, StationXML and MiniSEED files are
    reused, and events with a permanent status (e.g. no_data) are skipped
    unless retry_failed=True. overwrite=True re-fetches everything.

    Returns a one-row summary dict for the run summary table.
    """
    sta_dir = Path(sta_dir)
    (sta_dir / "EVENTS").mkdir(parents=True, exist_ok=True)
    net, sta = station["Network Code"], station["Station"]
    starttime, endtime = station_time_span(station)
    settings.to_json(sta_dir / "retrieval_settings.json")
    table_file = sta_dir / "events.csv"

    summary = {"network": station["Network Name"], "network_code": net, "station": sta,
               "start": str(starttime), "end": str(endtime)}

    # 1. Catalogue and event table at the standard threshold
    catalog = load_or_fetch_catalog(station, sta_dir, starttime, endtime, settings, overwrite)
    summary["n_catalog"] = len(catalog)
    table = _event_table(catalog, station, settings, settings.min_magnitude)
    old = _previous_run(table_file, overwrite)
    _apply_previous(table, old)

    if catalog_only:
        if len(table):
            table.to_csv(table_file, index=False)
        summary["status"] = "catalog_only"
        return summary

    # 2. Inventory
    client = get_client(data_client_name(station, settings))
    try:
        inventory = load_or_fetch_inventory(client, station, sta_dir, starttime, endtime, overwrite,
                                            settings)
    except Exception as exc:
        log.error("  no inventory for %s.%s: %s", net, sta, exc)
        if len(table):
            table.to_csv(table_file, index=False)
        summary["status"] = "no_inventory"
        return summary

    # 3. Waveforms at the standard threshold
    if len(table):
        _download_table(table, old, client, inventory, net, sta, sta_dir, settings, overwrite, retry_failed)
    n_primary = int((table["status"] == "ok").sum()) if len(table) else 0
    mag_used = settings.min_magnitude

    # 4. Fallback to a lower magnitude if too few events were retrieved
    fb = settings.fallback_min_magnitude
    if n_primary < settings.min_events and fb is not None and fb < settings.min_magnitude:
        log.info("  only %d event(s) retrieved at M >= %g; adding M >= %g",
                 n_primary, settings.min_magnitude, fb)
        cat_fb = load_or_fetch_catalog(station, sta_dir, starttime, endtime, settings, overwrite,
                                       min_magnitude=fb, filename=f"catalog_M{fb:g}.xml")
        have = set(table["resource_id"]) if len(table) else set()
        extra = [ev for ev in cat_fb if str(ev.resource_id) not in have]
        t_fb = _event_table(extra, station, settings, fb,
                            existing_ids=table["event_id"] if len(table) else ())
        if len(t_fb):
            _apply_previous(t_fb, old)
            _download_table(t_fb, old, client, inventory, net, sta, sta_dir, settings,
                            overwrite, retry_failed)
            table = pd.concat([table, t_fb], ignore_index=True)
        mag_used = fb
        summary["n_catalog_fallback"] = len(extra)

    if len(table):
        table.to_csv(table_file, index=False)
    n_ok = int((table["status"] == "ok").sum()) if len(table) else 0
    info = {"min_magnitude_used": mag_used, "fallback_applied": mag_used != settings.min_magnitude,
            "n_ok_at_standard_threshold": n_primary, "n_ok_total": n_ok,
            "standard_min_magnitude": settings.min_magnitude,
            "fallback_min_magnitude": fb, "min_events": settings.min_events}
    (sta_dir / "retrieval_info.json").write_text(json.dumps(info, indent=2))

    counts = table["status"].value_counts().to_dict() if len(table) else {}
    summary.update({f"n_{k}": v for k, v in counts.items()})
    summary.update(min_magnitude_used=mag_used, status="done" if len(table) else "no_events")
    log.info("  status counts: %s (M >= %g)", counts, mag_used)
    return summary

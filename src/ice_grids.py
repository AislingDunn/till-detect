"""
Ice thickness (and its uncertainty) at a station from any number of named
products: gridded models (Bedmap3, BedMachine, a local radar grid, ...),
a column of the station table, or a per-station table.

config.ICE_GRIDS is a dict  name -> product spec. Products are used in the
order given. In fixed ice mode exactly one product is allowed (it fixes the
ice thickness); in free ice mode every product feeds the ice search range.

Product spec
------------
"type" (inferred if omitted):
    "raster"  : any file rasterio/GDAL reads (GeoTIFF, ...)
    "netcdf"  : netCDF / GMT .grd read with xarray
    "column"  : a column of the station table          ("column": "Ice Thickness")
    "table"   : a CSV with Network Name, Station and a column
                                                      ("file": ..., "column": ...)
Thickness, for raster / netcdf, either
    "thickness": file (raster) or variable name (netcdf, with "file")
  or
    "surface" and "bed": files/variables; thickness = surface - bed
Uncertainty (optional):
    "uncertainty": file (raster) / variable (netcdf) / column (column, table)
                   / a number in metres
    "uncertainty_file": a raster of uncertainty for a column/table thickness
Other keys:
    "crs"        : CRS of the grid coordinates (default "EPSG:3031"; use
                   "EPSG:4326" for lon/lat grids)
    "x", "y"     : netcdf coordinate names (default "x", "y"; GMT grids
                   often use "x", "y" or "lon", "lat")
    "interp"     : "nearest" (default: value of the cell containing the station)
                   or "linear" (bilinear between the surrounding grid nodes)
    "scale"      : multiply thickness and uncertainty (e.g. 1000 for km grids)
    "fallback"   : another product spec used where this one has no value

Examples
--------
    ICE_GRIDS = {
        "bedmap3":    {"type": "raster", "thickness": ".../bm3_thickness.tif",
                       "uncertainty": ".../bm3_thickness_uncertainty.tif"},
        "bedmachine": {"type": "netcdf", "file": ".../BedMachineAntarctica_V04.1.nc",
                       "thickness": "thickness", "uncertainty": "errbed"},
        "radar":      {"type": "netcdf", "file": ".../rutford_surface_bed.grd",
                       "surface": "surface", "bed": "bed", "uncertainty": 10.0},
        "radar_table": {"type": "table", "file": ".../station_results.csv",
                        "column": "radar_ice_thickness"},
    }

By default the value at the station (nearest cell) is returned; with
radius (m) the mean over cells within that distance (e.g. a seismic
footprint).
"""
import logging
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Coordinates and file access (cached: each file is opened once per run)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _transformer(crs):
    from pyproj import Transformer
    return Transformer.from_crs("EPSG:4326", crs, always_xy=True)


def to_polar_stereo(lat, lon, crs="EPSG:3031"):
    return _transformer(crs).transform(lon, lat)


@lru_cache(maxsize=None)
def _open_raster(path):
    import rasterio
    return rasterio.open(path)


@lru_cache(maxsize=None)
def _open_netcdf(path):
    import xarray as xr
    return xr.open_dataset(path)


@lru_cache(maxsize=None)
def _open_table(path):
    t = pd.read_csv(path)
    t.columns = t.columns.str.strip()
    return t.set_index(["Network Name", "Station"])


def product_type(spec):
    if "type" in spec:
        return spec["type"]
    if "column" in spec and "file" not in spec or "thickness_column" in spec:
        return "column"
    if "column" in spec:
        return "table"
    if "file" in spec:
        return "netcdf"
    return "raster"


# ---------------------------------------------------------------------------
# Samplers
# ---------------------------------------------------------------------------
def _raster_value(path, x, y, radius=None, interp="nearest"):
    src = _open_raster(str(path))
    nodata = src.nodata
    if radius is None and interp == "linear":
        # bilinear between the four surrounding cell centres
        col_f, row_f = ~src.transform * (x, y)
        c0, r0 = int(np.floor(col_f - 0.5)), int(np.floor(row_f - 0.5))
        from rasterio.windows import Window
        a = src.read(1, window=Window(c0, r0, 2, 2), boundless=True,
                     fill_value=np.nan if nodata is None else nodata).astype(float)
        if nodata is not None:
            a[a == nodata] = np.nan
        fx, fy = col_f - 0.5 - c0, row_f - 0.5 - r0
        v = (a[0, 0] * (1 - fx) * (1 - fy) + a[0, 1] * fx * (1 - fy)
             + a[1, 0] * (1 - fx) * fy + a[1, 1] * fx * fy)
        return float(v) if np.isfinite(v) else np.nan
    if radius is None:
        v = float(next(src.sample([(x, y)]))[0])
        return np.nan if (nodata is not None and v == nodata) or not np.isfinite(v) else v
    from rasterio.windows import from_bounds
    win = from_bounds(x - radius, y - radius, x + radius, y + radius, transform=src.transform)
    a = src.read(1, window=win, boundless=True, fill_value=np.nan if nodata is None else nodata).astype(float)
    if nodata is not None:
        a[a == nodata] = np.nan
    t = src.window_transform(win)
    rows, cols = np.indices(a.shape)
    xs, ys = t * (cols + 0.5, rows + 0.5)
    a[(xs - x) ** 2 + (ys - y) ** 2 > radius ** 2] = np.nan
    return float(np.nanmean(a)) if np.isfinite(a).any() else np.nan


def _netcdf_value(path, var, x, y, xname="x", yname="y", radius=None, interp="nearest"):
    da = _open_netcdf(str(path))[var]
    if radius is None:
        if interp == "linear":
            v = float(da.interp({xname: x, yname: y}, method="linear").item())
        else:
            v = float(da.sel({xname: x, yname: y}, method="nearest").item())
        return v if np.isfinite(v) else np.nan
    xs, ys = da[xname].values, da[yname].values
    sub = da.isel({xname: np.nonzero(np.abs(xs - x) <= radius)[0],
                   yname: np.nonzero(np.abs(ys - y) <= radius)[0]})
    if sub.size == 0:
        return np.nan
    yy, xx = np.meshgrid(sub[yname].values, sub[xname].values, indexing="ij")
    a = sub.transpose(yname, xname).values.astype(float)
    a[(xx - x) ** 2 + (yy - y) ** 2 > radius ** 2] = np.nan
    return float(np.nanmean(a)) if np.isfinite(a).any() else np.nan


def _num(v):
    try:
        v = float(v)
        return v if math.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def sample_product(spec, lat, lon, station=None, radius=None):
    """(thickness, uncertainty) in metres for one product; NaN where unavailable."""
    kind = product_type(spec)
    unc_spec = spec.get("uncertainty")
    th = unc = np.nan

    if kind in ("column", "table"):
        if kind == "column":
            col = spec.get("column", spec.get("thickness_column"))
            th = _num((station or {}).get(col))
            row = station or {}
        else:
            t = _open_table(str(spec["file"]))
            key = (station["Network Name"], station["Station"])
            row = t.loc[key] if key in t.index else {}
            row = row.iloc[0] if isinstance(row, pd.DataFrame) else row
            th = _num(row.get(spec["column"]) if len(row) else np.nan)
        if isinstance(unc_spec, (int, float)):
            unc = float(unc_spec)
        elif unc_spec:
            unc = _num(row.get(unc_spec) if len(row) else np.nan)
        if spec.get("uncertainty_file"):           # gridded uncertainty with a column/table thickness
            x, y = to_polar_stereo(lat, lon, spec.get("crs", "EPSG:3031"))
            unc = _raster_value(spec["uncertainty_file"], x, y, radius)
    else:
        x, y = to_polar_stereo(lat, lon, spec.get("crs", "EPSG:3031"))
        how = spec.get("interp", "nearest")
        if kind == "raster":
            get = lambda f: _raster_value(f, x, y, radius, how)
        elif kind == "netcdf":
            get = lambda v: _netcdf_value(spec["file"], v, x, y, spec.get("x", "x"), spec.get("y", "y"),
                                          radius, how)
        else:
            raise ValueError(f"unknown ice product type {kind!r}")
        if "thickness" in spec or "thickness_var" in spec:
            th = get(spec.get("thickness", spec.get("thickness_var")))
        elif "surface" in spec and "bed" in spec:
            th = get(spec["surface"]) - get(spec["bed"])
        else:
            raise ValueError("ice product needs 'thickness' or 'surface' and 'bed'")
        unc_spec = unc_spec if unc_spec is not None else spec.get("uncertainty_var")
        if isinstance(unc_spec, (int, float)):
            unc = float(unc_spec)
        elif unc_spec:
            unc = get(unc_spec)

    scale = float(spec.get("scale", 1.0))
    th, unc = th * scale, unc * scale if np.isfinite(unc) else unc
    if not np.isfinite(th) or th <= 0:          # ocean, rock or outside the grid
        th = np.nan
        if spec.get("fallback"):
            return sample_product(spec["fallback"], lat, lon, station, radius)
    return th, unc


def sample_ice_grids(lat, lon, grids, station=None, radius=None):
    """dict name -> (thickness m, uncertainty m) for every product in grids (NaN if unavailable)."""
    out = {}
    for name, spec in grids.items():
        try:
            out[name] = sample_product(spec, lat, lon, station, radius)
        except Exception as exc:
            log.warning("  %s: could not sample (%s)", name, exc)
            out[name] = (np.nan, np.nan)
    return out


def check_products(grids, ice_mode):
    """Fixed ice mode needs exactly one product; free mode at least one."""
    n = len(grids or {})
    if ice_mode == "fixed" and n != 1:
        raise ValueError(f"fixed ice mode needs exactly one product in ICE_GRIDS (found {n}: "
                         f"{', '.join(grids or {})})")
    if ice_mode == "free" and n == 0:
        raise ValueError("free ice mode needs at least one product in ICE_GRIDS")

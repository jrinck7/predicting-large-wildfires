"""NLDAS-2 hourly weather at each fire, downloaded directly from NASA GES DISC (no Earth Engine).

Replaces code/experiments/nldas/gee_nldas_hourly.js, which ran too slowly once the Earth Engine project hit its quota.
Writes data/experiments/gee_nldas/nldas_YYYY.csv in the Earth Engine layout (FOD_ID, then <VAR>_<hh> as scaled integers)
with one more hour, hh = 00..51, which code/experiments/nldas/nldas_features.py reads.

Source: NLDAS_FORA0125_H v2.0, one netCDF file per hour (about 1.9 MB), 1/8 degree, 1979-present:
  https://hydro1.gesdisc.eosdis.nasa.gov/data/NLDAS/NLDAS_FORA0125_H.2.0/YYYY/DDD/NLDAS_FORA0125_H.AYYYYMMDD.HH00.020.nc
Each file is streamed, the values at the fires that need that hour are kept, and the file is discarded,
so disk use stays small. All fire years need about 247,500 files (about 470 GB of transfer); 2012 alone
needs about 8,200 files (about 16 GB).

For a fire discovered on local date D, column hh = the file labeled D-1 04:00 UTC + hh hours (hh = 0..51).
Each file is labeled at the END of its hour (checked 2026-12-07: A20120701.1800 has time_bnds 17:00-18:00 UTC),
so the file labeled at a fire's cutoff (start of its discovery hour) is the last full hour before discovery.
code/experiments/nldas/nldas_features.py includes that file; hour 51 is needed for the latest cutoff (D+1 07:00 UTC).

Needs a free NASA Earthdata login (https://urs.earthdata.nasa.gov), with the "NASA GESDISC DATA ARCHIVE"
application approved, and ~/.netrc containing:
  machine urs.earthdata.nasa.gov login <username> password <password>
(chmod 600 ~/.netrc). Needs netCDF4 (pip install netCDF4; not in environment.yml).

Run from the repository root (my_work/Grad Project):  python code/experiments/nldas/nldas_direct.py 2012 [more years ...]   (or: all)
A year whose output file already exists is skipped.
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import netCDF4
import numpy as np
import pandas as pd
import requests

BASE = "https://hydro1.gesdisc.eosdis.nasa.gov/data/NLDAS/NLDAS_FORA0125_H.2.0"
NH = 52                                       # 51 hours + the file labeled at the latest possible cutoff
VARS = ["T", "RH", "VPD", "WIND", "PR", "CAPE"]
SCALE = np.array([10, 10, 100, 10, 100, 1], dtype=float)     # same scaled integers as the Earth Engine export
OUT = os.path.join("data", "experiments", "gee_nldas")
WORKERS = 16                                  # parallel downloads; lower if GES DISC returns errors

session = requests.Session()                                  # reads ~/.netrc for the Earthdata redirect


def url(t):
    return (f"{BASE}/{t:%Y}/{t.day_of_year:03d}/NLDAS_FORA0125_H.A{t:%Y%m%d}.{t:%H}00.020.nc")


def fetch(t):
    """Download one hourly file into memory, with retries. Returns (t, bytes)."""
    for attempt in range(6):
        try:
            r = session.get(url(t), timeout=120)
            if r.status_code == 401:
                sys.exit("401 Unauthorized: set up ~/.netrc and approve NASA GESDISC DATA ARCHIVE in Earthdata")
            r.raise_for_status()
            if not r.content.startswith(b"\x89HDF"):
                raise ValueError("not a netCDF4 file (login page?)")
            return t, r.content
        except (requests.RequestException, ValueError) as e:
            if attempt == 5:
                raise RuntimeError(f"{url(t)}: {e}")
            time.sleep(5 * (attempt + 1))


def derive(content):
    """Six fire-weather fields on the full grid, shape (6, lat, lon), NaN where masked."""
    with netCDF4.Dataset("mem.nc", memory=content) as ds:
        g = {v: np.ma.filled(ds[v][0].astype(float), np.nan)
             for v in ["Tair", "Qair", "PSurf", "Wind_E", "Wind_N", "Rainf", "CAPE"]}
    g = {v: np.where(a <= -9998, np.nan, a) for v, a in g.items()}   # fill value -9999 if not masked
    tc = g["Tair"] - 273.15                                   # K -> deg C
    p = g["PSurf"] / 1000                                     # Pa -> kPa
    q = g["Qair"]                                             # kg/kg
    es = 0.6108 * np.exp(17.27 * tc / (tc + 237.3))           # saturation vapor pressure (kPa)
    e = q * p / (0.622 + 0.378 * q)                           # actual vapor pressure (kPa)
    rh = np.minimum(100 * e / es, 100)
    vpd = np.maximum(es - e, 0)
    wind = np.hypot(g["Wind_E"], g["Wind_N"])
    return np.stack([tc, rh, vpd, wind, g["Rainf"], g["CAPE"]])


def grid_index(content, lat, lon):
    """Row and column of the 1/8-degree cell holding each fire, from the file's own coordinates."""
    with netCDF4.Dataset("mem.nc", memory=content) as ds:
        la, lo = ds["lat"][:].astype(float), ds["lon"][:].astype(float)
    row = np.rint((lat - la[0]) / (la[1] - la[0])).astype(int)
    col = np.rint((lon - lo[0]) / (lo[1] - lo[0])).astype(int)
    assert row.min() >= 0 and row.max() < len(la) and col.min() >= 0 and col.max() < len(lo)
    return row, col


def run_year(year, fires):
    out_path = os.path.join(OUT, f"nldas_{year}.csv")
    if os.path.exists(out_path):
        print(f"{year}: {out_path} exists, skipped")
        return
    f = fires[fires["year"] == year].reset_index(drop=True)
    start = pd.to_datetime(f["date"]) - pd.Timedelta(hours=20)            # D-1 04:00 UTC
    hours = pd.DatetimeIndex(sorted({s + pd.Timedelta(hours=k) for s in start.unique() for k in range(NH)}))
    # fires that need each hour, and at which column
    need = {}
    for s, idx in f.groupby(start).groups.items():
        for k in range(NH):
            need.setdefault(s + pd.Timedelta(hours=k), []).append((np.asarray(idx), k))
    print(f"{year}: {len(f):,} fires, {len(hours):,} hourly files", flush=True)

    vals = np.full((len(f), NH, len(VARS)), np.nan, dtype=np.float32)
    row = col = None
    t0 = time.time()
    with ThreadPoolExecutor(WORKERS) as pool:
        done = (r for b in range(0, len(hours), 4 * WORKERS)            # small batches keep memory low
                for r in pool.map(fetch, hours[b:b + 4 * WORKERS]))
        for n, (t, content) in enumerate(done):
            if row is None:
                row, col = grid_index(content, f["latitude"].to_numpy(), f["longitude"].to_numpy())
            grid = derive(content)
            for idx, k in need[t]:
                vals[idx, k, :] = grid[:, row[idx], col[idx]].T
            if n % 500 == 0 and n:
                rate = n / (time.time() - t0)
                print(f"  {n:,}/{len(hours):,} files, {rate:.1f}/s, about {(len(hours) - n) / rate / 60:.0f} min left",
                      flush=True)

    scaled = np.rint(vals * SCALE)                            # NaN stays NaN (masked water/coastal cells)
    cols = {"FOD_ID": f["FOD_ID"].to_numpy()}
    for h in range(NH):
        for j, v in enumerate(VARS):
            cols[f"{v}_{h:02d}"] = pd.array(scaled[:, h, j], dtype="Int32")   # integers; blank where masked
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(cols).to_csv(out_path + ".tmp", index=False)
    os.replace(out_path + ".tmp", out_path)                   # only complete files get the final name
    miss = np.isnan(vals[:, :, 0]).all(axis=1).mean()
    print(f"{year}: wrote {out_path} in {(time.time() - t0) / 60:.1f} min; {miss:.2%} of fires on masked cells",
          flush=True)


if __name__ == "__main__":
    fires = pd.read_csv(os.path.join("data", "features", "fires_for_gee.csv"))   # FOD_ID, latitude, longitude, date, year
    args = sys.argv[1:] or ["2012"]
    years = range(1992, 2025) if args == ["all"] else [int(a) for a in args]
    for y in years:
        run_year(y, fires)

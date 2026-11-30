"""Load Jacksboro sample DEM, public AWS Terrarium float DEM tiles, or OpenTopography DEMs."""
import io
import math
import os
import urllib.request
import matplotlib.cbook as cb
import numpy as np
from PIL import Image

CACHE_DIR = os.path.join(os.path.dirname(__file__), "_dem_cache")


def load_jacksboro():
    d = cb.get_sample_data("jacksboro_fault_dem.npz")
    return d["elevation"].astype(np.float64)


def latlon_to_tile(lat, lon, zoom):
    n = 2**zoom
    x = int((lon + 180.0) / 360.0 * n)
    lat_r = math.radians(lat)
    y = int((1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n)
    return zoom, x, y


def fetch_terrarium_tile(name, lat, lon, zoom=12):
    """Fetch and cache a 256x256 float elevation tile (meters) from AWS elevation-tiles-prod."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, f"{name}_z{zoom}.npy")
    if os.path.exists(cache_path):
        return np.load(cache_path)

    tz, tx, ty = latlon_to_tile(lat, lon, zoom)
    url = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{tz}/{tx}/{ty}.png"
    req = urllib.request.Request(url, headers={"User-Agent": "droplet-hydrology-bench/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = resp.read()
    im = np.asarray(Image.open(io.BytesIO(data)), dtype=np.float64)
    elev = (im[..., 0] * 256.0 + im[..., 1] + im[..., 2] / 256.0) - 32768.0
    np.save(cache_path, elev)
    return elev


def fetch_opentopo_dem(name, south, north, west, east, demtype="SRTMGL1", api_key=None):
    """Optional OpenTopography GeoTIFF/AAIGrid fetcher (requires OT_API_KEY env var or api_key)."""
    key = api_key or os.environ.get("OT_API_KEY")
    if not key:
        raise RuntimeError("Set OT_API_KEY or pass api_key to fetch directly from OpenTopography.")
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, f"{name}_{demtype}.npy")
    if os.path.exists(cache_path):
        return np.load(cache_path)

    url = (
        f"https://portal.opentopography.org/API/globaldem?"
        f"demtype={demtype}&south={south}&north={north}&west={west}&east={east}"
        f"&outputFormat=AAIGrid&API_Key={key}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "droplet-hydrology-bench/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        text = resp.read().decode("utf-8").splitlines()
    # Parse ESRI ASCII Grid header dynamically (5 or 6+ lines, NODATA_value is optional)
    header = {}
    hdr_keys = {"ncols", "nrows", "xllcorner", "yllcorner", "xllcenter", "yllcenter", "cellsize", "dx", "dy", "nodata_value"}
    idx = 0
    while idx < len(text):
        parts = text[idx].split()
        if len(parts) == 2 and parts[0].lower() in hdr_keys:
            header[parts[0].lower()] = float(parts[1])
            idx += 1
        else:
            break
    nrows = int(header["nrows"])
    ncols = int(header["ncols"])
    nodata = header.get("nodata_value", -9999.0)
    arr = np.loadtxt(text[idx:], dtype=np.float64).reshape(nrows, ncols)
    if np.any(arr == nodata):
        arr = np.where(arr == nodata, np.nanmin(np.where(arr == nodata, np.nan, arr)), arr)
    np.save(cache_path, arr)
    return arr


PRESET_TILES = {
    "canyon_az": (36.10, -112.10, 12),    # Steep Grand Canyon relief
    "meander_ms": (33.40, -91.05, 12),    # Flat Mississippi floodplain
    "fan_nv": (36.55, -116.85, 12),       # Arid Death Valley alluvial fan / basin
}


def load_dem_suite():
    dems = {"jacksboro": load_jacksboro()}
    for name, (lat, lon, z) in PRESET_TILES.items():
        dems[name] = fetch_terrarium_tile(name, lat, lon, z)
    return dems


if __name__ == "__main__":
    for name, z in load_dem_suite().items():
        print(f"{name:12s} shape={z.shape} range=[{z.min():.2f}, {z.max():.2f}] std={z.std():.2f}")

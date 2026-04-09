# rag_utils.py
import json
import numpy as np
import pandas as pd
import xarray as xr
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer

from config import (
    PERSIST_DIR,
    INDEX_PATH,
    META_PATH,
    DATA_ROOT,
    SAFE_MIN_YEAR,
    SAFE_MAX_YEAR,
)

# ---------------- variable name candidates for .nc parsing ----------------
LAT_NAMES = ["LATITUDE", "latitude", "LAT", "lat", "Y"]
LON_NAMES = ["LONGITUDE", "longitude", "LON", "lon", "X"]
TIME_NAMES = ["JULD", "juld", "TIME", "time", "REFERENCE_DATE_TIME", "time_counter", "DATE"]
PRES_NAMES = ["PRES", "pressure", "PRES_ADJUSTED", "depth", "DEPTH"]
TEMP_NAMES = ["TEMP", "temperature", "TEMP_ADJUSTED", "TEMP_QC", "TEMP_PR"]
PSAL_NAMES = ["PSAL", "salinity", "PSAL_ADJUSTED", "SALINITY", "EOSALINITY"]


def find_var(ds, candidates):
    """
    Given an xarray Dataset `ds` and a list of candidate variable names,
    return the first matching variable name found (case-insensitive).
    """
    for c in candidates:
        if c in ds.variables or c in ds.data_vars or c in ds:
            return c
    for name in ds.variables:
        for c in candidates:
            if name.lower() == c.lower():
                return name
    return None


def _is_time_safe(ts):
    """
    Check if a timestamp `ts` converts to a datetime
    with a year in a safe, realistic range.
    """
    try:
        if ts is None or pd.isna(ts):
            return False
        t = pd.to_datetime(ts, errors="coerce")
        if pd.isna(t):
            return False
        yr = int(t.year)
        return SAFE_MIN_YEAR <= yr <= SAFE_MAX_YEAR
    except Exception:
        return False


def parse_nc_profile(path):
    """Tolerant parse of one .nc file, returns dict or None."""
    try:
        ds = xr.open_dataset(path, decode_times=True, mask_and_scale=True)
    except Exception:
        try:
            ds = xr.open_dataset(path, decode_times=False, mask_and_scale=False)
        except Exception:
            return None

    lat_v = find_var(ds, LAT_NAMES)
    lon_v = find_var(ds, LON_NAMES)
    time_v = find_var(ds, TIME_NAMES)
    pres_v = find_var(ds, PRES_NAMES)
    temp_v = find_var(ds, TEMP_NAMES)
    psal_v = find_var(ds, PSAL_NAMES)

    if lat_v is None or lon_v is None:
        ds.close()
        return None

    # Extract lat/lon
    try:
        lat = float(ds[lat_v].values.ravel()[0])
        lon = float(ds[lon_v].values.ravel()[0])
    except Exception:
        try:
            lat = float(np.nanmean(np.array(ds[lat_v].values).astype(float)))
            lon = float(np.nanmean(np.array(ds[lon_v].values).astype(float)))
        except Exception:
            ds.close()
            return None

    # Extract representative time
    profile_time = None
    if time_v:
        try:
            tvals = ds[time_v].values
            t0 = tvals.ravel()[0] if hasattr(tvals, "__len__") else tvals
            cand = pd.to_datetime(t0, errors="coerce")
            if not pd.isna(cand) and _is_time_safe(cand):
                profile_time = cand.to_pydatetime()
        except Exception:
            profile_time = None

    # Extract depth/temp/psal arrays
    depth = None
    temp = None
    psal = None
    if pres_v:
        try:
            depth = np.array(ds[pres_v].values).astype(float).ravel()
        except Exception:
            depth = None
    if temp_v:
        try:
            temp = np.array(ds[temp_v].values).astype(float).ravel()
        except Exception:
            temp = None
    if psal_v:
        try:
            psal = np.array(ds[psal_v].values).astype(float).ravel()
        except Exception:
            psal = None

    ds.close()
    return {
        "id": Path(path).stem,
        "file": str(path),
        "lat": lat,
        "lon": lon,
        "time": profile_time,
        "depth": depth,
        "temp": temp,
        "psal": psal,
    }


def scan_nc_root(root_dir: Path):
    """Recursively parse all .nc files under root_dir and return list of profile dicts."""
    if not root_dir.exists():
        return []
    files = list(root_dir.rglob("*.nc"))
    profiles = []
    for f in files:
        parsed = parse_nc_profile(str(f))
        if parsed:
            profiles.append(parsed)
    return profiles


# ---------------- SBERT & FAISS ----------------
def load_sbert_model():
    """Load SentenceTransformer model once."""
    print("[INFO] Loading SBERT model all-MiniLM-L6-v2...")
    return SentenceTransformer("all-MiniLM-L6-v2")


def build_or_load_index_from_nc(model, force_rebuild: bool = False):
    """
    Load FAISS index + meta from disk if available,
    otherwise (or if force_rebuild=True) build from .nc files and persist.
    """
    if (not force_rebuild) and INDEX_PATH.exists() and META_PATH.exists():
        try:
            print("[INFO] Loading existing FAISS index and meta...")
            idx = faiss.read_index(str(INDEX_PATH))
            with META_PATH.open("r", encoding="utf-8") as f:
                meta = json.load(f)
            print(f"[INFO] Loaded index with {len(meta.get('texts', []))} documents.")
            return idx, meta
        except Exception as e:
            print(f"[WARN] Failed to load existing index, will rebuild: {e}")

    print("[INFO] Scanning .nc files and building FAISS index...")
    profiles = scan_nc_root(DATA_ROOT)
    print(f"[INFO] Parsed {len(profiles)} profiles from {DATA_ROOT.resolve()}")

    texts = []
    ids = []
    metas = []

    for p in profiles:
        mean_temp = (
            float(np.nan)
            if p.get("temp") is None
            else (float(np.nanmean(p["temp"])) if len(p["temp"]) > 0 else float(np.nan))
        )
        mean_psal = (
            float(np.nan)
            if p.get("psal") is None
            else (float(np.nanmean(p["psal"])) if len(p["psal"]) > 0 else float(np.nan))
        )
        tstr = (
            pd.to_datetime(p["time"]).isoformat()
            if p.get("time") is not None
            else "NA"
        )
        txt = (
            f"ID: {p['id']}; lat: {p['lat']:.4f}; lon: {p['lon']:.4f}; "
            f"time: {tstr}; mean_temp: {mean_temp}; mean_psal: {mean_psal}"
        )
        texts.append(txt)
        ids.append(p["id"])
        metas.append(
            {
                "file": p["file"],
                "lat": p["lat"],
                "lon": p["lon"],
                "time": tstr,
                "mean_temp": mean_temp,
                "mean_psal": mean_psal,
            }
        )

    # If still nothing, DO NOT use sample docs – return empty index
    if len(texts) == 0:
        print("[WARN] No .nc profiles found or parsed. FAISS index will be empty.")
        return None, {"ids": [], "texts": [], "metas": []}

    # Encode texts
    embs = model.encode(texts, show_progress_bar=False)
    embs = np.array(embs).astype("float32")
    faiss.normalize_L2(embs)
    dim = embs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embs)

    # Persist to disk
    try:
        faiss.write_index(index, str(INDEX_PATH))
        with META_PATH.open("w", encoding="utf-8") as f:
            json.dump(
                {"ids": ids, "texts": texts, "metas": metas},
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(f"[INFO] FAISS index and meta saved with {len(texts)} documents.")
    except Exception as e:
        print(f"[WARN] Could not save index/meta: {e}")

    return index, {"ids": ids, "texts": texts, "metas": metas}


# --------- GLOBALS ---------
print("[INFO] Initializing SBERT model and FAISS index...")
_sbert_model = load_sbert_model()
_faiss_index, _faiss_meta = build_or_load_index_from_nc(_sbert_model)
print("[INFO] Initial SBERT + FAISS ready.")


def get_sbert_model():
    return _sbert_model


def get_faiss_index_meta():
    return _faiss_index, _faiss_meta


def rebuild_index():
    """Force rebuild FAISS index from nc files."""
    global _faiss_index, _faiss_meta
    _faiss_index, _faiss_meta = build_or_load_index_from_nc(_sbert_model, force_rebuild=True)
    return _faiss_index, _faiss_meta

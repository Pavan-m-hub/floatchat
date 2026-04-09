#!/usr/bin/env python3

from flask import (
    Flask,
    request,
    session,
    render_template,
    render_template_string,
    redirect,
    url_for,
    jsonify,
)
import os
import html
import time
from datetime import datetime
from pathlib import Path
import json

import numpy as np
import faiss
import pandas as pd
import xarray as xr

import matplotlib
matplotlib.use("Agg")  # safe for server-side

from rag_utils import get_sbert_model, get_faiss_index_meta, rebuild_index
from gemini_utils import generate_with_gemini
from tts_utils import speak_text_tts_to_file
from ut import PAGE_TEMPLATE  # your chat UI template


# ---------------- FLASK APP CONFIG ----------------
app = Flask(__name__)
app.secret_key = os.urandom(24)


# ============================================================
# FLOATCHAT CHAT HELPERS
# ============================================================
def build_messages_html(messages):
    """
    Convert a list of messages into HTML message bubbles.
    Each message: {'role': 'user'|'bot', 'text': str, 'ts': float}
    """
    parts = []
    for m in reversed(messages):
        ts = datetime.fromtimestamp(m.get("ts", time.time())).strftime("%I:%M %p")
        txt = html.escape(m.get("text", "") or "")
        cls = "user" if m["role"] == "user" else "bot"
        who = "You" if m["role"] == "user" else "FloatChat"
        parts.append(
            f'<div class="bubble {cls}"><div>{txt}</div>'
            f'<div class="meta">{who} • {ts}</div></div>'
        )
    return "\n".join(parts)


# ============================================================
# ARGO EXPLORER HELPERS / GLOBALS (for /about page)
# ============================================================

# Path for explorer .nc files
DATA_ROOT_EXPLORER = Path(__file__).parent / "nc_uploads"

SAFE_MIN_YEAR = 1900
SAFE_MAX_YEAR = 2100
SAFE_UI_MIN = datetime(SAFE_MIN_YEAR, 1, 1).date()
SAFE_UI_MAX = datetime(SAFE_MAX_YEAR, 12, 31).date()

# Variable name candidates
LAT_NAMES = ["LATITUDE", "latitude", "LAT", "lat", "Y"]
LON_NAMES = ["LONGITUDE", "longitude", "LON", "lon", "X"]
TIME_NAMES = ["JULD", "juld", "TIME", "time", "REFERENCE_DATE_TIME", "time_counter", "DATE"]
PRES_NAMES = ["PRES", "pressure", "PRES_ADJUSTED", "depth", "DEPTH"]
TEMP_NAMES = ["TEMP", "temperature", "TEMP_ADJUSTED", "TEMP_QC", "TEMP_PR"]
PSAL_NAMES = ["PSAL", "salinity", "PSAL_ADJUSTED", "SALINITY", "EOSALINITY"]

# In-memory state for explorer
PROFILES = []        # list of dicts: {id, file, lat, lon, time, temp, psal, pres}
DF_PROFILES = pd.DataFrame()


def find_var_explorer(ds, candidates):
    for c in candidates:
        if c in ds.variables or c in ds.data_vars or c in ds:
            return c
    for name in ds.variables:
        for c in candidates:
            if name.lower() == c.lower():
                return name
    return None


def _is_time_safe_explorer(ts):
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


def parse_nc_profile_explorer(path):
    """Parse a single .nc file; return dict or None."""
    try:
        ds = xr.open_dataset(path, decode_times=True, mask_and_scale=True)
    except Exception:
        try:
            ds = xr.open_dataset(path, decode_times=False, mask_and_scale=False)
        except Exception:
            return None

    lat_v = find_var_explorer(ds, LAT_NAMES)
    lon_v = find_var_explorer(ds, LON_NAMES)
    time_v = find_var_explorer(ds, TIME_NAMES)
    pres_v = find_var_explorer(ds, PRES_NAMES)
    temp_v = find_var_explorer(ds, TEMP_NAMES)
    psal_v = find_var_explorer(ds, PSAL_NAMES)

    if lat_v is None or lon_v is None:
        ds.close()
        return None

    try:
        lat = float(np.ravel(ds[lat_v].values)[0])
        lon = float(np.ravel(ds[lon_v].values)[0])
    except Exception:
        ds.close()
        return None

    profile_time = None
    if time_v:
        try:
            tvals = ds[time_v].values
            t0 = np.ravel(tvals)[0]
            cand = pd.to_datetime(t0, errors="coerce")
            if not pd.isna(cand) and _is_time_safe_explorer(cand):
                profile_time = cand.to_pydatetime()
        except Exception:
            profile_time = None

    temp = None
    psal = None
    pres = None
    if temp_v:
        try:
            temp = np.array(ds[temp_v].values).astype(float).ravel()
        except Exception:
            pass
    if psal_v:
        try:
            psal = np.array(ds[psal_v].values).astype(float).ravel()
        except Exception:
            pass
    if pres_v:
        try:
            pres = np.array(ds[pres_v].values).astype(float).ravel()
        except Exception:
            pass

    ds.close()
    return {
        "id": Path(path).stem,
        "file": str(path),
        "lat": lat,
        "lon": lon,
        "time": profile_time,
        "temp": temp,
        "psal": psal,
        "pres": pres,
    }


def scan_nc_root_explorer(root_dir: Path):
    files = list(root_dir.rglob("*.nc"))
    profiles = []
    for f in files:
        parsed = parse_nc_profile_explorer(str(f))
        if parsed:
            profiles.append(parsed)
    return profiles


def build_profiles_df_explorer(profiles):
    rows = []
    for p in profiles:
        psal = p.get("psal")
        temp = p.get("temp")
        mean_psal = float(np.nan) if psal is None else np.nanmean(psal)
        mean_temp = float(np.nan) if temp is None else np.nanmean(temp)
        rows.append(
            {
                "id": p["id"],
                "file": p["file"],
                "lat": p["lat"],
                "lon": p["lon"],
                "time": p["time"],
                "mean_psal": mean_psal,
                "mean_temp": mean_temp,
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty and "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], errors="coerce")
    return df


def get_candidate_date_range_explorer():
    global DF_PROFILES
    if DF_PROFILES.empty or DF_PROFILES["time"].dropna().empty:
        candidate_start = SAFE_UI_MIN
        candidate_end = datetime.utcnow().date()
    else:
        parsed_times = pd.to_datetime(DF_PROFILES["time"], errors="coerce").dropna()
        if parsed_times.empty:
            candidate_start = SAFE_UI_MIN
            candidate_end = datetime.utcnow().date()
        else:
            candidate_start = max(SAFE_UI_MIN, parsed_times.min().date())
            candidate_end = min(SAFE_UI_MAX, parsed_times.max().date())
    return candidate_start, candidate_end


def filter_profiles_by_date_explorer(date_min, date_max):
    global DF_PROFILES
    if DF_PROFILES.empty:
        return pd.DataFrame()

    df = DF_PROFILES.copy()
    t0 = pd.to_datetime(date_min)
    t1 = pd.to_datetime(date_max) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    mask_time = (df["time"].notna()) & (df["time"] >= t0) & (df["time"] <= t1)
    df_filtered = df[mask_time].copy()
    return df_filtered


def clean_pair_explorer(x, y):
    if x is None or y is None:
        return None, None
    x = np.array(x).astype(float).ravel()
    y = np.array(y).astype(float).ravel()
    if x.shape != y.shape:
        m = min(x.size, y.size)
        x = x[:m]
        y = y[:m]
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() == 0:
        return None, None
    return x[mask], y[mask]


# ============================================================
# ROUTES – HOME + CHAT
# ============================================================

@app.route("/")
def home():
    return render_template("index.html", title="Home", active="home")


@app.route("/chat", methods=["GET", "POST"])
def chat():
    # Get model + FAISS
    sbert_model = get_sbert_model()
    faiss_index, faiss_meta = get_faiss_index_meta()

    if "messages" not in session:
        session["messages"] = []

    messages = session["messages"]
    tts_url = None

    if request.method == "POST":
        # Clear conversation
        if request.form.get("clear") == "1":
            session["messages"] = []
            return redirect("/chat")

        # Rebuild FAISS index
        if request.form.get("rebuild") == "1":
            rebuild_index()
            messages.append(
                {
                    "role": "bot",
                    "text": "🔁 FAISS index rebuilt from current .nc files in 'nc_uploads'.",
                    "ts": time.time(),
                }
            )

        # Normal chat
        else:
            text = (request.form.get("message") or "").strip()
            if text:
                # 1. user message
                messages.append(
                    {
                        "role": "user",
                        "text": text,
                        "ts": time.time(),
                    }
                )

                # 2. retrieval
                retrieved = []
                try:
                    q_emb = sbert_model.encode([text], show_progress_bar=False)
                    q_emb = np.array(q_emb).astype("float32")
                    faiss.normalize_L2(q_emb)

                    if faiss_index is not None:
                        D, I = faiss_index.search(q_emb, k=3)
                        texts = faiss_meta.get("texts", [])
                        for idx in I[0]:
                            if 0 <= idx < len(texts):
                                retrieved.append(texts[idx])
                    else:
                        texts = faiss_meta.get("texts", []) if faiss_meta else []
                        retrieved = texts[:3]
                except Exception as e:
                    print(f"[WARN] Retrieval error: {e}")
                    retrieved = []

                # 3. Gemini response
                bot_text = generate_with_gemini(text, retrieved, faiss_meta)
                messages.append(
                    {
                        "role": "bot",
                        "text": bot_text,
                        "ts": time.time(),
                    }
                )

                # 4. TTS
                tts_url = speak_text_tts_to_file(bot_text)

        session["messages"] = messages

    messages_html = build_messages_html(messages)
    return render_template_string(
        PAGE_TEMPLATE,
        messages_html=messages_html,
        tts_url=tts_url,
        loading=False,
    )


# ============================================================
# ROUTES – ARGO EXPLORER (ABOUT PAGE)
# ============================================================

@app.route("/about", methods=["GET"])
def about():
    """
    Advanced Argo Explorer UI integrated as the /about page.
    """
    global PROFILES, DF_PROFILES

    candidate_start, candidate_end = get_candidate_date_range_explorer()
    date_min_str = request.args.get("date_min")
    date_max_str = request.args.get("date_max")
    map_mode = request.args.get("map_mode", "Scatter (locations)")
    selected_id = request.args.get("profile_id", "")

    try:
        date_min = (
            datetime.strptime(date_min_str, "%Y-%m-%d").date()
            if date_min_str
            else candidate_start
        )
    except Exception:
        date_min = candidate_start

    try:
        date_max = (
            datetime.strptime(date_max_str, "%Y-%m-%d").date()
            if date_max_str
            else candidate_end
        )
    except Exception:
        date_max = candidate_end

    # clamp
    date_min = max(SAFE_UI_MIN, min(date_min, SAFE_UI_MAX))
    date_max = max(SAFE_UI_MIN, min(date_max, SAFE_UI_MAX))
    if date_max < date_min:
        date_max = date_min

    # filtered for table/map
    df_filtered = filter_profiles_by_date_explorer(date_min, date_max)
    df_map = df_filtered.copy()

    if not df_map.empty:
        if "salinity" in map_mode.lower():
            df_map["value"] = df_map["mean_psal"]
        elif "temperature" in map_mode.lower():
            df_map["value"] = df_map["mean_temp"]
        else:
            df_map["value"] = np.nan
        df_map = df_map.dropna(subset=["lat", "lon"])

    # rows for table
    table_rows = []
    if not df_map.empty:
        table_rows = (
            df_map[["id", "lat", "lon", "time", "file"]]
            .sort_values("time", ascending=False)
            .reset_index(drop=True)
            .to_dict(orient="records")
        )

    # points for Leaflet map
    map_points = []
    if not df_map.empty:
        mp = df_map[["id", "lat", "lon", "time", "mean_temp", "mean_psal"]].copy()
        mp["time"] = mp["time"].astype(str)
        map_points = mp.to_dict(orient="records")
    map_points_json = json.dumps(map_points, default=str)

    # summary stats & time histogram
    summary_stats = None
    time_hist = None
    scatter_temp_range = None

    if not df_filtered.empty:
        temp_series = df_filtered["mean_temp"]
        psal_series = df_filtered["mean_psal"]

        summary_stats = {
            "count": int(len(df_filtered)),
            "temp_min": float(np.nanmin(temp_series)) if temp_series.notna().any() else None,
            "temp_max": float(np.nanmax(temp_series)) if temp_series.notna().any() else None,
            "temp_mean": float(np.nanmean(temp_series)) if temp_series.notna().any() else None,
            "psal_min": float(np.nanmin(psal_series)) if psal_series.notna().any() else None,
            "psal_max": float(np.nanmax(psal_series)) if psal_series.notna().any() else None,
            "psal_mean": float(np.nanmean(psal_series)) if psal_series.notna().any() else None,
        }

        if temp_series.notna().any():
            scatter_temp_range = {
                "t_min": float(np.nanmin(temp_series)),
                "t_max": float(np.nanmax(temp_series)),
            }

        df_time = df_filtered.dropna(subset=["time"]).copy()
        if not df_time.empty:
            df_time["date"] = df_time["time"].dt.date
            hist = (
                df_time.groupby("date")
                .size()
                .reset_index(name="count")
                .sort_values("date")
            )
            time_hist = {
                "dates": [d.isoformat() for d in hist["date"]],
                "counts": hist["count"].tolist(),
            }

    # Profile selector + stats
    id_list = [p["id"] for p in PROFILES]
    selected_profile = None
    mean_temp = None
    mean_psal = None
    profile_time = None
    has_temp_plot = False
    has_psal_plot = False

    if selected_id and selected_id in id_list:
        selected_profile = next((p for p in PROFILES if p["id"] == selected_id), None)
        if selected_profile:
            temp = selected_profile.get("temp")
            psal = selected_profile.get("psal")
            pres = selected_profile.get("pres")
            if temp is not None and pres is not None:
                has_temp_plot = True
            if psal is not None and pres is not None:
                has_psal_plot = True
            if temp is not None and np.isfinite(np.nanmean(temp)):
                mean_temp = float(np.nanmean(temp))
            if psal is not None and np.isfinite(np.nanmean(psal)):
                mean_psal = float(np.nanmean(psal))
            profile_time = selected_profile.get("time")

    scan_status = request.args.get("scan_status")
    profiles_count = request.args.get("profiles_count")

    return render_template(
        "about.html",   # explorer template
        data_root=str(DATA_ROOT_EXPLORER),
        date_min=date_min.strftime("%Y-%m-%d"),
        date_max=date_max.strftime("%Y-%m-%d"),
        map_mode=map_mode,
        map_modes=["Scatter (locations)", "Heatmap (salinity)", "Heatmap (temperature)"],
        table_rows=table_rows,
        has_profiles=len(PROFILES) > 0,
        profile_ids=id_list,
        selected_id=selected_id,
        has_temp_plot=has_temp_plot,
        has_psal_plot=has_psal_plot,
        mean_temp=mean_temp,
        mean_psal=mean_psal,
        profile_time=profile_time,
        scan_status=scan_status,
        profiles_count=profiles_count,
        summary_stats=summary_stats,
        time_hist=time_hist,
        scatter_temp_range=scatter_temp_range,
        map_points_json=map_points_json,
        title="Explorer",
        active="about",
    )


@app.route("/about/scan", methods=["POST"])
def argo_scan():
    """Scan directory for .nc files and rebuild profiles + DataFrame."""
    global PROFILES, DF_PROFILES

    if not DATA_ROOT_EXPLORER.exists():
        return redirect(
            url_for("about", scan_status="not_found", profiles_count=0)
        )

    profiles = scan_nc_root_explorer(DATA_ROOT_EXPLORER)
    PROFILES = profiles
    DF_PROFILES = build_profiles_df_explorer(profiles)

    return redirect(
        url_for("about", scan_status="ok", profiles_count=len(profiles))
    )


@app.route("/profile_json/<profile_id>.json")
def profile_json(profile_id):
    """Return JSON arrays for a profile for interactive Plotly charts."""
    global PROFILES
    prof = next((p for p in PROFILES if p["id"] == profile_id), None)
    if prof is None:
        return jsonify({"error": "Profile not found"}), 404

    pres = prof.get("pres")
    temp = prof.get("temp")
    psal = prof.get("psal")

    t_x, t_y = (
        clean_pair_explorer(temp, pres)
        if (temp is not None and pres is not None)
        else (None, None)
    )
    s_x, s_y = (
        clean_pair_explorer(psal, pres)
        if (psal is not None and pres is not None)
        else (None, None)
    )

    return jsonify(
        {
            "id": profile_id,
            "pres_for_temp": t_y.tolist() if t_y is not None else None,
            "temp": t_x.tolist() if t_x is not None else None,
            "pres_for_psal": s_y.tolist() if s_y is not None else None,
            "psal": s_x.tolist() if s_x is not None else None,
        }
    )


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

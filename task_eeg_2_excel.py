import os, re, glob
import numpy as np
import pandas as pd
from datetime import datetime

BASE_DIR = r"F:\eeg"
RAW_DIR  = os.path.join(BASE_DIR, "data", "raw")
OUT_DIR  = os.path.join(BASE_DIR, "results", "emotions_all")
XLSX_PATH = os.path.join(OUT_DIR, "preprocessing_results.xlsx")

PRE_SEC  = 20
POST_SEC = 60
BIN_SEC  = 1
SMOOTH_WIN = 5

PM_METRICS = [
    ("PM.Stress.Scaled",      "Stress"),
    ("PM.Attention.Scaled",   "Attention"),
    ("PM.Engagement.Scaled",  "Engagement"),
    ("PM.Interest.Scaled",    "Interest"),
    ("PM.Excitement.Scaled",  "Excitement"),
    ("PM.Relaxation.Scaled",  "Relaxation"),
    ("PM.Focus.Scaled",       "Focus"),
]

STIM_RE = re.compile(r"^(VK|TG)_[A-Z0-9]+_(INFO|COM|THR)$")

os.makedirs(OUT_DIR, exist_ok=True)

def _detect_sep(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        f.readline()
        hdr = f.readline()
    return ";" if hdr.count(";") >= hdr.count(",") else ","

def load_raw(path):
    for sep in [_detect_sep(path), ",", ";"]:
        try:
            df = pd.read_csv(path, sep=sep, skiprows=1, engine="python")
            if "Timestamp" in df.columns:
                df["Timestamp"] = pd.to_numeric(df["Timestamp"], errors="coerce")
                return df.dropna(subset=["Timestamp"])
        except Exception:
            pass
    raise RuntimeError(f"RAW load failed: {path}")

def load_markers(path):
    df = pd.read_csv(path, sep=None, engine="python")
    df["latency"] = pd.to_numeric(df["latency"], errors="coerce")
    df = df.dropna(subset=["latency"])
    df["marker_value"] = df["marker_value"].astype(str)
    return df

def list_sids():
    files = glob.glob(os.path.join(RAW_DIR, "*_RAW DATA*.csv"))
    sids = []
    for f in files:
        m = re.match(r"(\d+)_", os.path.basename(f))
        if m:
            sids.append(int(m.group(1)))
    return sorted(set(sids))

def find_raw(sid):
    p = glob.glob(os.path.join(RAW_DIR, f"{sid}_RAW DATA*.csv"))
    return p[0] if p else None

def find_marker(sid):
    p = glob.glob(os.path.join(RAW_DIR, f"{sid}_*intervalMarker*.csv"))
    return p[0] if p else None

def extract_curve(raw, event_time, metric):
    w = raw[(raw["Timestamp"] >= event_time-PRE_SEC) &
            (raw["Timestamp"] <= event_time+POST_SEC)][["Timestamp", metric]].copy()
    w[metric] = pd.to_numeric(w[metric], errors="coerce")
    w = w.dropna(subset=[metric])
    if w.empty:
        return None
    w["t_rel"] = w["Timestamp"] - event_time
    base = w[(w["t_rel"] >= -PRE_SEC) & (w["t_rel"] < 0)][metric]
    if base.empty:
        return None
    w["val"] = w[metric] - base.mean()
    w["t_bin"] = np.round(w["t_rel"] / BIN_SEC).astype(int)
    return w.groupby("t_bin")["val"].mean().sort_index()

def smooth(s):
    return s.rolling(window=SMOOTH_WIN, center=True, min_periods=1).mean()

def compute_grand(stim, sids):
    per_metric = {short: [] for _, short in PM_METRICS}
    for sid in sids:
        raw_p = find_raw(sid)
        mk_p  = find_marker(sid)
        if not raw_p or not mk_p:
            continue
        raw = load_raw(raw_p)
        mk  = load_markers(mk_p)
        mk = mk[mk["marker_value"] == stim]
        if mk.empty:
            continue
        t0 = raw["Timestamp"].iloc[0]
        event_times = t0 + mk["latency"].values
        for metric, short in PM_METRICS:
            curves = []
            for et in event_times:
                c = extract_curve(raw, et, metric)
                if c is not None:
                    curves.append(c)
            if curves:
                df = pd.concat(curves, axis=1)
                per_metric[short].append(df.mean(axis=1))
    stats = {}
    for short, curves in per_metric.items():
        if not curves:
            continue
        df = pd.concat(curves, axis=1)
        mean = smooth(df.mean(axis=1))
        sem  = smooth(df.std(axis=1) / np.sqrt(df.notna().sum(axis=1).clip(lower=1)))
        stats[short] = (mean, sem, len(curves))
    return stats

sids = [sid for sid in list_sids() if sid != 0]

stimuli = set()
for sid in sids:
    mp = find_marker(sid)
    if mp:
        mk = load_markers(mp)
        stimuli |= set(v for v in mk["marker_value"] if STIM_RE.match(v))
stimuli = sorted(stimuli)

rows = []
for stim in stimuli:
    stats = compute_grand(stim, sids)
    for short, (mean, sem, nsub) in stats.items():
        df = pd.concat([mean.rename("mean"), sem.rename("sem")], axis=1).reset_index()
        df = df.rename(columns={"index": "t_sec"})
        df["stimulus"] = stim
        df["metric"] = short
        df["n_subjects"] = nsub
        rows.append(df[["stimulus", "metric", "t_sec", "mean", "sem", "n_subjects"]])

grand_df = pd.concat(rows, ignore_index=True)

meta_df = pd.DataFrame([
    ("export_datetime", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    ("RAW_DIR", RAW_DIR),
    ("OUT_DIR", OUT_DIR),
    ("PRE_SEC", PRE_SEC),
    ("POST_SEC", POST_SEC),
    ("BIN_SEC", BIN_SEC),
    ("SMOOTH_WIN", SMOOTH_WIN),
    ("latency_units", "seconds"),
    ("n_subjects", len(sids)),
    ("n_stimuli", len(stimuli)),
    ("stimuli_list", ", ".join(stimuli)),
], columns=["key", "value"])

with pd.ExcelWriter(XLSX_PATH, engine="openpyxl") as w:
    grand_df.to_excel(w, sheet_name="grand_mean", index=False)
    meta_df.to_excel(w, sheet_name="meta", index=False)

print(XLSX_PATH)

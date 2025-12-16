import os, re, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = r"F:\eeg"
RAW_DIR  = os.path.join(BASE_DIR, "data", "raw")
OUT_DIR  = os.path.join(BASE_DIR, "results", "emotions_all")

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

METRIC_COLORS = {
    "Stress":      "#d62728",
    "Attention":   "#ff7f0e",
    "Engagement":  "#2ca02c",
    "Interest":    "#9467bd",
    "Excitement":  "#c0392b",
    "Relaxation":  "#17becf",
    "Focus":       "#1f77b4",
}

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
                df = df.dropna(subset=["Timestamp"])
                return df
        except Exception:
            pass
    raise RuntimeError(f"RAW load failed: {path}")

def load_markers(path):
    df = pd.read_csv(path, sep=None, engine="python")
    if "latency" not in df.columns or "marker_value" not in df.columns:
        raise RuntimeError(f"Marker format unexpected: {path}")
    df["latency"] = pd.to_numeric(df["latency"], errors="coerce")
    df = df.dropna(subset=["latency"])
    df["marker_value"] = df["marker_value"].astype(str)
    return df

def find_raw(sid):
    p = glob.glob(os.path.join(RAW_DIR, f"{sid}_RAW DATA*.csv"))
    return p[0] if p else None

def find_marker(sid):
    p = glob.glob(os.path.join(RAW_DIR, f"{sid}_*intervalMarker*.csv"))
    return p[0] if p else None

def list_sids():
    files = glob.glob(os.path.join(RAW_DIR, "*_RAW DATA*.csv"))
    sids = []
    for f in files:
        m = re.match(r"(\d+)_", os.path.basename(f))
        if m:
            sids.append(int(m.group(1)))
    return sorted(set(sids))

def extract_curve(raw, event_time, metric):
    if metric not in raw.columns:
        return None, "metric_missing"
    w = raw[(raw["Timestamp"] >= event_time-PRE_SEC) &
            (raw["Timestamp"] <= event_time+POST_SEC)][["Timestamp", metric]].copy()
    w[metric] = pd.to_numeric(w[metric], errors="coerce")
    w = w.dropna(subset=[metric])
    if w.empty:
        return None, "no_metric_points"
    w["t_rel"] = w["Timestamp"] - event_time
    base = w[(w["t_rel"] >= -PRE_SEC) & (w["t_rel"] < 0)][metric]
    if base.empty:
        return None, "no_baseline"
    w["val"] = w[metric] - base.mean()
    w["t_bin"] = np.round(w["t_rel"] / BIN_SEC).astype(int)
    curve = w.groupby("t_bin")["val"].mean().sort_index()
    curve = curve[(curve.index >= -PRE_SEC) & (curve.index <= POST_SEC)]
    if curve.empty:
        return None, "curve_empty"
    return curve, None

def smooth_series(s):
    return s.rolling(window=SMOOTH_WIN, center=True, min_periods=1).mean()

def compute_grand(stim, sids):
    per_metric_subj_curves = {short: [] for _, short in PM_METRICS}
    reasons = {}
    for sid in sids:
        raw_path = find_raw(sid)
        mk_path  = find_marker(sid)
        if not raw_path or not mk_path:
            continue
        raw = load_raw(raw_path)
        mk  = load_markers(mk_path)
        mk = mk[mk["marker_value"] == stim]
        if mk.empty:
            continue
        t0 = float(raw["Timestamp"].iloc[0])
        event_times = t0 + mk["latency"].astype(float).values
        for metric, short in PM_METRICS:
            ev_curves = []
            for et in event_times:
                c, r = extract_curve(raw, float(et), metric)
                if c is None:
                    reasons[f"{short}:{r}"] = reasons.get(f"{short}:{r}", 0) + 1
                    continue
                ev_curves.append(c)
            if not ev_curves:
                continue
            df_ev = pd.concat(ev_curves, axis=1)
            subj_curve = df_ev.mean(axis=1, skipna=True).sort_index()
            per_metric_subj_curves[short].append(subj_curve)
    stats = {}
    for _, short in PM_METRICS:
        curves = per_metric_subj_curves[short]
        if not curves:
            stats[short] = None
            continue
        df = pd.concat(curves, axis=1).sort_index()
        mean = df.mean(axis=1, skipna=True)
        std  = df.std(axis=1, skipna=True)
        n_eff = df.notna().sum(axis=1).clip(lower=1)
        sem = std / np.sqrt(n_eff)
        stats[short] = {"mean": mean, "sem": sem, "n_subjects": len(curves)}
    return stats, reasons

def robust_ylim(stats_dict, q=0.99):
    vals = []
    for v in stats_dict.values():
        if v is None:
            continue
        m = v["mean"]
        if m is not None and not m.empty:
            vals.append(m.values)
    if not vals:
        return None
    x = np.concatenate(vals)
    lo = np.quantile(x, 1-q)
    hi = np.quantile(x, q)
    pad = 0.15 * max(1e-6, (hi - lo))
    return (lo - pad, hi + pad)

sids = [sid for sid in list_sids() if sid != 0]
print(f"[init] subjects: {sids} (n={len(sids)})")

stimuli = set()
for sid in sids:
    mk_path = find_marker(sid)
    if not mk_path:
        continue
    mk = load_markers(mk_path)
    stimuli |= set(v for v in mk["marker_value"] if STIM_RE.match(v))

stimuli = sorted(stimuli)
print(f"[init] stimuli found: {len(stimuli)}")
if len(stimuli) <= 80:
    print("       ", stimuli)

saved = 0
skipped = 0

for si, stim in enumerate(stimuli, 1):
    print(f"\n[{si}/{len(stimuli)}] {stim}")
    stats, reasons = compute_grand(stim, sids)
    if all(stats[short] is None for _, short in PM_METRICS):
        print("  -> SKIP (no usable metrics)")
        if reasons:
            top = sorted(reasons.items(), key=lambda x: x[1], reverse=True)[:6]
            print("  -> top reasons:", top)
        skipped += 1
        continue
    ylim = robust_ylim(stats, q=0.99)
    fig_h = 1.35 * len(PM_METRICS) + 1.2
    fig, axes = plt.subplots(len(PM_METRICS), 1, sharex=True, figsize=(11, fig_h))
    if len(PM_METRICS) == 1:
        axes = [axes]
    for ax, (metric, short) in zip(axes, PM_METRICS):
        v = stats[short]
        color = METRIC_COLORS.get(short, "#1f77b4")
        if v is None:
            ax.text(0.02, 0.5, f"{short}: no data", transform=ax.transAxes, va="center")
            ax.axvline(0, linestyle="--", linewidth=1, alpha=0.6)
            ax.axhline(0, linewidth=1, alpha=0.15)
            ax.set_ylabel(short)
            continue
        mean = smooth_series(v["mean"])
        sem  = smooth_series(v["sem"])
        nsub = v["n_subjects"]
        x = mean.index.values
        y = mean.values
        ax.plot(x, y, linewidth=2.6, alpha=0.95, color=color)
        ax.fill_between(x, y - sem.values, y + sem.values, color=color, alpha=0.18)
        ax.axvline(0, linestyle="--", linewidth=1.1, alpha=0.65)
        ax.axhline(0, linewidth=1, alpha=0.15)
        ax.set_ylabel(f"{short}\n(n={nsub})")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if ylim is not None:
            ax.set_ylim(*ylim)
    axes[-1].set_xlabel("t (sec)")
    fig.suptitle(stim, y=0.995)
    plt.tight_layout()
    out = os.path.join(OUT_DIR, f"{stim}.png")
    plt.savefig(out, dpi=180)
    plt.close()
    print(f"  -> saved {out}")
    saved += 1

print("\n[done]")
print(f"  saved:   {saved}")
print(f"  skipped: {skipped}")
print(f"  outdir:  {OUT_DIR}")

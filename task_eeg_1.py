import numpy as np
import pandas as pd
import mne
from pathlib import Path

RAW_DIR = Path(r"F:\eeg\data\raw")

PICK_CHS = ["AF3","F7","F3","FC5","T7","P7","O1","O2","P8","T8","FC6","F4","F8","AF4"]

def _find_eeg_file(sid: str) -> Path:
    c = list(RAW_DIR.glob(f"{sid}_*Восприятие инфоповодов*_RAW.csv"))
    if c:
        return c[0]
    c = list(RAW_DIR.glob(f"{sid}_*Восприятие инфоповодов*.csv"))
    if c:
        return c[0]
    raise FileNotFoundError(f"[{sid}] EEG file not found")

def _find_marker_file(sid: str) -> Path:
    c = list(RAW_DIR.glob(f"{sid}_*_intervalMarker*.csv"))
    if not c:
        raise FileNotFoundError(f"[{sid}] intervalMarker not found")
    return c[0]

def load_eeg_experiment(sid: str) -> pd.DataFrame:
    p = _find_eeg_file(sid)
    df = pd.read_csv(p, sep=";", header=1, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df["Timestamp"] = pd.to_numeric(df["Timestamp"], errors="coerce")
    df = df.dropna(subset=["Timestamp"]).sort_values("Timestamp").reset_index(drop=True)
    return df

def load_markers(sid: str) -> pd.DataFrame:
    p = _find_marker_file(sid)
    m = pd.read_csv(p, low_memory=False)
    m.columns = [c.strip() for c in m.columns]
    m["latency"] = pd.to_numeric(m["latency"], errors="coerce")
    m = m.dropna(subset=["latency", "marker_value"]).reset_index(drop=True)
    m["marker_value"] = m["marker_value"].astype(str)
    return m

def _estimate_sfreq(ts: np.ndarray) -> float:
    d = np.diff(ts)
    d = d[np.isfinite(d)]
    d = d[d > 0]
    return 1.0 / np.median(d)

def make_evokeds_for_subject(sid: str, tmin: float = -0.2, tmax: float = 1.0):
    df = load_eeg_experiment(sid)
    m = load_markers(sid)

    eeg_cols = [c for c in df.columns if c.startswith("EEG.")]
    keep = [f"EEG.{c}" for c in PICK_CHS if f"EEG.{c}" in eeg_cols]

    ts = df["Timestamp"].to_numpy()
    sfreq = _estimate_sfreq(ts)

    X = df[keep].to_numpy(dtype=float).T
    if np.nanmedian(np.abs(X)) > 1e-4:
        X = X * 1e-6

    info = mne.create_info(ch_names=[c.replace("EEG.","") for c in keep], sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(X, info, verbose=False)

    t0 = float(ts[0])
    event_times = t0 + (m["latency"].to_numpy(dtype=float) / 1000.0)
    samp = np.round((event_times - t0) * sfreq).astype(int)

    labels = m["marker_value"].astype(str).to_numpy()
    uniq = sorted(pd.unique(labels))
    event_id = {lab: i+1 for i, lab in enumerate(uniq)}

    events = np.c_[samp, np.zeros_like(samp), np.array([event_id[x] for x in labels], dtype=int)]
    events = events[(events[:,0] >= 0) & (events[:,0] < raw.n_times)]

    epochs = mne.Epochs(raw, events, event_id=event_id, tmin=tmin, tmax=tmax,
                        baseline=(tmin, 0.0), preload=True, detrend=None, verbose=False)

    evokeds = {lab: epochs[lab].average() for lab in event_id.keys() if len(epochs[lab]) > 0}
    return evokeds
Задача №1 — ERP: grand average по всем респондентам (общие 24 графика)
import matplotlib.pyplot as plt
import mne
from pathlib import Path

OUT_DIR = Path(r"F:\eeg\results\erp\all")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SUBJECTS = [str(i) for i in range(1, 17)]

all_evokeds = {}
for sid in SUBJECTS:
    all_evokeds[sid] = make_evokeds_for_subject(sid)

stimuli = sorted(set().union(*[set(e.keys()) for e in all_evokeds.values()]))

for stim in stimuli:
    evs = [all_evokeds[sid][stim] for sid in SUBJECTS if stim in all_evokeds[sid]]
    if not evs:
        continue
    gav = mne.grand_average(evs)

    fig = gav.plot(spatial_colors=True, show=False)
    fig.savefig(OUT_DIR / f"ERP_{stim}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

import matplotlib.pyplot as plt
import mne
from pathlib import Path

OUT_F = Path(r"F:\eeg\results\erp\female")
OUT_M = Path(r"F:\eeg\results\erp\male")
OUT_F.mkdir(parents=True, exist_ok=True)
OUT_M.mkdir(parents=True, exist_ok=True)

female_ids = ["1","7","9","11","12","13","15","16"]
male_ids   = ["2","3","4","5","6","8","10","14"]

for sid in set(female_ids + male_ids):
    if sid not in all_evokeds:
        all_evokeds[sid] = make_evokeds_for_subject(sid)

stimuli = sorted(set().union(*[set(all_evokeds[sid].keys()) for sid in (female_ids + male_ids)]))

for stim in stimuli:
    ev_f = [all_evokeds[sid][stim] for sid in female_ids if stim in all_evokeds[sid]]
    if ev_f:
        gav_f = mne.grand_average(ev_f)
        fig = gav_f.plot(spatial_colors=True, show=False)
        fig.savefig(OUT_F / f"ERP_F_{stim}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    ev_m = [all_evokeds[sid][stim] for sid in male_ids if stim in all_evokeds[sid]]
    if ev_m:
        gav_m = mne.grand_average(ev_m)
        fig = gav_m.plot(spatial_colors=True, show=False)
        fig.savefig(OUT_M / f"ERP_M_{stim}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

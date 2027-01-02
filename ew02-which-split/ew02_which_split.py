"""EEG Workbench ep02: which split answers your question?

Motor imagery (left vs right fist), PhysioNet EEGBCI, subjects 1-5, runs 4/8/12 (three separate runs).
Same CSP + LDA pipeline, three honest splits that answer three different questions:
  within-run   : trials shuffled, runs mixed       -> "can I decode this person, today, in this run?"
  across-run   : leave one run out                 -> "does it still work in this person's next run?"
  across-person: leave one subject out             -> "does it work on someone new?"
Writes results.json beside this script.
"""
import json
import sys
from pathlib import Path

import mne
import numpy as np
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

DATA = Path(sys.argv[1])
SUBJECTS = [1, 2, 3, 4, 5]
RUNS = [4, 8, 12]
SEED = 42
mne.set_log_level("ERROR")


def load_run(s, r):
    raw = mne.io.read_raw_edf(DATA / f"S{s:03d}" / f"S{s:03d}R{r:02d}.edf", preload=True)
    mne.datasets.eegbci.standardize(raw)
    raw.filter(8.0, 30.0, fir_design="firwin")
    events, ev_id = mne.events_from_annotations(raw, event_id=dict(T1=1, T2=2))
    ep = mne.Epochs(raw, events, ev_id, tmin=0.5, tmax=2.5, baseline=None, preload=True)
    return ep.get_data(), ep.events[:, 2] - 1


def pipe():
    return make_pipeline(CSP(n_components=4, log=True), LinearDiscriminantAnalysis())


per_subject = {}
X_all, y_all, g_all = [], [], []
for s in SUBJECTS:
    parts = [load_run(s, r) for r in RUNS]
    X = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    run = np.concatenate([np.full(len(p[1]), r) for p, r in zip(parts, RUNS)])
    per_subject[s] = {
        "within_run_mixed": float(cross_val_score(pipe(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED)).mean()),
        "leave_one_run_out": float(cross_val_score(pipe(), X, y, cv=LeaveOneGroupOut(), groups=run).mean()),
    }
    X_all.append(X); y_all.append(y); g_all.append(np.full(len(y), s))

X_all, y_all, g_all = map(np.concatenate, (X_all, y_all, g_all))
loso = cross_val_score(pipe(), X_all, y_all, cv=LeaveOneGroupOut(), groups=g_all)
results = {
    "dataset": "PhysioNet EEGBCI motor imagery, left vs right fist, subjects 1-5, runs 4/8/12",
    "pipeline": "8-30 Hz, 0.5-2.5 s after cue, CSP(4, log) + LDA",
    "chance": 0.5,
    "per_subject": per_subject,
    "mean_within_run_mixed": float(np.mean([v["within_run_mixed"] for v in per_subject.values()])),
    "mean_leave_one_run_out": float(np.mean([v["leave_one_run_out"] for v in per_subject.values()])),
    "leave_one_subject_out_per_fold": {int(s): float(a) for s, a in zip(SUBJECTS, loso)},
    "mean_leave_one_subject_out": float(loso.mean()),
}
Path(__file__).with_name("results.json").write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))

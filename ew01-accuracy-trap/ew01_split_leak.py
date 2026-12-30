"""EEG Workbench ep01: the random-split leak.

Motor imagery (left vs right fist), PhysioNet EEGBCI, subjects 1-5, runs 4/8/12.
Each 4 s trial is cut into overlapping 1 s windows. We score the same model under
three splits and once more with labels shuffled per trial (a model should be at chance).
Writes results.json beside this script for the renderer.
"""
import json
import sys
from pathlib import Path

import mne
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(sys.argv[1])  # folder holding .../S00N/S00NR04.edf etc.
SUBJECTS = [1, 2, 3, 4, 5]
RUNS = [4, 8, 12]
WIN, STEP = 1.0, 0.25
SEED = 42
mne.set_log_level("ERROR")


def load_subject(s):
    files = [DATA / f"S{s:03d}" / f"S{s:03d}R{r:02d}.edf" for r in RUNS]
    raw = mne.concatenate_raws([mne.io.read_raw_edf(f, preload=True) for f in files])
    mne.datasets.eegbci.standardize(raw)
    raw.filter(8.0, 30.0, fir_design="firwin")
    events, ev_id = mne.events_from_annotations(raw, event_id=dict(T1=1, T2=2))
    epochs = mne.Epochs(raw, events, ev_id, tmin=0.0, tmax=4.0, baseline=None, preload=True)
    return epochs.get_data(), epochs.events[:, 2] - 1, epochs.info["sfreq"]


def windows(x, sfreq):
    n, step = int(WIN * sfreq), int(STEP * sfreq)
    starts = range(0, x.shape[-1] - n + 1, step)
    return np.stack([x[..., a:a + n] for a in starts], axis=1)  # trials, windows, ch, time


X, y, trial, subj = [], [], [], []
t0 = 0
for s in SUBJECTS:
    data, labels, sfreq = load_subject(s)
    w = windows(data, sfreq)
    nt, nw = w.shape[:2]
    feats = np.log(w.var(axis=-1))  # log band power per channel, 8-30 Hz
    X.append(feats.reshape(nt * nw, -1))
    y.append(np.repeat(labels, nw))
    trial.append(np.repeat(np.arange(t0, t0 + nt), nw))
    subj.append(np.full(nt * nw, s))
    t0 += nt
X, y, trial, subj = map(np.concatenate, (X, y, trial, subj))

MODELS = {
    "lda": make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()),
    "knn1": make_pipeline(StandardScaler(), KNeighborsClassifier(1)),  # memorises: shows the leak most clearly
}


def score(model, labels, cv, groups=None):
    return float(cross_val_score(model, X, labels, cv=cv, groups=groups).mean())


rng = np.random.default_rng(SEED)
trial_labels = rng.integers(0, 2, size=trial.max() + 1)
y_shuffled = trial_labels[trial]  # labels with no link to the brain, constant within a trial

random_cv = KFold(5, shuffle=True, random_state=SEED)
results = {
    "dataset": "PhysioNet EEGBCI motor imagery, left vs right fist, subjects 1-5, runs 4/8/12",
    "n_trials": int(trial.max() + 1),
    "n_windows": int(len(y)),
    "windows_per_trial": int(len(y) // (trial.max() + 1)),
    "features": "log variance per channel, 8-30 Hz, 1 s windows, 0.25 s step",
    "chance": 0.5,
}
for name, model in MODELS.items():
    results[name] = {
        "random_window_split": score(model, y, random_cv),
        "split_by_trial": score(model, y, GroupKFold(5), trial),
        "leave_one_subject_out": score(model, y, LeaveOneGroupOut(), subj),
        "shuffled_labels_random_split": score(model, y_shuffled, random_cv),
        "shuffled_labels_split_by_trial": score(model, y_shuffled, GroupKFold(5), trial),
    }
out = Path(__file__).with_name("results.json")
out.write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))

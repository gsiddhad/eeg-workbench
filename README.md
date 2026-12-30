# EEG Workbench

Code for the EEG Workbench video series: one EEG analysis pitfall fixed in code per episode. Each episode's code is added here when its video goes live.

## Episode 01: The 89% accuracy trap

Folder: [ew01-accuracy-trap](ew01-accuracy-trap). Overlapping windows of one trial land in both training and test, so a model can score 89% even on random labels. The script scores the same model with the leaking split, with a split by trial and with a split by person, and writes the scores to `results.json`.

## Setup

```
pip install -r requirements.txt
```

## Data

The code uses the [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/) (EEGBCI): subjects 1 to 5, runs 4, 8 and 12 (imagined left and right fist). MNE downloads it:

```
python -c "from mne.datasets import eegbci; [eegbci.load_data(s, [4, 8, 12]) for s in range(1, 6)]"
```

By default the files go to `~/mne_data/MNE-eegbci-data/files/eegmmidb/1.0.0`. That folder, which holds `S001` to `S005`, is the path the script needs.

## Run

```
python ew01-accuracy-trap/ew01_split_leak.py ~/mne_data/MNE-eegbci-data/files/eegmmidb/1.0.0
```

A run overwrites the `results.json` beside the script.

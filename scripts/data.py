import os
import wfdb
import numpy as np
from scipy.signal import resample
from sklearn.preprocessing import StandardScaler

DATA_DIR = "../mitbih_database"  # folder containing MIT-BIH records (e.g., 100, 101, ...)

RECORDS = ['100','101','102','103','104','105','106','107','108','109',
           '111','112','113','114','115','116','117','118','119','121',
           '122','123','124','200','201','202','203','205','207','208',
           '209','210','212','213','214','215','217','219','220','221',
           '222','223','228','230','231','232','233','234']

def load_record(record_id, channel=0):
    rec = wfdb.rdrecord(os.path.join(DATA_DIR, record_id))
    sig = rec.p_signal[:, channel]  # choose MLII or V1 depending on record
    ann = wfdb.rdann(os.path.join(DATA_DIR, record_id), 'atr')
    return sig, ann.sample, ann.symbol, rec.fs

# Map annotation symbols to AAMI classes (simplified)
AAMI_MAP = {
    'N': 'N', 'L': 'N', 'R': 'N', 'e': 'N', 'j': 'N',
    'A': 'S', 'a': 'S', 'J': 'S', 'S': 'S',
    'V': 'V', 'E': 'V',
    'F': 'F',
    '/': 'Q', 'f': 'Q', 'Q': 'Q'
}

WINDOW_LEFT = 100   # samples before R-peak
WINDOW_RIGHT = 200  # samples after R-peak
TARGET_LEN = 256    # resample each beat to fixed length

def extract_beats(signal, r_peaks, symbols, fs):
    beats = []
    labels = []
    for rp, sym in zip(r_peaks, symbols):
        if sym not in AAMI_MAP:
            continue
        start = rp - WINDOW_LEFT
        end = rp + WINDOW_RIGHT
        if start < 0 or end > len(signal):
            continue
        beat = signal[start:end]
        # resample to TARGET_LEN
        beat = resample(beat, TARGET_LEN)
        beats.append(beat.astype(np.float32))
        labels.append(AAMI_MAP[sym])
    return np.array(beats), np.array(labels)

def build_dataset():
    X, y = [], []
    for rid in RECORDS:
        sig, rpeaks, symbols, fs = load_record(rid)
        beats, labels = extract_beats(sig, rpeaks, symbols, fs)
        X.append(beats)
        y.append(labels)
    X = np.concatenate(X, axis=0)
    y = np.concatenate(y, axis=0)
    # standardize per beat
    scaler = StandardScaler()
    X = scaler.fit_transform(X)  # shape: [num_beats, TARGET_LEN]
    return X, y

X, y = build_dataset()
print(X.shape, y[:10])
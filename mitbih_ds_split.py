import os
import numpy as np
import wfdb

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "mit-bih-arrhythmia-database-1.0.0")

DS1 = "101 106 108 109 112 114 115 116 118 119 122 124 201 203 205 207 208 209 215 220 223 230".split()
DS2 = "100 103 105 111 113 117 121 123 200 202 210 212 213 214 219 221 222 228 231 232 233 234".split()
# Paced records 102, 104, 107, 217 are excluded.

VAL = ["118", "124", "207", "223"]  # held out from DS1 by record
TRAIN = [r for r in DS1 if r not in VAL]

# 3 classes, as in your notebook: N=0, S=1, V=2. F and Q beats are dropped.
LABELS = {**dict.fromkeys("NLRej", 0), **dict.fromkeys("AaJS", 1), **dict.fromkeys("VE", 2)}
HALF = 108  # 216-sample window centred on the annotated R peak


def load(records):
    X, y, rec_ids, samples = [], [], [], []
    for rec in records:
        record = wfdb.rdrecord(f"{DATA_DIR}/{rec}")
        sig = record.p_signal[:, record.sig_name.index("MLII")]  # 114 has swapped channels
        ann = wfdb.rdann(f"{DATA_DIR}/{rec}", "atr")
        for s, sym in zip(ann.sample, ann.symbol):
            if sym not in LABELS or s < HALF or s + HALF > len(sig):
                continue
            beat = sig[s - HALF : s + HALF]
            X.append((beat - beat.mean()) / (beat.std() + 1e-8))
            y.append(LABELS[sym])
            rec_ids.append(rec)
            samples.append(s)
    X = np.asarray(X, dtype=np.float32)[..., None]
    return X, np.asarray(y), np.asarray(rec_ids), np.asarray(samples)


assert not set(DS1) & set(DS2)

if __name__ == "__main__":
    for name, records in [("train", TRAIN), ("val", VAL), ("test", DS2)]:
        X, y, _, _ = load(records)
        print(name, X.shape, "N/S/V:", np.bincount(y, minlength=3))

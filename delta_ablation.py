"""Pilot ablation on MIT-BIH. Usage: python delta_ablation.py path/to/mitdb [--final]
Without --final: record-wise 5-fold CV inside DS1. With --final: train on DS1, test on DS2."""
import sys
import numpy as np
import wfdb
from scipy.signal import butter, filtfilt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

DS1 = "101 106 108 109 112 114 115 116 118 119 122 124 201 203 205 207 208 209 215 220 223 230".split()
DS2 = "100 103 105 111 113 117 121 123 200 202 210 212 213 214 219 221 222 228 231 232 233 234".split()
LABELS = {**dict.fromkeys("NLRej", 0), **dict.fromkeys("AaJS", 1), **dict.fromkeys("VE", 2)}
BEATS = set("NLRBAaJSVrFejnE/fQ?")  # every beat type, so "previous beat" is real
SETS = ["A static", "B +RR", "C +delta", "D +delta2"]


def record_features(path):
    r = wfdb.rdrecord(path)
    fs = r.fs
    b, a = butter(3, [0.5, 40], btype="bandpass", fs=fs)
    sig = filtfilt(b, a, r.p_signal[:, r.sig_name.index("MLII")])
    sig = sig / (sig.std() + 1e-8)  # per record, keeps beat-to-beat amplitude
    ann = wfdb.rdann(path, "atr")
    beats = [(s, c) for s, c in zip(ann.sample, ann.symbol) if c in BEATS]
    peaks = np.array([s for s, _ in beats])
    pre, post = int(0.25 * fs), int(0.40 * fs)
    padded = np.pad(sig, (pre, post))
    W = np.array([padded[p : p + pre + post] for p in peaks])  # R-peak aligned
    qrs = W[:, pre - int(0.06 * fs) : pre + int(0.06 * fs)]
    M = np.column_stack([W[:, ::6], qrs.max(1), qrs.min(1), np.ptp(qrs, 1), np.abs(np.diff(qrs, axis=1)).sum(1)])
    d1 = np.diff(M, axis=0, prepend=M[:1])
    d2 = np.diff(d1, axis=0, prepend=d1[:1])
    rr = np.diff(peaks) / fs
    pre_rr, post_rr = np.r_[rr[0], rr], np.r_[rr, rr[-1]]
    local = np.array([pre_rr[max(0, i - 9) : i + 1].mean() for i in range(len(peaks))])
    R = np.column_stack([pre_rr, post_rr, pre_rr / local, post_rr / pre_rr])
    keep = [i for i, (_, c) in enumerate(beats) if c in LABELS]
    y = np.array([LABELS[beats[i][1]] for i in keep])
    F = [M, np.hstack([M, R]), np.hstack([M, R, d1]), np.hstack([M, R, d1, d2])]
    return [f[keep] for f in F], y


def load(data_dir, records):
    out = [record_features(f"{data_dir}/{r}") for r in records]
    X = [np.vstack([o[0][k] for o in out]).astype(np.float32) for k in range(4)]
    y = np.concatenate([o[1] for o in out])
    groups = np.concatenate([[rec] * len(o[1]) for rec, o in zip(records, out)])
    return X, y, groups


def fit_predict(Xtr, ytr, Xte, seed):
    model = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced_subsample",
                                   n_jobs=-1, random_state=seed)
    return model.fit(Xtr, ytr).predict(Xte)


def scores(y, p):
    f = f1_score(y, p, labels=[0, 1, 2], average=None, zero_division=0)
    return np.array([f.mean(), f[1], f[2]])


def main(data_dir, final):
    X, y, g = load(data_dir, DS1)
    print("DS1 N/S/V:", np.bincount(y, minlength=3))
    if final:
        Xt, yt, gt = load(data_dir, DS2)
        print("DS2 N/S/V:", np.bincount(yt, minlength=3))
    for k, name in enumerate(SETS):
        if not final:
            pred = np.zeros_like(y)
            for tr, va in GroupKFold(5).split(X[k], y, g):
                pred[va] = fit_predict(X[k][tr], y[tr], X[k][va], 0)
            print(name, "| macro, S, V F1:", scores(y, pred).round(3))
            continue
        preds = [fit_predict(X[k], y, Xt[k], s) for s in range(5)]
        res = np.array([scores(yt, p) for p in preds])
        no232 = np.mean([scores(yt[gt != "232"], p[gt != "232"])[1] for p in preds])
        print(f"\n{name} | macro, S, V F1: {res.mean(0).round(3)} +/- {res.std(0).round(3)} | S F1 without 232: {no232:.3f}")
        print("confusion (seed 0, rows=true N,S,V):\n", confusion_matrix(yt, preds[0], labels=[0, 1, 2]))


if __name__ == "__main__":
    main(sys.argv[1], "--final" in sys.argv)

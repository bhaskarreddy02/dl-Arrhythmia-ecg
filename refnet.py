"""Reference-conditioned CNN. Keep next to delta_ablation.py.
Usage: python refnet.py path/to/mitdb [--final] [--epochs 30]   (DS2 is exploratory: already seen)"""
import argparse
from collections import deque
import numpy as np
import tensorflow as tf
import wfdb
from scipy.signal import butter, filtfilt
from tensorflow.keras import layers, Model
import delta_ablation as d

VAL = ["118", "124", "207", "223"]
MODES = ["self", "previous", "median", "gated"]  # "self" = no-reference control, same parameter count


def load_record(path):
    r = wfdb.rdrecord(path)
    fs = r.fs
    b, a = butter(3, [0.5, 40], btype="bandpass", fs=fs)
    sig = filtfilt(b, a, r.p_signal[:, r.sig_name.index("MLII")])
    sig /= sig.std() + 1e-8
    ann = wfdb.rdann(path, "atr")
    beats = [(s, c) for s, c in zip(ann.sample, ann.symbol) if c in d.BEATS]
    peaks = np.array([s for s, _ in beats])
    padded = np.pad(sig, (90, 144))
    W = np.array([padded[p : p + 234] for p in peaks], dtype=np.float32)
    rr = np.diff(peaks) / fs
    pre, post = np.r_[rr[0], rr], np.r_[rr, rr[-1]]
    local = np.array([pre[max(0, i - 9) : i + 1].mean() for i in range(len(peaks))])
    R = np.column_stack([pre, post, pre / local, post / pre]).astype(np.float32)

    refs = {"self": W, "previous": np.concatenate([W[:1], W[:-1]])}
    for mode, allowed in [("median", np.ones(len(W), bool)), ("gated", pre / local >= 0.9)]:
        buf, out = deque([W[0]], maxlen=10), np.empty_like(W)
        for i in range(len(W)):
            out[i] = np.median(np.array(buf), axis=0)  # past beats only
            if i > 0 and allowed[i]:
                buf.append(W[i])
        refs[mode] = out
    keep = [i for i, (_, c) in enumerate(beats) if c in d.LABELS]
    y = np.array([d.LABELS[beats[i][1]] for i in keep])
    return W[keep], {m: v[keep] for m, v in refs.items()}, R[keep], y


def load(data_dir, records):
    out = [load_record(f"{data_dir}/{r}") for r in records]
    W = np.concatenate([o[0] for o in out])[..., None]
    refs = {m: np.concatenate([o[1][m] for o in out])[..., None] for m in MODES}
    return W, refs, np.concatenate([o[2] for o in out]), np.concatenate([o[3] for o in out])


def build():
    inp = layers.Input((234, 1))
    x = inp
    for filters, kernel in [(32, 7), (64, 5), (128, 3)]:
        x = layers.Conv1D(filters, kernel, padding="same", use_bias=False)(x)
        x = layers.ReLU()(layers.BatchNormalization()(x))
        x = layers.MaxPooling1D(2)(x)
    encoder = Model(inp, layers.GlobalAveragePooling1D()(x))  # shared weights
    beat, ref, rr = layers.Input((234, 1)), layers.Input((234, 1)), layers.Input((4,))
    z, zr = encoder(beat), encoder(ref)
    h = layers.Concatenate()([z, layers.Subtract()([z, zr]), rr])
    h = layers.Dropout(0.3)(layers.Dense(64, activation="relu")(h))
    model = Model([beat, ref, rr], layers.Dense(3, activation="softmax")(h))
    model.compile(tf.keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy")
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()
    tr = load(args.data_dir, [r for r in d.DS1 if r not in VAL])
    va = load(args.data_dir, VAL)
    te = load(args.data_dir, d.DS2) if args.final else None
    counts = np.bincount(tr[3], minlength=3)
    weights = {i: float(np.sqrt(counts.sum() / (3 * c))) for i, c in enumerate(counts)}
    for mode in MODES:
        results = []
        for seed in range(5):
            tf.keras.utils.set_random_seed(seed)
            model, best, best_w, wait = build(), -1, None, 0
            inputs = lambda s: [s[0], s[1][mode], s[2]]
            predict = lambda s: model.predict(inputs(s), batch_size=1024, verbose=0).argmax(1)
            for _ in range(args.epochs):
                model.fit(inputs(tr), tr[3], batch_size=256, class_weight=weights, verbose=0)
                score = d.scores(va[3], predict(va))[0]
                if score > best:
                    best, best_w, wait = score, model.get_weights(), 0
                else:
                    wait += 1
                if wait >= 6:
                    break
            model.set_weights(best_w)
            ev = te if args.final else va
            results.append(d.scores(ev[3], predict(ev)))
        res = np.array(results)
        split = "DS2 exploratory" if args.final else "DS1 val"
        print(f"{mode:9s} [{split}] macro, S, V F1: {res.mean(0).round(3)} +/- {res.std(0).round(3)}", flush=True)


if __name__ == "__main__":
    main()

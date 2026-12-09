"""Per-record V-beat breakdown on DS2 for feature sets B (+RR) and C (+delta), seeds 0-4.
Usage: python per_record_v.py path/to/mitdb
"""
import sys
import numpy as np
import delta_ablation as da


def main(data_dir):
    X, y, _ = da.load(data_dir, da.DS1)
    Xt, yt, gt = da.load(data_dir, da.DS2)

    for k in (1, 2):  # 1: B +RR, 2: C +delta
        name = da.SETS[k]
        preds = [da.fit_predict(X[k], y, Xt[k], s) for s in range(5)]

        print(f"=== {name} (DS2, seeds 0-4) ===")
        print(f"{'Rec':>4} | {'True_V':>6} | {'TP_mean':>7} {'TP_seeds':>22} | {'FP_mean':>7} {'FP_seeds':>22} | {'FN_mean':>7} {'FN_seeds':>22}")
        print("-" * 114)

        tot_true = 0
        tot_tp = np.zeros(5, dtype=int)
        tot_fp = np.zeros(5, dtype=int)
        tot_fn = np.zeros(5, dtype=int)

        for rec in da.DS2:
            m = gt == rec
            yt_r = yt[m]
            true_v = int(np.sum(yt_r == 2))
            tp = np.array([int(np.sum((yt_r == 2) & (p[m] == 2))) for p in preds])
            fp = np.array([int(np.sum((yt_r != 2) & (p[m] == 2))) for p in preds])
            fn = np.array([int(np.sum((yt_r == 2) & (p[m] != 2))) for p in preds])

            tot_true += true_v
            tot_tp += tp
            tot_fp += fp
            tot_fn += fn

            tp_s = ",".join(map(str, tp))
            fp_s = ",".join(map(str, fp))
            fn_s = ",".join(map(str, fn))
            print(f"{rec:>4} | {true_v:>6} | {tp.mean():>7.1f} [{tp_s:>20}] | {fp.mean():>7.1f} [{fp_s:>20}] | {fn.mean():>7.1f} [{fn_s:>20}]")

        print("-" * 114)
        tp_s = ",".join(map(str, tot_tp))
        fp_s = ",".join(map(str, tot_fp))
        fn_s = ",".join(map(str, tot_fn))
        print(f"{'ALL':>4} | {tot_true:>6} | {tot_tp.mean():>7.1f} [{tp_s:>20}] | {tot_fp.mean():>7.1f} [{fp_s:>20}] | {tot_fn.mean():>7.1f} [{fn_s:>20}]")
        print()


if __name__ == "__main__":
    main(sys.argv[1])

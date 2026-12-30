"""Pick the best learning rates per (method, observability) on validation log likelihood.

Reads the per-method manifests written by submit_lr_obs_jobs.py /
submit_emulator_obs_jobs.py and scores each arm by the mean val_ll over its last
--last epochs (missing or crashed runs score -inf). Writes
results3/hyperparams/QG/<sweep>.pkl and <sweep>_report.pkl.

Usage:
    python QG/models/hyperparam_tuning_QG.py --sweep qg_lr_obs --last 3
    python QG/models/hyperparam_tuning_QG.py --sweep qg_emulator_fine_qI_dt01
"""
import argparse
import glob
import os
import pickle

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", ".."))
RESULTS = os.path.join(REPO, "results3")

# metrics where LARGER is better; everything else is ranked ascending
HIGHER_IS_BETTER = {"val_ll", "test_ll", "train_ll"}


def read_manifest(path):
    """(axes, group, [(idx, group_value, {axis: lr}, folder_name), ...]).

    Column 1 is the grouping column (named in the header); arms are ranked
    only within one group value, since val_ll is not comparable across them.
    """
    rows, axes, group = [], None, "obs_frac"
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            # "# idx <group> lr_params lr_B folder_name"
            f = line.lstrip("#").split()
            group, axes = f[1], f[2:-1]
            continue
        f = line.split()
        idx, gval = int(f[0]), float(f[1])
        lrs = {a: float(v) for a, v in zip(axes, f[2:2 + len(axes)])}
        rows.append((idx, gval, lrs, f[-1]))
    return axes, group, rows


# reported alongside the ranking metric at the selected epoch, when present
REPORT = ["forecast_rmse", "val_rmse_burnin", "test_rmse_burnin", "test_rmse"]
SHORT = {"forecast_rmse": "fcst", "val_rmse_burnin": "val_rmseB",
         "test_rmse_burnin": "test_rmseB", "test_rmse": "test_rmse"}


def score(folder_name, metric, last):
    """(score, n_epochs, info) for one arm; -inf if missing or unreadable.
    ``info`` holds the REPORT metrics at the final epoch."""
    hits = sorted(glob.glob(os.path.join(RESULTS, folder_name, "QGparam_*")))
    if not hits:
        return -np.inf, 0, {}
    d = hits[-1]
    try:
        mon = np.load(os.path.join(d, "monitor.npy"))
        cols = [str(c) for c in np.load(os.path.join(d, "monitor_columns.npy"),
                                        allow_pickle=True)]
    except Exception:
        return -np.inf, 0, {}
    if metric not in cols or mon.ndim != 2 or mon.shape[0] == 0:
        return -np.inf, 0, {}
    n = mon.shape[0]

    col = mon[:, cols.index(metric)]
    v = col[-last:]
    v = v[np.isfinite(v)]
    if v.size == 0:
        return -np.inf, n, {}
    s = float(v.mean())

    at = n - 1
    info = {"epoch": None}
    for r in REPORT:
        if r in cols:
            info[r] = float(mon[at, cols.index(r)])
    return (s if metric in HIGHER_IS_BETTER else -s), n, info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="qg_lr_obs")
    ap.add_argument("--metric", default="val_ll",
                    help="monitor.npy column to rank on")
    ap.add_argument("--last", type=int, default=3,
                    help="average the metric over the last N epochs")
    ap.add_argument("--top", type=int, default=3,
                    help="how many arms to print per cell")
    ap.add_argument("--out", default=None,
                    help="output pickle; default results3/hyperparams/QG/<sweep>.pkl")
    args = ap.parse_args()

    jobdir = os.path.join(REPO, "QG", "models", "jobs", args.sweep)
    manifests = sorted(glob.glob(os.path.join(jobdir, "manifest_*.txt")))
    if not manifests:
        raise SystemExit(f"no manifests in {jobdir} -- run submit_lr_obs_jobs.py first")

    if args.metric not in HIGHER_IS_BETTER:
        print(f"NOTE: ranking on '{args.metric}', not val_ll. This is a diagnostic, "
              f"not the selection protocol.\n")
    rule = f"mean over the last {args.last} epochs"

    best, report = {}, {}
    for man in manifests:
        method = os.path.basename(man)[len("manifest_"):-len(".txt")]
        axes, group, rows = read_manifest(man)
        print(f"\n===== AD-{method}   ({len(rows)} arms, "
              f"{' x '.join(axes)})  ranked on {args.metric}, {rule} =====")
        best[method], report[method] = {}, {}
        for frac in sorted({r[1] for r in rows}):
            cell = [r for r in rows if r[1] == frac]
            scored = [(score(f, args.metric, args.last), lrs, f)
                      for _, _, lrs, f in cell]
            ranked = [t for t in scored if np.isfinite(t[0][0])]
            missing = [t for t in scored if t[0][1] == 0]
            ranked.sort(key=lambda t: t[0][0], reverse=True)
            print(f"\n  {group} {frac:<5g}  {len(ranked)}/{len(cell)} arms ranked"
                  + (f", {len(missing)} missing" if missing else ""))
            if not ranked:
                print("    (nothing rankable yet)")
                continue
            for (sc, n, info), lrs, f in ranked[:args.top]:
                shown = sc if args.metric in HIGHER_IS_BETTER else -sc
                ep = "" if info.get("epoch") is None else f" @ep{info['epoch']:<2d}"
                extra = "  ".join(f"{SHORT[r]}={info[r]:.3f}"
                                  for r in REPORT if r in info)
                print(f"    {shown:14.2f}  ({n:2d} ep){ep}  "
                      + "  ".join(f"{a}={v:g}" for a, v in lrs.items())
                      + (f"   [{extra}]" if extra else ""))
            (sc, n, info), lrs, f = ranked[0]
            best[method][frac] = lrs
            report[method][frac] = dict(info, folder=f, n_epochs=n,
                                        **{args.metric: (sc if args.metric in
                                                         HIGHER_IS_BETTER else -sc)})
            print("    BEST -> " + "  ".join(f"--{a} {v:g}" for a, v in lrs.items()))
            if missing:
                print(f"    {len(missing)} arm(s) with no results, e.g. "
                      f"{os.path.basename(missing[0][2])}")

    out = args.out or os.path.join(RESULTS, "hyperparams", "QG",
                                   f"{args.sweep}.pkl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(best, f)
    with open(out.replace(".pkl", "_report.pkl"), "wb") as f:
        pickle.dump(report, f)
    print(f"\nwrote {out}")
    print(f"wrote {out.replace('.pkl', '_report.pkl')}  "
          f"(selected epoch + metrics at it)")

"""Tabulate the cost-probe sweep: time and GPU memory per configuration.

Reads each arm's profile files (from `QG_param_estim.py --profile`) and its
slurm log for arms without a profile (OOM is reported). Per-update profiles
drop the first --skip_updates updates and report mean +- std; otherwise
medians over epochs > --skip_epochs.

    python QG/models/report_cost_probe.py [--sweep qg_cost_probe_static] [--csv out.csv]
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np

REPO = "/share/data/willett-group/maadrian/ad-filtering/AD-3DVar"
SWEEP = "qg_cost_probe_static"


def status_from_log(path):
    if not os.path.exists(path):
        return "not started"
    txt = open(path, errors="replace").read()
    if "OutOfMemoryError" in txt or "CUDA out of memory" in txt:
        return "OOM"
    m = re.search(r"\[exit (\d+)\]", txt)
    if m is None:
        return "running"
    if m.group(1) == "0":
        return "ok"
    err = [l for l in txt.splitlines() if "Error" in l]
    return f"exit {m.group(1)}: {err[-1].strip()[:60]}" if err else f"exit {m.group(1)}"


def per_update(folder, skip):
    """mean/std of time and peak memory over updates > skip, or None."""
    f = os.path.join(folder, "profile_updates.npy")
    if not os.path.exists(f):
        return None
    U = np.load(f)
    cols = list(np.load(os.path.join(folder, "profile_updates_columns.npy")))
    order = np.lexsort((U[:, cols.index("update")], U[:, cols.index("epoch")]))
    keep = U[order][skip:]
    if len(keep) == 0:
        return None
    c = lambda k: keep[:, cols.index(k)]
    return dict(n_kept=len(keep),
                s_per_update=float(c("time_s").mean()),
                s_per_update_std=float(c("time_s").std(ddof=1)) if len(keep) > 1 else 0.0,
                train_peak_gb=float(c("peak_alloc_gb").mean()),
                train_peak_gb_std=float(c("peak_alloc_gb").std(ddof=1)) if len(keep) > 1 else 0.0,
                train_peak_gb_max=float(c("peak_alloc_gb").max()),
                train_reserved_gb=float(c("peak_reserved_gb").max()))


def main():
    global SWEEP
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default=SWEEP)
    ap.add_argument("--skip_epochs", type=int, default=1)
    ap.add_argument("--skip_updates", type=int, default=1)
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()
    SWEEP = args.sweep

    jobdir = os.path.join(REPO, "QG", "models", "jobs", SWEEP)
    arms = json.load(open(os.path.join(jobdir, "manifest.json")))
    rows = []
    for a in arms:
        row = dict(a)
        row["status"] = status_from_log(os.path.join(jobdir, "logs",
                                                     f"{a['stem']}.out"))
        prof = glob.glob(os.path.join(REPO, "results3", SWEEP, a["stem"],
                                      "*", "profile.npy"))
        if prof:
            P = np.load(prof[0])
            cols = list(np.load(prof[0].replace("profile.npy",
                                                "profile_columns.npy")))
            meta = json.load(open(prof[0].replace("profile.npy",
                                                  "profile_meta.json")))
            keep = P[P[:, cols.index("epoch")] > args.skip_epochs]
            if len(keep) == 0:
                keep = P            # too few epochs finished; say so below
                row["status"] += " (warm-up epoch only)"
            c = lambda k: keep[:, cols.index(k)]
            row.update(
                gpu=meta["gpu"], y_dim=meta["y_dim"], n_updates=meta["n_updates"],
                n_trainable=meta["n_trainable"], epochs_used=len(keep),
                s_per_epoch=float(np.median(c("train_time_s"))),
                s_per_update=float(np.median(c("time_per_update_s"))),
                train_peak_gb=float(c("train_peak_alloc_gb").max()),
                train_reserved_gb=float(c("train_peak_reserved_gb").max()),
                static_gb=float(c("static_alloc_gb").max()),
                eval_s=float(np.median(c("eval_time_s"))))
            pu = per_update(os.path.dirname(prof[0]), args.skip_updates)
            if pu is not None:
                row.update(pu)
                row["s_per_epoch"] = float("nan")   # one epoch, per-update is the unit
        rows.append(row)

    hdr = (f"{'model':12s} {'method':9s} {'obs':>4s} {'knob':>10s} {'y_dim':>6s} "
           f"{'s/update':>9s} {'s/epoch':>8s} {'train GB':>9s} {'static GB':>9s}"
           f"  status")
    for model in dict.fromkeys(r["model"] for r in rows):
        for method in ("EnKF", "Ens3DVar", "3DVar", "3DVarK"):
            sub = [r for r in rows if r["model"] == model and r["method"] == method]
            if not sub:
                continue
            print(f"\n== {model} / AD-{method} "
                  + ("(knob = B rank)" if method == "3DVar" else
                     "(learned gain)" if method == "3DVarK" else "(knob = N_ensem)"))
            print(hdr)
            for r in sub:
                k = (f"r{r['knob']}" if method == "3DVar" else "K"
                     if method == "3DVarK" else f"N{r['knob']}")
                if "s_per_update_std" in r:
                    print(f"{model:12s} {method:9s} {r['obs_frac']:4g} {k:>10s} "
                          f"{r['y_dim']:6d} {r['s_per_update']:9.3f} "
                          f"+-{r['s_per_update_std']:<6.3f}"
                          f"{r['train_peak_gb']:9.2f} +-{r['train_peak_gb_std']:<5.2f}"
                          f"{r['static_gb']:7.2f}  {r['status']}")
                elif "s_per_update" in r:
                    print(f"{model:12s} {method:9s} {r['obs_frac']:4g} {k:>10s} "
                          f"{r['y_dim']:6d} {r['s_per_update']:9.3f} "
                          f"{r['s_per_epoch']:8.2f} {r['train_peak_gb']:9.2f} "
                          f"{r['static_gb']:9.2f}  {r['status']}")
                else:
                    print(f"{model:12s} {method:9s} {r['obs_frac']:4g} {k:>10s} "
                          f"{'':6s} {'':9s} {'':8s} {'':9s} {'':9s}  {r['status']}")
    gpus = {r["gpu"] for r in rows if "gpu" in r}
    print(f"\nGPUs seen: {sorted(gpus)}"
          + ("   <-- MIXED: times are not comparable" if len(gpus) > 1 else ""))
    print("3DVar ranks > 801 use dt005 truth snapshots; <= 801 subsample "
          "c0_snaps_btu50_up.pt (cost is unaffected).")

    if args.csv:
        keys = sorted({k for r in rows for k in r})
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()

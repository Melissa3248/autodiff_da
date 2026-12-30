"""Compute/memory cost probe for AD-EnKF, AD-3DVar, AD-Ens3DVar and AD-3DVar-K.

One sbatch per configuration, each a short `examples/QG_param_estim.py --profile`
run of the emulator with a fixed observation network; read results with
report_cost_probe.py. Axes:

    obs_frac    0.1 0.3 0.5 0.8 1.0
    AD-EnKF     N_ensem 10 50 100 150 200 300
    AD-Ens3DVar N_ensem 10 50 100 150 200 300   (B rank 801)
    AD-3DVar    B rank  50 100 200 400 801 1600 3200 6400 9216
    AD-3DVar-K  learned gain, initialized from the rank-801 3DVar gain

B rank is set by the snapshot count of --c0_snaps: r <= 801 subsamples
c0_snaps_btu50_up.pt, r > 801 uses every 5th dt005 truth snapshot.
All jobs run on an RTX A6000 (48 GB); OOM is reported as a result.

    python QG/models/submit_cost_probe_jobs.py --build_c0     # once, CPU
    python QG/models/submit_cost_probe_jobs.py --dry_run
    python QG/models/submit_cost_probe_jobs.py --submit
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

REPO = "/share/data/willett-group/maadrian/ad-filtering/AD-3DVar"
PYTHON = "/home-nfs/maadrian/mc3/bin/python"
SWEEP = "qg_cost_probe_static"
C0_DIR = "QG/models/cost_probe_c0"
C0_REF = "QG/models/c0_snaps_btu50_up.pt"
C0_STD_FRAC = "0.216"           # qg_init_sets.c0_std_frac("up")
FINE_PV = "data/phillips_qg_U1_seed0_N48x96_dt005/pv.npy"

MODELS = ["emulator"]
OBS_FRACS = [0.1, 0.3, 0.5, 0.8, 1.0]
N_ENSEMS = [10, 50, 100, 150, 200, 300]
B_RANKS = [50, 100, 200, 400, 801, 1600, 3200, 6400, 9216]
REF_RANK = 801

# one epoch of 11 updates; the report drops update 1 as warm-up
L = 10
EPOCHS, N_TRAIN = 1, 11 * L
METHODS = ["EnKF", "3DVar", "Ens3DVar", "3DVarK"]

COMMON = [
    "--snap_dir", "data/phillips_qg_U1_seed0_N48x96",
    "--init_params", "QG/models/phillips_qg_perturbed_btu50_up.pt",
    "--true_params", "QG/models/phillips_qg_true_params.pt",
    "--obs_layout", "column",
    "--obs_noise_frac", "0.05", "--init_noise_frac", "0.2",
    "--localization_mode", "taper", "--obs_every", "1", "--obs_stride", "1",
    "--ode_step", "0.005",
    "--L", str(L), "--n_train", str(N_TRAIN), "--n_test", "20",
    "--epochs", str(EPOCHS),
    "--checkpoint_every", "0", "--no_best_checkpoint",
    "--seed", "43", "--eval_seed", "1234", "--obs_seed", "7",
    "--no_baseline", "--profile",
]
# learning rates only need to keep the run finite
MODEL_FLAGS = {
    "emulator": ["--model", "emulator", "--lr_emulator", "1e-4"],
}
COV_INFLATION = "1.005"


def c0_path(rank):
    return C0_REF if rank == REF_RANK else f"{C0_DIR}/c0_snaps_r{rank}.pt"


def method_flags(method, knob, model):
    if method == "EnKF":
        f = ["--method", "EnKF", "--N_ensem", str(knob),
             "--cov_inflation", COV_INFLATION, "--lr_Q", "1e-3",
             "--lr_covinfl", "1e-3"]
        if model == "emulator":
            f += ["--init_Q_std", "1"]
        return f
    b = ["--b_param", "factor", "--c0_std_frac", C0_STD_FRAC, "--lr_B", "1e-3"]
    if method == "3DVar":
        return ["--method", "3DVar", "--N_ensem", "1",
                "--c0_snaps", c0_path(knob)] + b
    if method == "3DVarK":
        # background only initializes K; --lr_B is inert
        return ["--method", "3DVarK", "--N_ensem", "1", "--lr_K", "1e-3",
                "--c0_snaps", c0_path(REF_RANK)] + b
    return ["--method", "Ens3DVar", "--N_ensem", str(knob), "--alpha", "0.5",
            "--cov_inflation", COV_INFLATION, "--lr_Q", "1e-3",
            "--lr_alpha", "1e-1", "--c0_snaps", c0_path(REF_RANK)] + b


def arms():
    out = []
    for model in MODELS:
        for frac in OBS_FRACS:
            for n in N_ENSEMS:
                out.append((model, frac, "EnKF", n))
            for r in B_RANKS:
                out.append((model, frac, "3DVar", r))
            for n in N_ENSEMS:
                out.append((model, frac, "Ens3DVar", n))
            if "3DVarK" in METHODS:
                out.append((model, frac, "3DVarK", None))
    return out


def stem(model, frac, method, knob):
    if method == "3DVarK":
        return f"{model[:4]}_{method}_obs{frac:g}"
    k = f"rank{knob}" if method == "3DVar" else f"N{knob}"
    return f"{model[:4]}_{method}_obs{frac:g}_{k}"


def cmd(model, frac, method, knob, extra=()):
    return ([PYTHON, "examples/QG_param_estim.py"]
            + method_flags(method, knob, model) + MODEL_FLAGS[model] + COMMON
            + ["--obs_frac", f"{frac:g}",
               "--folder_name", f"{SWEEP}/{stem(model, frac, method, knob)}"]
            + list(extra))


def write_job(arm, jobdir):
    s = stem(*arm)
    argv = cmd(*arm)
    body = " \\\n    ".join(argv)
    path = os.path.join(jobdir, f"{s}.sh")
    with open(path, "w") as f:
        f.write("\n".join([
            "#!/bin/bash",
            f"#SBATCH --job-name=costS_{s}",
            "#SBATCH --partition=willett-gpu",
            "#SBATCH --nodes=1",
            "#SBATCH --ntasks=1",
            "#SBATCH --cpus-per-task=1",
            # one GPU model for comparable times
            "#SBATCH --gres=gpu:nvidia_rtx_a6000:1",
            "#SBATCH --mem=64G",
            "#SBATCH --time=08:00:00",
            f"#SBATCH --output={jobdir}/logs/{s}.out",
            "",
            f"# {SWEEP}: {arm[0]}, AD-{arm[2]}, obs {arm[1]:g}, "
            + (f"B rank {arm[3]}" if arm[2] == "3DVar" else
               "learned gain" if arm[2] == "3DVarK" else f"N_ensem {arm[3]}"),
            "# Generated by QG/models/submit_cost_probe_jobs.py -- edit that, not this.",
            "set -uo pipefail",
            f"cd {REPO} || exit 1",
            "export PYTHONUNBUFFERED=1",
            "export OMP_NUM_THREADS=1",
            'echo "node $(hostname)  gpu ${CUDA_VISIBLE_DEVICES:-?}  start $(date)"',
            "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null",
            "",
            body,
            "rc=$?",
            'echo "[exit $rc]"',
            'echo "finish $(date)"',
            "exit $rc",
            ""]))
    return path


def build_c0():
    """Write the non-reference rank files. Idempotent."""
    os.makedirs(os.path.join(REPO, C0_DIR), exist_ok=True)
    ref = torch.load(os.path.join(REPO, C0_REF), weights_only=False)
    X_ref = ref["X"].float()
    pv = np.load(os.path.join(REPO, FINE_PV), mmap_mode="r")
    for r in B_RANKS:
        if r == REF_RANK:
            continue
        path = os.path.join(REPO, c0_path(r))
        if os.path.exists(path):
            print(f"  exists  {path}")
            continue
        if r < REF_RANK:
            idx = np.round(np.linspace(0, X_ref.shape[0] - 1, r)).astype(int)
            X = X_ref[idx].clone()
            src = f"{C0_REF} rows {idx[0]}..{idx[-1]} evenly subsampled"
        else:
            idx = np.arange(r) * 5
            if idx[-1] >= pv.shape[0]:
                sys.exit(f"{FINE_PV} has {pv.shape[0]} rows; rank {r} needs "
                         f"{idx[-1] + 1}")
            X = torch.as_tensor(np.asarray(pv[idx], dtype=np.float32)
                                .reshape(r, -1))
            src = f"{FINE_PV} every 5th snapshot, rows 0..{idx[-1]}"
        torch.save(dict(X=X, note=f"cost-probe B-rank file, {r} snapshots "
                                  f"(rank <= {r - 1}); {src}"), path)
        print(f"  wrote   {path}  {tuple(X.shape)}  ({src})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build_c0", action="store_true")
    ap.add_argument("--dry_run", action="store_true",
                    help="driver --dry_run on one arm per method")
    ap.add_argument("--only", default=None,
                    help="substring filter on the arm name (e.g. a smoke arm)")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--obs", nargs="+", type=float, default=None,
                    help="only write/submit these obs fractions")
    args = ap.parse_args()
    os.chdir(REPO)

    if args.build_c0:
        build_c0()
        sys.exit(0)

    missing = [c0_path(r) for r in B_RANKS if not os.path.exists(c0_path(r))]
    if missing:
        sys.exit(f"missing rank files (run --build_c0 first): {missing}")

    todo = [a for a in arms() if (args.only is None or args.only in stem(*a))
            and (args.obs is None or any(abs(a[1] - o) < 1e-9 for o in args.obs))]
    jobdir = os.path.join(REPO, "QG", "models", "jobs", SWEEP)
    os.makedirs(os.path.join(jobdir, "logs"), exist_ok=True)
    print(f"{len(todo)} arms -> results3/{SWEEP}/   jobs in {jobdir}")

    if args.dry_run:
        # obs 1.0 (largest y_dim), smallest and largest knob per (model, method)
        bad = 0
        for model in MODELS:
            for method, knobs in (("EnKF", N_ENSEMS), ("3DVar", B_RANKS),
                                  ("Ens3DVar", N_ENSEMS), ("3DVarK", [None])):
                if method not in METHODS:
                    continue
                for k in dict.fromkeys((knobs[0], knobs[-1])):
                    a = (model, 1.0, method, k)
                    r = subprocess.run(cmd(*a, extra=["--dry_run"]),
                                       capture_output=True, text=True)
                    ok = "DRY RUN OK" in r.stdout
                    bad += not ok
                    print(f"  {stem(*a):40s} {'OK' if ok else 'FAILED'}")
                    if not ok:
                        print("\n".join("      " + l for l in
                                        (r.stdout + r.stderr).splitlines()[-15:]))
        sys.exit(1 if bad else 0)

    paths = [write_job(a, jobdir) for a in todo]
    with open(os.path.join(jobdir, "manifest.json"), "w") as f:
        json.dump([dict(stem=stem(*a), model=a[0], obs_frac=a[1], method=a[2],
                        knob=a[3], c0_snaps=(c0_path(a[3]) if a[2] == "3DVar"
                                             else c0_path(REF_RANK)
                                             if a[2] in ("Ens3DVar", "3DVarK")
                                             else None))
                   for a in arms()], f, indent=1)
    print(f"wrote {len(paths)} job scripts")
    if not args.submit:
        print("nothing submitted (pass --submit)")
        sys.exit(0)
    ids = []
    for p in paths:
        r = subprocess.run(["sbatch", "--parsable", p],
                           capture_output=True, text=True)
        if r.returncode:
            print(f"  FAILED {os.path.basename(p)}: {r.stderr.strip()}")
        else:
            ids.append(r.stdout.strip().split(";")[0])
    with open(os.path.join(REPO, "QG", "models",
                           f"submitted_{SWEEP}_{time.strftime('%Y-%m-%d')}.ids"),
              "a") as f:
        f.write("\n".join(ids) + "\n")
    print(f"{len(ids)} of {len(paths)} submitted")

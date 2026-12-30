"""Emulator sweep: METHOD x OBSERVABILITY x learning rates.

Residual U-Net emulator (--model emulator) trained on the fine record
(snapshots every 0.05 t.u.) with observations every 0.1 t.u. (--obs_stride 2),
T = 1000, 40 epochs, Q0 = I.

Tuning (default, sweep qg_emulator_fine_qI_dt01): lr_emulator x COV_GRID at each
observability. Replicates (--freeze_lr_emulator --emulator_init r<i>, sweep
qg_emulator_fine_qI_dt01_init_best): one job per cell with the winning arm
from --best.

    python QG/models/submit_emulator_obs_jobs.py [--dry_run] [--submit]
    python QG/models/submit_emulator_obs_jobs.py --sweep qg_emulator_fine_qI_dt01_init_best \\
        --freeze_lr_emulator --emulator_init r1 --submit

Writes one .sh per arm to QG/models/jobs/<sweep>/ and a manifest per method.
"""
import argparse
import itertools
import os
import pickle
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qg_init_sets as INIT

REPO = "/share/data/willett-group/maadrian/ad-filtering/AD-3DVar"
PY = "/home-nfs/maadrian/mc3/bin/python"
SNAP_DIR = "data/phillips_qg_U1_seed0_N48x96_dt005"

METHODS = ["3DVar", "EnKF", "Ens3DVar"]
OBS_FRACS = [0.1, 0.3, 0.5, 0.8, 1.0]

# tuning grid (Adam on the emulator diverges at lr 1e-1)
LR_EMULATOR = [1e-2, 1e-3, 1e-4, 1e-5]
COV_GRID = {
    ("3DVar",    "lr_B"):       [1e-1, 1e-2, 1e-3, 1e-4],
    ("EnKF",     "lr_Q"):       [3e-1, 1e-1, 1e-2, 1e-3, 1e-4],
    ("EnKF",     "lr_covinfl"): [1e-3, 1e-4],
    ("Ens3DVar", "lr_B"):       [1e-2, 1e-3, 1e-4],
    ("Ens3DVar", "lr_Q"):       [1e-1, 1e-2],
    ("Ens3DVar", "lr_alpha"):   [1.0, 3e-1, 1e-1, 1e-2],
}


def axis_values(method, axis):
    return COV_GRID[(method, axis)]

COV_INFLATION = 1.005
BEST_PKL = "results3/hyperparams/QG/qg_emulator_fine_qI_dt01.pkl"

# shared by every arm; the emulator has no coefficients, so no --learn
COMMON = [
    "--model", "emulator",
    "--snap_dir", SNAP_DIR,
    "--init_params", INIT.init_params(INIT.REF_TAG),
    "--true_params", "QG/models/phillips_qg_true_params.pt",
    "--obs_layout", "column", "--time_varying_H",
    "--obs_noise_frac", "0.05", "--init_noise_frac", "0.2",
    "--localization_mode", "taper", "--obs_every", "1", "--obs_stride", "2",
    "--ode_step", "0.005",
    "--L", "10", "--n_train", "1000",
    "--val_frac", "0.5", "--n_val", "20", "--n_test", "20",
    "--epochs", "40",
    "--resume", "--checkpoint_every", "5",
    "--seed", "43", "--eval_seed", "1234", "--obs_seed", "7",
    "--no_baseline",
    "--max_snaps", "12500", "--emulator_norm_samples", "2000",
]
INIT_Q = ["--init_Q_std", "1"]

# pass --exclude "" to drop the line
EXCLUDE_NODES = "g7,g11"

METHOD_CFG = {
    "3DVar": dict(
        flags=["--method", "3DVar", "--N_ensem", "1", "--b_param", "factor"],
        cov_axes=["lr_B"], constraint="24g", time="08:00:00"),
    "EnKF": dict(
        flags=["--method", "EnKF", "--N_ensem", "50",
               "--cov_inflation", str(COV_INFLATION)],
        cov_axes=["lr_Q", "lr_covinfl"], constraint="32g", time="08:00:00"),
    "Ens3DVar": dict(
        flags=["--method", "Ens3DVar", "--N_ensem", "50", "--alpha", "0.5",
               "--b_param", "factor",
               "--cov_inflation", str(COV_INFLATION)],
        cov_axes=["lr_B", "lr_Q", "lr_alpha"], constraint="48g",
        time="08:00:00"),
}

INIT_TAG = INIT.REF_TAG
BEST = None          # {method: {obs_frac: {axis: lr}}} from --best
EMU_INIT = None      # --emulator_init, mirrored into the arm directory name
FREEZE_LRE = False   # --freeze_lr_emulator: the whole arm from BEST


def fmt(v):
    return f"{v:g}"


def method_flags(method):
    flags = list(METHOD_CFG[method]["flags"])
    if method in INIT.NEEDS_C0:
        flags += ["--c0_snaps", INIT.c0_snaps(INIT_TAG),
                  "--c0_std_frac", f"{INIT.c0_std_frac(INIT_TAG):.6g}"]
    return flags


def axes_for(method):
    """The manifest's axis columns: lr_emulator first, then the cov rates."""
    return ["lr_emulator"] + METHOD_CFG[method]["cov_axes"]


def cells(method):
    """[(obs_frac, {axis: lr})] for one method, in a fixed order."""
    cov_axes = METHOD_CFG[method]["cov_axes"]
    out = []
    for frac in OBS_FRACS:
        if FREEZE_LRE:
            # replicate sweeps: the whole arm is the tuned winner
            arm = BEST.get(method, {}).get(frac)
            if arm is None:
                sys.exit(f"{BEST_PKL} has no AD-{method} arm at obs_frac "
                         f"{frac:g}; it has {sorted(BEST.get(method, {}))}")
            missing = [a for a in ["lr_emulator"] + cov_axes if a not in arm]
            if missing:
                sys.exit(f"{BEST_PKL}: AD-{method} obs {frac:g} is missing "
                         f"{missing}; it has {sorted(arm)}")
            combos = [tuple(arm[a] for a in cov_axes)]
            lr_emulators = [arm["lr_emulator"]]
        else:
            combos = list(itertools.product(
                *[axis_values(method, a) for a in cov_axes]))
            lr_emulators = LR_EMULATOR
        for lr_e in lr_emulators:
            for combo in combos:
                out.append((frac, dict(lr_emulator=lr_e,
                                       **dict(zip(cov_axes, combo)))))
    return out


def init_tag():
    """Arm-directory suffix for the emulator weight draw ('' for the default)."""
    return f"_emuinit{EMU_INIT}" if EMU_INIT is not None else ""


def folder_name(sweep, method, frac, lrs):
    tag = "_".join(f"{a.replace('lr_', 'lr')}{fmt(v)}" for a, v in lrs.items())
    return (f"{sweep}/{method}_obs{fmt(frac)}_{tag}"
            f"{init_tag()}{INIT.suffix(INIT_TAG)}")


def cmd_for(sweep, method, frac, lrs, extra=()):
    argv = [PY, "examples/QG_param_estim.py"] + method_flags(method) + list(COMMON)
    argv += ["--obs_frac", fmt(frac)]
    for axis, v in lrs.items():
        argv += [f"--{axis}", fmt(v)]
    argv += ["--folder_name", folder_name(sweep, method, frac, lrs)]
    argv += list(extra)
    return argv


def write_manifest(sweep, method, jobdir):
    rows = cells(method)
    axes = axes_for(method)
    # one manifest per weight draw
    path = os.path.join(jobdir, f"manifest_{method}{init_tag()}"
                                f"{INIT.suffix(INIT_TAG)}.txt")
    with open(path, "w") as f:
        f.write("# idx obs_frac " + " ".join(axes) + " folder_name\n")
        for i, (frac, lrs) in enumerate(rows):
            f.write(f"{i} {fmt(frac)} "
                    + " ".join(fmt(lrs[a]) for a in axes) + " "
                    + folder_name(sweep, method, frac, lrs) + "\n")
    return path, len(rows)


def job_stem(method, frac, lrs):
    return (f"emu_{method}_obs{fmt(frac)}_"
            + "_".join(f"{a.replace('lr_', 'lr')}{fmt(v)}" for a, v in lrs.items())
            + init_tag() + INIT.suffix(INIT_TAG))


def write_job(sweep, method, frac, lrs, jobdir, extra=()):
    cfg = METHOD_CFG[method]
    stem = job_stem(method, frac, lrs)
    argv = cmd_for(sweep, method, frac, lrs, extra=extra)
    groups = []
    for tok in argv[2:]:
        if tok.startswith("--") or not groups:
            groups.append([tok])
        else:
            groups[-1].append(tok)
    body = " \\\n    ".join(" ".join(g) for g in groups)
    path = os.path.join(jobdir, stem + ".sh")
    with open(path, "w") as f:
        f.write("\n".join([
            "#!/bin/bash",
            f"#SBATCH --job-name={stem}",
            "#SBATCH --partition=willett-gpu",
            "#SBATCH --nodes=1",
            "#SBATCH --ntasks=1",
            "#SBATCH --cpus-per-task=1",
            "#SBATCH --gres=gpu:1",
            f"#SBATCH --constraint={cfg['constraint']}",
            *([f"#SBATCH --exclude={EXCLUDE_NODES}"] if EXCLUDE_NODES else []),
            "#SBATCH --mem=64G",
            f"#SBATCH --time={cfg['time']}",
            f"#SBATCH --output={jobdir}/logs/{stem}.out",
            "",
            f"# AD-{method} EMULATOR, observability {fmt(frac)}, "
            + "  ".join(f"{a} {fmt(v)}" for a, v in lrs.items()),
            "# Generated by QG/models/submit_emulator_obs_jobs.py -- edit that, "
            "not this.",
            "set -uo pipefail",
            f"cd {REPO} || exit 1",
            "export PYTHONUNBUFFERED=1",
            "export OMP_NUM_THREADS=1",
            'echo "node $(hostname)  gpu ${CUDA_VISIBLE_DEVICES:-?}  start $(date)"',
            "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null",
            "",
            f"{PY} examples/QG_param_estim.py \\\n    {body}",
            "rc=$?",
            'echo "[exit $rc]"',
            'echo "finish $(date)"',
            "exit $rc",
            "",
        ]))
    os.chmod(path, 0o755)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="qg_emulator_fine_qI_dt01",
                    help="parent folder under results3/ and QG/models/jobs/")
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--obs_fracs", type=float, nargs="+", default=None)
    ap.add_argument("--best", default=BEST_PKL,
                    help="selection pickle the frozen arm comes from "
                         "(--freeze_lr_emulator only)")
    ap.add_argument("--emulator_init", default=None,
                    help="named emulator weight draw (r1..r10)")
    ap.add_argument("--freeze_lr_emulator", action="store_true",
                    help="take the whole arm from --best (replicate sweeps)")
    ap.add_argument("--dry_run", action="store_true",
                    help="driver --dry_run on one combination per method")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--exclude", default=EXCLUDE_NODES)
    args = ap.parse_args()

    INIT.require(INIT_TAG, args.methods)
    EXCLUDE_NODES = args.exclude
    EMU_INIT = args.emulator_init
    FREEZE_LRE = args.freeze_lr_emulator
    BEST_PKL = args.best
    if args.obs_fracs is not None:
        OBS_FRACS = list(args.obs_fracs)
    if args.emulator_init is not None:
        COMMON += ["--emulator_init", str(args.emulator_init)]
    COMMON += INIT_Q

    if FREEZE_LRE:
        pkl = os.path.join(REPO, args.best)
        if not os.path.exists(pkl):
            sys.exit(f"missing {args.best}. Regenerate with\n"
                     f"  python QG/models/hyperparam_tuning_QG.py "
                     f"--sweep qg_emulator_fine_qI_dt01")
        with open(pkl, "rb") as f:
            BEST = pickle.load(f)
        print(f"whole arm FROZEN at the winners in {args.best}")
    else:
        print("learning rates SWEPT over COV_GRID x lr_emulator")

    os.chdir(REPO)
    jobdir = os.path.join(REPO, "QG", "models", "jobs", args.sweep)
    os.makedirs(os.path.join(jobdir, "logs"), exist_ok=True)
    print(f"\nsweep {args.sweep}  ->  results3/{args.sweep}/   jobs in {jobdir}")
    print(INIT.describe(INIT_TAG, args.methods))
    print(f"lr_emulator   {LR_EMULATOR if not FREEZE_LRE else 'from --best'}")
    print(f"observability {OBS_FRACS}\n")

    total = 0
    for m in args.methods:
        _, n = write_manifest(args.sweep, m, jobdir)
        print(f"  AD-{m:9s} {' x '.join(axes_for(m))} = "
              f"{n // len(OBS_FRACS)} per observability x {len(OBS_FRACS)} "
              f"= {n:4d} jobs")
        total += n
    print(f"\n  TOTAL {total} jobs, one sbatch each\n")

    if args.dry_run:
        print("validating one combination per method (driver --dry_run):\n")
        bad = 0
        for m in args.methods:
            frac, lrs = cells(m)[0]
            r = subprocess.run(cmd_for(args.sweep, m, frac, lrs,
                                       extra=["--dry_run"]),
                               capture_output=True, text=True)
            ok = "DRY RUN OK" in r.stdout
            bad += not ok
            print(f"  AD-{m:9s} obs {fmt(frac)}  "
                  + "  ".join(f"{a}={fmt(v)}" for a, v in lrs.items())
                  + ("   OK" if ok else "   FAILED"))
            if not ok:
                print("\n".join("      " + l
                                for l in (r.stdout + r.stderr).splitlines()[-15:]))
        if bad:
            sys.exit(f"\n{bad} method(s) failed the dry run; nothing submitted")
        print()

    paths = []
    for m in args.methods:
        for frac, lrs in cells(m):
            paths.append(write_job(args.sweep, m, frac, lrs, jobdir))
    print(f"wrote {len(paths)} job scripts to {jobdir}")

    if not args.submit:
        print("nothing submitted (pass --submit)")
        sys.exit(0)

    ok = fail = 0
    for i, p in enumerate(paths, 1):
        r = subprocess.run(["sbatch", p], capture_output=True, text=True)
        if r.returncode == 0:
            ok += 1
        else:
            fail += 1
            print(f"  FAILED {os.path.basename(p)}: {r.stderr.strip()}")
        print(f"\r  {i}/{len(paths)}   submitted {ok}   failed {fail}", end="")
    print(f"\n{ok} jobs submitted, {fail} failed")

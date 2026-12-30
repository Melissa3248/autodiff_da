"""QG parameter-estimation sweep: METHOD x OBSERVABILITY x LEARNING RATES.

One sbatch per combination, ranked afterwards on validation log likelihood by
hyperparam_tuning_QG.py. Learns beta, tau_f, U from the btu50 initialization,
column observations redrawn at every time (--time_varying_H), T = 100, L = 10,
20 epochs.

    observability   0.1  0.3  0.5  0.8  1.0
    lr_params       1e-1 1e-2 1e-3 1e-4
    lr_B            1e-1 1e-2 1e-3 1e-4         (3DVar)
    lr_Q            1e-1 1e-2 1e-3 1e-4         (EnKF)
    lr_covinfl      1e-2 1e-3                   (EnKF only)
    AD-Ens3DVar: lr_params 1e-1 1e-2; lr_B, lr_Q 1e-2 1e-3 1e-4; lr_alpha 1e-1 1e-2 1e-3

Covariance inflation starts at 1.005 and is learned only in AD-EnKF.
--val_frac 0.5 splits the held-out span into disjoint validation and test spans.

    python QG/models/submit_lr_obs_jobs.py [--dry_run] [--submit] [--methods 3DVar EnKF]
    # winning arm only, at another initialization:
    python QG/models/submit_lr_obs_jobs.py --sweep qg_init_best --init r1 \
        --methods 3DVar EnKF --best results3/hyperparams/QG/qg_lr_obs.pkl --submit

Writes one .sh per arm to QG/models/jobs/<sweep>/ and a manifest per method
(`idx obs_frac <axes...> folder_name`).
"""
import argparse
import itertools
import os
import pickle
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qg_init_sets as INIT      # --init_params / --c0_snaps / --c0_std_frac

REPO = "/share/data/willett-group/maadrian/ad-filtering/AD-3DVar"
PY = "/home-nfs/maadrian/mc3/bin/python"
SNAP_DIR = "data/phillips_qg_U1_seed0_N48x96"

# ---- the grid -------------------------------------------------------------
METHODS = ["3DVar", "EnKF", "Ens3DVar"]
OBS_FRACS = [0.1, 0.3, 0.5, 0.8, 1.0]

LR_PARAMS = [1e-1, 1e-2, 1e-3, 1e-4]
LR_B = [1e-1, 1e-2, 1e-3, 1e-4]
LR_Q = [1e-1, 1e-2, 1e-3, 1e-4]
LR_COVINFL = [1e-2, 1e-3]
LR_ALPHA = [1e-2, 1e-3]

COV_INFLATION = 1.005          # the STARTING value, every arm that has one

# ---- everything held fixed across the grid --------------------------------
COMMON = [
    "--snap_dir", SNAP_DIR,
    # rebound per --init in common(); see qg_init_sets.py
    "--init_params", INIT.init_params(INIT.REF_TAG),
    "--true_params", "QG/models/phillips_qg_true_params.pt",
    "--learn", "beta", "tau_f", "U",
    "--obs_layout", "column", "--time_varying_H",
    "--obs_noise_frac", "0.05", "--init_noise_frac", "0.2",
    "--localization_mode", "taper", "--obs_every", "1", "--obs_stride", "1",
    "--ode_step", "0.005",
    "--L", "10", "--n_train", "100",
    "--val_frac", "0.5", "--n_val", "20", "--n_test", "20",
    "--epochs", "20",
    # resume from checkpoint (incl. optimizer/scheduler state) if one exists
    "--resume", "--checkpoint_every", "5",
    "--seed", "43", "--eval_seed", "1234", "--obs_seed", "7",
    "--no_baseline",
]

# nodes to keep jobs off; --exclude "" drops the line
EXCLUDE_NODES = "g7,g11"

# per-method flags, GPU size and walltime
METHOD_CFG = {
    "3DVar": dict(
        flags=["--method", "3DVar", "--N_ensem", "1", "--b_param", "factor"],
        axes=["lr_params", "lr_B"], constraint="24g", time="08:00:00"),
    "EnKF": dict(
        flags=["--method", "EnKF", "--N_ensem", "50",
               "--cov_inflation", str(COV_INFLATION)],
        axes=["lr_params", "lr_Q", "lr_covinfl"], constraint="32g",
        time="08:00:00"),
    "Ens3DVar": dict(
        flags=["--method", "Ens3DVar", "--N_ensem", "50", "--alpha", "0.5",
               "--b_param", "factor",
               "--cov_inflation", str(COV_INFLATION)],
        axes=["lr_params", "lr_B", "lr_Q", "lr_alpha"], constraint="48g",
        time="08:00:00"),
}

AXIS_VALUES = {"lr_params": LR_PARAMS, "lr_B": LR_B, "lr_Q": LR_Q,
               "lr_covinfl": LR_COVINFL, "lr_alpha": LR_ALPHA}

# AD-Ens3DVar's own grid (54 arms per observability)
METHOD_AXIS_VALUES = {
    "Ens3DVar": {"lr_params": [1e-1, 1e-2], "lr_B": [1e-2, 1e-3, 1e-4],
                 "lr_Q": [1e-2, 1e-3, 1e-4], "lr_alpha": [1e-1, 1e-2, 1e-3]},
}
PINNED = {}          # {axis: [values]} from --lr_<axis>; overrides both tables


def axis_values(method, axis):
    """Values for one axis of one method: a --lr_<axis> pin, else the method's
    own table, else the shared one."""
    if axis in PINNED:
        return PINNED[axis]
    return METHOD_AXIS_VALUES.get(method, {}).get(axis, AXIS_VALUES[axis])


INIT_TAG = INIT.REF_TAG        # rebound by --init

# {method: {obs_frac: {axis: lr}}} from --best, else None (full grid)
BEST = None


def fmt(v):
    """A learning rate as it appears in a folder name: 0.01, not 1e-02."""
    return f"{v:g}"


def method_flags(method):
    """METHOD_CFG flags plus the --init-dependent background (--c0_snaps, --c0_std_frac)."""
    flags = list(METHOD_CFG[method]["flags"])
    if method in INIT.NEEDS_C0:
        flags += ["--c0_snaps", INIT.c0_snaps(INIT_TAG),
                  "--c0_std_frac", f"{INIT.c0_std_frac(INIT_TAG):.6g}"]
    return flags


def cells(method):
    """Every (obs_frac, {axis: lr}) combination for one method, in a fixed order.
    With --best, only the winning arm per observability."""
    cfg = METHOD_CFG[method]
    axes = cfg["axes"]
    out = []
    for frac in OBS_FRACS:
        if BEST is not None:
            lrs = BEST.get(method, {}).get(frac)
            if lrs is None:
                sys.exit(f"--best has no arm for AD-{method} at obs_frac {frac:g}; "
                         f"it has {sorted(BEST.get(method, {}))}")
            missing = [a for a in axes if a not in lrs]
            if missing:
                sys.exit(f"--best arm for AD-{method} obs {frac:g} is missing "
                         f"{missing}; it has {sorted(lrs)}")
            out.append((frac, {a: lrs[a] for a in axes}))
            continue
        for combo in itertools.product(*[axis_values(method, a) for a in axes]):
            out.append((frac, dict(zip(axes, combo))))
    return out


def folder_name(sweep, method, frac, lrs):
    """--folder_name for one combination (encodes every lr so arms are distinct)."""
    tag = "_".join(f"{a.replace('lr_', 'lr')}{fmt(v)}" for a, v in lrs.items())
    return f"{sweep}/{method}_obs{fmt(frac)}_{tag}{INIT.suffix(INIT_TAG)}"


def cmd_for(sweep, method, frac, lrs, extra=()):
    argv = [PY, "examples/QG_param_estim.py"] + method_flags(method) + common()
    argv += ["--obs_frac", fmt(frac)]
    for axis, v in lrs.items():
        argv += [f"--{axis}", fmt(v)]
    argv += ["--folder_name", folder_name(sweep, method, frac, lrs)]
    argv += list(extra)
    return argv


def write_manifest(sweep, method, jobdir):
    """`idx obs_frac <axes...> folder_name`, one line per combination."""
    rows = cells(method)
    axes = METHOD_CFG[method]["axes"]
    # one manifest per initialization
    path = os.path.join(jobdir, f"manifest_{method}{INIT.suffix(INIT_TAG)}.txt")
    with open(path, "w") as f:
        f.write("# idx obs_frac " + " ".join(axes) + " folder_name\n")
        for i, (frac, lrs) in enumerate(rows):
            f.write(f"{i} {fmt(frac)} "
                    + " ".join(fmt(lrs[a]) for a in axes) + " "
                    + folder_name(sweep, method, frac, lrs) + "\n")
    return path, len(rows)


def common():
    """COMMON with the current --init_params substituted."""
    out = list(COMMON)
    out[out.index("--init_params") + 1] = INIT.init_params(INIT_TAG)
    return out


def job_stem(method, frac, lrs):
    """Basename of one job's .sh and .out, unique across the grid."""
    return (f"{method}_obs{fmt(frac)}_"
            + "_".join(f"{a.replace('lr_', 'lr')}{fmt(v)}" for a, v in lrs.items())
            + INIT.suffix(INIT_TAG))


def write_job(sweep, method, frac, lrs, jobdir):
    """One sbatch script for one hyperparameter combination."""
    cfg = METHOD_CFG[method]
    stem = job_stem(method, frac, lrs)
    argv = cmd_for(sweep, method, frac, lrs)
    # one line per flag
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
            # the driver is GPU-bound; 2 cores suffice
            "#SBATCH --cpus-per-task=2",
            "#SBATCH --gres=gpu:1",
            f"#SBATCH --constraint={cfg['constraint']}",
            # GPU-memory constraint is required (AD-Ens3DVar needs > 16 GB)
            *([f"#SBATCH --exclude={EXCLUDE_NODES}"] if EXCLUDE_NODES else []),
            "#SBATCH --mem=64G",
            f"#SBATCH --time={cfg['time']}",
            f"#SBATCH --output={jobdir}/logs/{stem}.out",
            "",
            f"# AD-{method}, observability {fmt(frac)}, "
            + "  ".join(f"{a} {fmt(v)}" for a, v in lrs.items()),
            "# Generated by QG/models/submit_lr_obs_jobs.py -- edit that, not this.",
            "set -uo pipefail",
            f"cd {REPO} || exit 1",
            "export PYTHONUNBUFFERED=1",
            # avoid OpenMP oversubscription
            "export OMP_NUM_THREADS=1",
            'echo "node $(hostname)  gpu ${CUDA_VISIBLE_DEVICES:-?}  start $(date)"',
            "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null",
            "",
            f"{PY} examples/QG_param_estim.py \\\n    {body}",
            # propagate the python exit code to SLURM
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
    ap.add_argument("--sweep", default="qg_lr_obs",
                    help="parent folder under results3/ and under QG/models/jobs/")
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--dry_run", action="store_true",
                    help="driver --dry_run on one combination per method")
    ap.add_argument("--submit", action="store_true",
                    help="sbatch every job")
    ap.add_argument("--obs_fracs", type=float, nargs="+", default=None,
                    help="observability values (default 0.1 0.3 0.5 0.8 1.0)")
    ap.add_argument("--best", default=None,
                    help="pickle from hyperparam_tuning_QG.py; submit only the "
                         "winning arm per observability")
    for _a in ("lr_params", "lr_B", "lr_Q", "lr_covinfl", "lr_alpha"):
        ap.add_argument(f"--{_a}", type=float, nargs="+", default=None,
                        help=f"pin {_a} to these values (every method)")
    ap.add_argument("--exclude", default=EXCLUDE_NODES,
                    help='slurm nodelist to exclude ("" for none)')
    ap.add_argument("--init", default=INIT.REF_TAG, choices=INIT.TAGS,
                    help="perturbed coefficient set to start from (see qg_init_sets.py)")
    args = ap.parse_args()

    INIT_TAG = args.init
    INIT.require(INIT_TAG, args.methods)

    EXCLUDE_NODES = args.exclude
    for _a in ("lr_params", "lr_B", "lr_Q", "lr_covinfl", "lr_alpha"):
        if getattr(args, _a) is not None:
            PINNED[_a] = list(getattr(args, _a))

    if args.best:
        with open(args.best, "rb") as f:
            BEST = pickle.load(f)
        print(f"best-arm mode: {args.best}")
        for m in args.methods:
            for frac in sorted(BEST.get(m, {})):
                print(f"  AD-{m:9s} obs {fmt(frac):<4s} "
                      + "  ".join(f"--{a} {fmt(v)}"
                                  for a, v in BEST[m][frac].items()))

    if args.obs_fracs is not None:
        OBS_FRACS = list(args.obs_fracs)

    os.chdir(REPO)
    jobdir = os.path.join(REPO, "QG", "models", "jobs", args.sweep)
    os.makedirs(os.path.join(jobdir, "logs"), exist_ok=True)

    print(f"sweep {args.sweep}   ->  results3/{args.sweep}/   jobs in {jobdir}")
    print(INIT.describe(INIT_TAG, args.methods) + "\n")
    total = 0
    for m in args.methods:
        _, n = write_manifest(args.sweep, m, jobdir)
        axes = METHOD_CFG[m]["axes"]
        print(f"  AD-{m:9s} {' x '.join(axes)} = {n // len(OBS_FRACS)} per "
              f"observability  x {len(OBS_FRACS)} = {n:4d} jobs"
              + ("   (best arm only)" if BEST is not None else ""))
        total += n
    print(f"\n  TOTAL {total} jobs, one sbatch each\n")

    if args.dry_run:
        print("validating one combination per method (driver --dry_run):\n")
        bad = 0
        for m in args.methods:
            frac, lrs = cells(m)[0]
            r = subprocess.run(cmd_for(args.sweep, m, frac, lrs, extra=["--dry_run"]),
                               capture_output=True, text=True)
            ok = "DRY RUN OK" in r.stdout
            print(f"  AD-{m:9s} obs {fmt(frac)}  "
                  + "  ".join(f"{a}={fmt(v)}" for a, v in lrs.items())
                  + ("   OK" if ok else "   FAILED"))
            if ok:
                for line in r.stdout.splitlines():
                    if line.startswith(("DRY RUN", "  obs", "  cadence", "  window",
                                        "  train", "  val", "  test", "  memory")):
                        print("      " + line.strip())
            else:
                bad += 1
                print((r.stdout + r.stderr).strip()[-1500:])
        if bad:
            sys.exit(f"\n{bad} method(s) failed validation -- nothing submitted")
        print("\nall methods validated")

    # job files are written even without --submit
    written = []
    for m in args.methods:
        for frac, lrs in cells(m):
            written.append((m, write_job(args.sweep, m, frac, lrs, jobdir)))
    print(f"\nwrote {len(written)} job scripts to {jobdir}")

    if not args.submit:
        print("nothing submitted (pass --submit)")
        sys.exit(0)

    print("\nsubmitting one at a time:")
    ok = fail = 0
    for i, (m, path) in enumerate(written, 1):
        r = subprocess.run(["sbatch", path], capture_output=True, text=True)
        if r.returncode == 0:
            ok += 1
        else:
            fail += 1
            print(f"  FAILED {os.path.basename(path)}: "
                  f"{(r.stderr or r.stdout).strip()}")
        if i % 50 == 0 or i == len(written):
            print(f"  {i}/{len(written)}   submitted {ok}   failed {fail}")
    print(f"\n{ok} jobs submitted, {fail} failed")

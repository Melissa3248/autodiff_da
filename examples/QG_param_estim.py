"""Training driver for the two-layer quasi-geostrophic (QG) experiments.

Trains AD-3DVar-C (``--method 3DVar``), AD-3DVar-K (``3DVarK``), AD-EnKF and
AD-Ens3DVar on noisy observations of a Phillips two-layer QG run, for one of
two tasks:

  * parameter estimation (default): the forecast model is the true QG equations
    (``nn_templates_QG.QGTwoLayerLearnable``) with beta, tau_f and U learned
    from a perturbed initialization (``--init_params``); coefficients are held
    as latents behind positivity maps, and all reported values are physical.
  * emulation (``--model emulator``): the forecast model is a U-Net.

``--profile`` measures per-step cost instead of training.

Inputs: a Phillips snapshot record (PV anomaly, no beta*y) and the true
coefficients ``QG/models/phillips_qg_true_params.pt``. Outputs (under
``--folder_name``): per-epoch parameter errors, filter RMSE, and a
perfect-model / initial-model baseline (``baseline.npy``).

Example:
    python examples/QG_param_estim.py --method 3DVar --epochs 40 --L 5 \\
        --folder_name qg_param --save_res
"""

import argparse
import glob
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

sys.path.append(os.getcwd())  # Fix Python path

from examples import generate_data_ht as generate_data
from examples import qg_emulator          # --model emulator; inert otherwise
from examples import utils
from torchEnKF import da_methods_QG as da_methods
from torchEnKF import nn_templates, nn_templates_QG, noise

SNAP_DT = 0.5          # default snapshot spacing if metadata lacks snap_dt


def record_layout(snap_dir):
    """"memmap" for a one-array record (pv.npy), "npz" for one file per snapshot."""
    return ("memmap" if os.path.exists(os.path.join(snap_dir, "pv.npy"))
            else "npz")


def record_snap_dt(snap_dir):
    """Snapshot spacing from the record's metadata, SNAP_DT if it is absent."""
    meta = np.load(os.path.join(snap_dir, "metadata.npz"), allow_pickle=False)
    P = json.loads(str(meta["params_json"]))
    return float(P.get("snap_dt", SNAP_DT))


def _truncate_batch(q, coarsen):
    """Spectral truncation of (..., Ny, Nx) fields over leading batch dims."""
    Ny, Nx = q.shape[-2:]
    ny, nx = Ny // coarsen, Nx // coarsen
    if ny * coarsen != Ny or nx * coarsen != Nx:
        raise ValueError(f"coarsen={coarsen} does not divide the {Ny}x{Nx} grid")
    fh = np.fft.rfft2(q, norm="forward")
    h, hc = ny // 2, nx // 2 + 1
    out = np.zeros(q.shape[:-2] + (ny, hc), dtype=complex)
    out[..., :h, :] = fh[..., :h, :hc]
    out[..., h:, :] = fh[..., Ny - (ny - h):, :hc]
    return np.fft.irfft2(out, s=(ny, nx), norm="forward")


class MemmapRecord:
    """Lazy (n, x_dim) view of a memmapped pv.npy, float32 on ``device``.

    X[i] and X.index_select read rows; X[a:b] is a lazy sub-view; X.mean streams
    in chunks; X.materialize() reads the whole view.
    """

    CHUNK = 2048

    def __init__(self, pv, coarsen, device, start=0, stop=None):
        self.pv, self.coarsen, self.device = pv, coarsen, device
        self.start = start
        self.stop = pv.shape[0] if stop is None else stop
        ny, nx = pv.shape[-2] // coarsen, pv.shape[-1] // coarsen
        self.x_dim = pv.shape[1] * ny * nx
        self.dtype = torch.float32

    @property
    def shape(self):
        return torch.Size([self.stop - self.start, self.x_dim])

    def __len__(self):
        return self.stop - self.start

    def to(self, *args, **kwargs):
        return self

    def _read(self, rows):
        """Absolute row indices (sorted or not) -> (len, x_dim) tensor."""
        rows = np.asarray(rows, dtype=np.int64)
        out = torch.empty(len(rows), self.x_dim, dtype=self.dtype,
                          device=self.device)
        order = np.argsort(rows, kind="stable")   # sequential reads off disk
        for s in range(0, len(rows), self.CHUNK):
            pick = order[s:s + self.CHUNK]
            q = np.asarray(self.pv[rows[pick]], dtype=np.float64)
            if self.coarsen != 1:
                q = _truncate_batch(q, self.coarsen)
            out[torch.as_tensor(pick, device=self.device)] = torch.as_tensor(
                q.reshape(len(pick), -1), dtype=self.dtype, device=self.device)
        return out

    def _abs(self, idx):
        idx = np.asarray(idx, dtype=np.int64)
        n = len(self)
        if idx.size and (idx.min() < 0 or idx.max() >= n):
            raise IndexError(f"row out of range for a {n}-snapshot view")
        return idx + self.start

    def index_select(self, dim, idx):
        if dim != 0:
            raise ValueError("MemmapRecord only selects rows")
        return self._read(self._abs(torch.as_tensor(idx).cpu().numpy().reshape(-1)))

    def __getitem__(self, key):
        if isinstance(key, slice):
            a, b, step = key.indices(len(self))
            if step != 1:
                return self._read(self._abs(np.arange(a, b, step)))
            return MemmapRecord(self.pv, self.coarsen, self.device,
                                self.start + a, self.start + max(a, b))
        key = int(key)
        if key < 0:
            key += len(self)
        return self._read(self._abs([key]))[0]

    def materialize(self):
        return self._read(np.arange(self.start, self.stop))

    def mean(self, dim=0, keepdim=False):
        if dim != 0:
            raise ValueError("MemmapRecord only averages over rows")
        tot = torch.zeros(self.x_dim, dtype=torch.float64, device=self.device)
        for s in range(self.start, self.stop, self.CHUNK):
            tot += self._read(np.arange(s, min(s + self.CHUNK, self.stop))
                              ).double().sum(0)
        m = (tot / max(len(self), 1)).to(self.dtype)
        return m.unsqueeze(0) if keepdim else m


def as_tensor(X):
    """A MemmapRecord view read whole; a tensor passes through untouched."""
    return X.materialize() if isinstance(X, MemmapRecord) else X


def open_memmap_record(snap_dir, coarsen, device, max_snaps=0):
    """(MemmapRecord, info) for a one-array record; info as in load_phillips_snapshot."""
    meta = np.load(os.path.join(snap_dir, "metadata.npz"), allow_pickle=False)
    P = json.loads(str(meta["params_json"]))
    pv = np.load(os.path.join(snap_dir, "pv.npy"), mmap_mode="r")
    n = pv.shape[0] if max_snaps <= 0 else min(max_snaps, pv.shape[0])
    X = MemmapRecord(pv, coarsen, device, 0, n)
    q0 = np.asarray(pv[0], dtype=np.float64)
    if coarsen != 1:
        q0 = _truncate_batch(q0, coarsen)
    info = dict(Ny=q0.shape[-2], Nx=q0.shape[-1], Lx=float(P["Lx"]),
                Ly=float(P["Ly"]), beta=float(P["beta"]), nu=float(P["nu"]),
                tau_f=float(P["tau_f"]), U=float(P["U"]), gen_dt=float(P["dt"]),
                n_files=n, eddy_std=float(np.std(q0)))
    return X, info


def load_phillips_snapshot(snap_dir, snap_index, coarsen):
    """One Phillips snapshot as a flat PV-anomaly state, optionally coarsened.

    The state has no beta*y term, so it is truncated directly (no ramp removal).
    """
    files = sorted(glob.glob(os.path.join(snap_dir, "snap_*.npz")))
    if not files:
        raise FileNotFoundError(f"no snapshots in {snap_dir}")
    meta = np.load(os.path.join(snap_dir, "metadata.npz"), allow_pickle=False)
    P = json.loads(str(meta["params_json"]))

    with np.load(files[snap_index]) as d:
        q1, q2 = d["pv_1"].astype(np.float64), d["pv_2"].astype(np.float64)

    Ny, Nx = q1.shape
    if coarsen == 1:
        qc1, qc2, ny, nx = q1, q2, Ny, Nx
    else:
        ny, nx = Ny // coarsen, Nx // coarsen
        if ny * coarsen != Ny or nx * coarsen != Nx:
            raise ValueError(f"coarsen={coarsen} does not divide the {Ny}x{Nx} grid")

        def truncate(field):
            fh = np.fft.rfft2(field, norm="forward")
            h, hc = ny // 2, nx // 2 + 1
            out = np.zeros((ny, hc), dtype=complex)
            out[:h] = fh[:h, :hc]
            out[h:] = fh[Ny - (ny - h):, :hc]
            return np.fft.irfft2(out, s=(ny, nx), norm="forward")

        qc1, qc2 = truncate(q1), truncate(q2)

    x0 = np.concatenate([qc1.reshape(-1), qc2.reshape(-1)])
    info = dict(Ny=ny, Nx=nx, Lx=float(P["Lx"]), Ly=float(P["Ly"]),
                beta=float(P["beta"]), nu=float(P["nu"]), tau_f=float(P["tau_f"]),
                U=float(P["U"]), gen_dt=float(P["dt"]), n_files=len(files),
                eddy_std=float(np.std(np.stack([qc1, qc2]))))
    return x0, info


def build_obs_indices(args, Ny, Nx, x_dim, rng=None, n_layers=2):
    """Flat state indices of one observation network.

    "grid": every k-th point in y and x, all layers (--obs_frac ignored).
    "random": --obs_frac of the flat state, drawn per component.
    "column": --obs_frac of grid locations, all layers observed at each.
    rng defaults to a fresh stream seeded by --obs_seed.
    """
    k = args.obs_every
    if args.obs_layout == "grid":
        sel = np.zeros((n_layers, Ny, Nx), dtype=bool)
        sel[:, ::k, ::k] = True
        indices = np.flatnonzero(sel.reshape(-1))
    elif args.obs_layout == "column":
        rng = np.random.default_rng(args.obs_seed) if rng is None else rng
        n_loc = Ny * Nx
        frac = args.obs_frac if args.obs_frac > 0 else 1.0 / k ** 2
        n_pick = int(round(frac * n_loc))
        loc = rng.choice(n_loc, size=n_pick, replace=False)
        # all features at each chosen location
        indices = np.sort(np.concatenate(
            [loc + layer * n_loc for layer in range(n_layers)]))
    else:
        rng = np.random.default_rng(args.obs_seed) if rng is None else rng
        frac = args.obs_frac if args.obs_frac > 0 else 1.0 / k ** 2
        n_pick = int(round(frac * x_dim))
        indices = np.sort(rng.choice(x_dim, size=n_pick, replace=False))
    return indices


def build_obs_schedule(args, Ny, Nx, x_dim, n_obs, rng=None, n_layers=2):
    """(schedule, y_dim): one index array per observation time.

    With --time_varying_H each is an independent draw, otherwise one network is
    repeated. All draws have the same size since y_obs is a dense tensor.
    """
    rng = np.random.default_rng(args.obs_seed) if rng is None else rng
    if not args.time_varying_H:
        idx = build_obs_indices(args, Ny, Nx, x_dim, rng, n_layers)
        return [idx] * n_obs, len(idx)
    if args.obs_layout == "grid":
        sys.exit("--time_varying_H needs a random layout: --obs_layout grid is "
                 "deterministic, so every 'draw' would be the identical network. "
                 "Use --obs_layout column (all features at random grid locations) "
                 "or --obs_layout random (independent components).")
    sched = [build_obs_indices(args, Ny, Nx, x_dim, rng, n_layers)
             for _ in range(n_obs)]
    return sched, len(sched[0])


def load_trajectory(snap_dir, coarsen, n_files, device, cache_dir=None):
    """The whole saved run as an (n_files, x_dim) tensor of coarsened PV states."""
    path = (os.path.join(cache_dir, f"phillips_traj_c{coarsen}_n{n_files}.pt")
            if cache_dir else None)
    if path and os.path.exists(path):
        print(f"loading cached trajectory from {path}")
        return torch.load(path, map_location=device, weights_only=False)
    rows = [load_phillips_snapshot(snap_dir, i, coarsen)[0]
            for i in tqdm(range(n_files), desc="Reading snapshots", leave=False)]
    X = torch.as_tensor(np.stack(rows), dtype=torch.float32, device=device)
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        torch.save(X.cpu(), path)
        print(f"cached trajectory to {path} ({X.numel() * 4 / 1e6:.0f} MB)")
    return X


def climatological_B(X_train, p, scale=1.0):
    """(x_dim, p) factor whose C = B B^T is the rank-p climatological covariance."""
    n = X_train.shape[0]
    idx = torch.linspace(0, n - 1, steps=min(p, n)).round().long()
    A = X_train.index_select(0, idx.to(X_train.device))
    A = A - A.mean(dim=0, keepdim=True)
    B = scale * A.t().contiguous() / math.sqrt(max(A.shape[0] - 1, 1))
    if B.shape[1] < p:
        B = torch.cat([B, torch.zeros(B.shape[0], p - B.shape[1],
                                      device=B.device, dtype=B.dtype)], dim=1)
    return B


def climatological_C0(X_train, scale=1.0):
    """Dense climatological covariance C0 = scale^2 * A^T A / (n-1) over all snapshots.

    Its rank is at most n - 1; localization (Schur product with a taper) lifts it.
    """
    A = X_train - X_train.mean(dim=0, keepdim=True)
    return (scale ** 2) * (A.t() @ A) / max(A.shape[0] - 1, 1)


def load_c0_snapshots(path, fallback, x_dim, device, dtype):
    """The (n, x_dim) snapshot matrix behind C0 (and L0), from --c0_snaps or the truth span."""
    if not path:
        return as_tensor(fallback)
    src = torch.load(path, map_location=device, weights_only=False)
    X0 = (src["X"] if isinstance(src, dict) else src)
    X0 = X0.to(device=device, dtype=dtype)
    if X0.shape[-1] != x_dim:
        sys.exit(f"--c0_snaps has x_dim {X0.shape[-1]}, expected {x_dim}")
    print(f"C0 source     {path}  {tuple(X0.shape)} "
          f"(NOT the truth training span)")
    return X0


def checkpoint_fingerprint(args, x_dim, y_dim, trainable):
    """The configuration a resume must agree with (``--epochs`` may differ)."""
    fp = dict(
        method=args.method, x_dim=int(x_dim), y_dim=int(y_dim),
        learn=tuple(sorted(str(t) for t in trainable)),
        N_ensem=args.N_ensem, n_train=args.n_train, L=args.L,
        val_frac=args.val_frac, n_val=args.n_val, n_test=args.n_test,
        obs_layout=args.obs_layout, obs_frac=args.obs_frac,
        obs_every=args.obs_every, obs_stride=args.obs_stride,
        time_varying_H=bool(args.time_varying_H),
        seed=args.seed, obs_seed=args.obs_seed, eval_seed=args.eval_seed,
        lr_params=args.lr_params, lr_B=args.lr_B, lr_Q=args.lr_Q,
        lr_covinfl=args.lr_covinfl, lr_alpha=args.lr_alpha,
        b_param=args.b_param, p=args.p, param_dtype=args.param_dtype,
        ode_step=args.ode_step, tapering=args.tapering,
        localization_mode=args.localization_mode,
        cov_inflation=args.cov_inflation, alpha=args.alpha,
        # L0 is rebuilt at startup, not checkpointed, so pin its inputs.
        c0_init=args.c0_init, c0_snaps=args.c0_snaps,
        c0_std_frac=args.c0_std_frac, b_init=args.b_init,
        init_Q_frac=args.init_Q_frac, init_noise_frac=args.init_noise_frac,
        obs_noise_frac=args.obs_noise_frac,
    )
    # record keys only for non-default records
    if getattr(args, "record_layout", "npz") != "npz" or getattr(args, "max_snaps", 0):
        fp.update(record=os.path.basename(os.path.normpath(args.snap_dir)),
                  snap_dt=args.snap_dt, max_snaps=args.max_snaps)
    if getattr(args, "model", "coefficients") == "emulator":
        fp.update(qg_emulator.emulator_fingerprint(args))
    return fp


def save_checkpoint(path, *, epoch, ode_func, B, Q, cov_infl, alpha_latent,
                    optimizer, scheduler, monitor, param_hist, update_log,
                    fingerprint):
    """Save everything needed to resume at ``epoch`` (incl. optimizer/scheduler), atomically."""
    blob = dict(
        format=1, epoch=int(epoch), fingerprint=fingerprint,
        ode_func=ode_func.state_dict(),
        B=None if B is None else B.state_dict(),
        Q=None if Q is None else Q.state_dict(),
        cov_infl=None if cov_infl is None else cov_infl.state_dict(),
        alpha_latent=(None if alpha_latent is None
                      else alpha_latent.detach().cpu()),
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict(),
        monitor=[list(map(float, r)) for r in monitor],
        param_hist=[list(map(float, r)) for r in param_hist],
        update_log=[list(map(float, r)) for r in update_log],
        rng=torch.get_rng_state(),
        cuda_rng=(torch.cuda.get_rng_state_all()
                  if torch.cuda.is_available() else None),
    )
    tmp = f"{path}.tmp"
    torch.save(blob, tmp)
    os.replace(tmp, path)
    return os.path.getsize(path)


def load_checkpoint(path, *, ode_func, B, Q, cov_infl, alpha_latent,
                    optimizer, scheduler, fingerprint):
    """Restore in place and return (next_epoch, monitor, param_hist, update_log).

    Loaded on CPU since ``torch.set_rng_state`` needs a CPU ByteTensor.
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("format") != 1:
        sys.exit(f"--resume: {path} has format {ck.get('format')}, expected 1")

    have, want = ck.get("fingerprint", {}), fingerprint
    diff = [k for k in want if have.get(k) != want[k]]
    if diff:
        sys.exit(
            "--resume: the checkpoint was written by a DIFFERENT configuration, "
            "so continuing from it would produce a trajectory no single run "
            "could have produced. Mismatched:\n"
            + "\n".join(f"    {k}: checkpoint {have.get(k)!r} vs now {want[k]!r}"
                         for k in diff)
            + f"\n  Delete {path} to start this configuration fresh.")

    ode_func.load_state_dict(ck["ode_func"])
    for mod, key in ((B, "B"), (Q, "Q"), (cov_infl, "cov_infl")):
        if mod is not None and ck.get(key) is not None:
            mod.load_state_dict(ck[key])
    if alpha_latent is not None and ck.get("alpha_latent") is not None:
        with torch.no_grad():
            alpha_latent.copy_(ck["alpha_latent"].to(alpha_latent.device))
    optimizer.load_state_dict(ck["optimizer"])
    scheduler.load_state_dict(ck["scheduler"])
    torch.set_rng_state(ck["rng"])
    if ck.get("cuda_rng") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(ck["cuda_rng"])
    return (int(ck["epoch"]), [list(r) for r in ck["monitor"]],
            [list(r) for r in ck["param_hist"]],
            [list(r) for r in ck["update_log"]])


def save_best_checkpoint(path, *, epoch, val_ll, ode_func, B, Q, cov_infl,
                         alpha_latent, fingerprint):
    """Save the best-validation-LL model (weights only, not a resume point), atomically."""
    blob = dict(
        format=1, kind="best", epoch=int(epoch), val_ll=float(val_ll),
        fingerprint=fingerprint,
        ode_func=ode_func.state_dict(),
        B=None if B is None else B.state_dict(),
        Q=None if Q is None else Q.state_dict(),
        cov_infl=None if cov_infl is None else cov_infl.state_dict(),
        alpha_latent=(None if alpha_latent is None
                      else alpha_latent.detach().cpu()),
    )
    tmp = f"{path}.tmp"
    torch.save(blob, tmp)
    os.replace(tmp, path)
    return os.path.getsize(path)


def load_best_checkpoint(path, *, ode_func, B, Q, cov_infl, alpha_latent,
                         fingerprint):
    """Restore the best-val_ll model weights in place; return (epoch, val_ll)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("kind") != "best":
        sys.exit(f"--eval_best: {path} is not a best-validation checkpoint")
    have, want = ck.get("fingerprint", {}), fingerprint
    diff = [k for k in want if have.get(k) != want[k]]
    if diff:
        sys.exit(
            "--eval_best: best.pt was written by a DIFFERENT configuration, so "
            "the model in it is not this arm. Mismatched:\n"
            + "\n".join(f"    {k}: checkpoint {have.get(k)!r} vs now {want[k]!r}"
                         for k in diff)
            + f"\n  Delete {path} to rebuild it for this configuration.")

    ode_func.load_state_dict(ck["ode_func"])
    for mod, key in ((B, "B"), (Q, "Q"), (cov_infl, "cov_infl")):
        if mod is not None and ck.get(key) is not None:
            mod.load_state_dict(ck[key])
    if alpha_latent is not None and ck.get("alpha_latent") is not None:
        with torch.no_grad():
            alpha_latent.copy_(ck["alpha_latent"].to(alpha_latent.device))
    return int(ck["epoch"]), float(ck["val_ll"])


def make_ensemble(x0, N_ensem, init_C_param):
    """(bs, x_dim) initial means -> (bs, N_ensem, x_dim) perturbed ensemble."""
    bs, x_dim = x0.shape
    return init_C_param(x0.unsqueeze(-2).expand(bs, N_ensem, x_dim))


def param_report(f, true_vals):
    """(relative MAE, per-name relative error) of the model's PHYSICAL values."""
    cur = f.physical_parameters()
    rel = {n: (float(cur[n]) - true_vals[n]) / true_vals[n]
           for n in f.param_names if n in true_vals}
    # NaN for an emulator (no physical coefficients)
    mae = float(np.mean([abs(v) for v in rel.values()])) if rel else float("nan")
    return mae, rel, cur


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    # emulator options; inert under the default --model coefficients
    qg_emulator.add_arguments(parser)
    # ---- data ---------------------------------------------------------------- #
    parser.add_argument("--snap_dir",
                        default="data/phillips_qg_U1_seed0_N48x96",
                        help="Phillips snapshots generated at the true coefficients")
    parser.add_argument("--coarsen", type=int, default=1,
                        help="spectral coarsening (1 = saved 96x48 grid); nu is "
                             "resolution-specific")
    parser.add_argument("--split_frac", type=float, default=0.8)
    parser.add_argument("--obs_stride", type=int, default=1,
                        help="snapshots between assimilated timepoints")
    parser.add_argument("--max_snaps", type=int, default=0,
                        help="use only the first N snapshots of the record (0 = all)")
    parser.add_argument("--n_train", type=int, default=0)
    parser.add_argument("--n_test", type=int, default=0)
    parser.add_argument("--val_frac", type=float, default=0.0,
                        help="fraction of the held-out region (after --split_frac) "
                             "used for validation, taken from its front; 0 disables")
    parser.add_argument("--n_val", type=int, default=0,
                        help="cap on validation timepoints (0 = the whole span)")
    parser.add_argument("--burn_in", type=int, default=0)
    parser.add_argument("--n_fc", type=int, default=64)

    # ---- the parameters being identified -------------------------------------- #
    parser.add_argument("--true_params",
                        default="QG/models/phillips_qg_true_params.pt",
                        help="target coefficients; used only for scoring and the "
                             "perfect-model baseline")
    parser.add_argument("--init_params",
                        default="QG/models/phillips_qg_perturbed_btu50_up.pt",
                        help="where the optimizer starts")
    # nu (hyperviscosity) is excluded by default: it is not identifiable from
    # the data and also sets the RK4 stability limit.
    parser.add_argument("--learn", nargs="+",
                        default=["beta", "tau_f", "kd", "jac_scale", "U"],
                        help="coefficients to learn; 'all' includes nu, 'none' "
                             "is a frozen-model control")
    parser.add_argument("--lr_params", type=float, default=3e-2,
                        help="learning rate on the latent (not physical) coefficients")
    parser.add_argument("--lr_param", action="append", default=[],
                        metavar="NAME=LR",
                        help="per-coefficient learning-rate override, repeatable "
                             "(e.g. tau_f=1e-2); LR 0 freezes it")
    parser.add_argument("--ode_step", type=float, default=0.005,
                        help="RK4 sub-step inside each assimilation window "
                             "(hyperviscous stability limit at the true nu is 1.5e-2)")
    parser.add_argument("--nu_max_frac", type=float, default=0.5,
                        help="stop if ode_step exceeds this fraction of the "
                             "hyperviscous stability limit at the current nu")
    parser.add_argument("--no_adjoint", action="store_true",
                        help="backprop through the RK4 steps instead of the adjoint "
                             "ODE (more memory; for gradient checks)")
    parser.add_argument("--param_dtype", default="float32",
                        choices=["float32", "float64"])

    # ---- observation network -------------------------------------------------- #
    parser.add_argument("--obs_every", type=int, default=2)
    parser.add_argument("--obs_layout", default="grid",
                        choices=["grid", "random", "column"],
                        help="grid: every k-th point; random: --obs_frac of the flat "
                             "state; column: --obs_frac of grid locations, all layers")
    parser.add_argument("--obs_frac", type=float, default=0.0)
    parser.add_argument("--obs_seed", type=int, default=7)
    parser.add_argument("--tv_no_woodbury", action="store_true",
                        help="3DVar with --time_varying_H: solve the full (y_dim, y_dim) "
                             "system instead of the (exact) Woodbury route")
    parser.add_argument("--tv_cache_localized_C", action="store_true",
                        help="3DVar with --time_varying_H and localization: build "
                             "taper*(C0 + B B^T) once per window (dense x_dim^2 memory)")
    parser.add_argument("--time_varying_H", action="store_true",
                        help="redraw the observation network independently at every "
                             "observation time (needs a random layout)")
    parser.add_argument("--obs_noise_frac", type=float, default=0.05)
    parser.add_argument("--init_noise_frac", type=float, default=0.5)

    # ---- assimilation --------------------------------------------------------- #
    parser.add_argument("--method", type=str, default="EnKF",
                        choices=["EnKF", "3DVar", "Ens3DVar", "3DVarK"],
                        help="3DVarK learns the gain K directly (initialized at the "
                             "3DVar gain; static network only; trained on "
                             "forecast-innovation MSE)")
    parser.add_argument("--N_ensem", type=int, default=10)
    parser.add_argument("--tapering", type=float, default=5.0)
    parser.add_argument("--periodic_y", action="store_true", default=True,
                        help="taper wraps in y (the Phillips domain is doubly periodic)")
    parser.add_argument("--cov_inflation", type=float, default=1.05)
    parser.add_argument("--p", type=int, default=None)
    parser.add_argument("--b_init", default="climatology",
                        choices=["climatology", "random", "obsop", "zeros"],
                        help="'zeros' gives C = C0 with zero gradient in B (a fixed-C0 "
                             "control under --b_param sum)")
    parser.add_argument("--b_param", default="sum", choices=["sum", "factor"],
                        help="'sum': C = C0 + B B^T. 'factor': C = (L0 + B)(L0 + B)^T "
                             "with L0 the climatological factor and B = 0 at init "
                             "(nonzero gradient at init); sets --p, --b_init, C0 itself")
    parser.add_argument("--b_std_frac", type=float, default=1.0)
    parser.add_argument("--bg_scale", type=float, default=0.0,
                        help="std for --c0_init identity / --b_init obsop "
                             "(0 = observation noise std)")
    parser.add_argument("--c0_init", default="none",
                        choices=["none", "climatology", "identity"],
                        help="C0 in C = C0 + B B^T; required when --p < x_dim "
                             "(otherwise the background is rank-deficient)")
    parser.add_argument("--c0_snaps", default=None,
                        help=".pt with an (n, x_dim) snapshot matrix for C0, "
                             "instead of the truth training span")
    parser.add_argument("--c0_std_frac", type=float, default=0.25,
                        help="std scale on C0, as a fraction of the eddy PV std")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--localization_mode", default="taper",
                        choices=["taper", "support", "none"])
    parser.add_argument("--psd_ridge", type=float, default=0.0)
    parser.add_argument("--analysis_chunk", type=int, default=0)
    parser.add_argument("--no_cache_taper_rows", action="store_true")

    # ---- training -------------------------------------------------------------- #
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--L", type=int, default=5,
                        help="truncation length in windows")
    parser.add_argument("--lr_B", type=float, default=1e-2)
    parser.add_argument("--lr_K", type=float, default=None,
                        help="--method 3DVarK only: learning rate of the gain")
    parser.add_argument("--lr_Q", type=float, default=1e-2)
    parser.add_argument("--init_Q_frac", type=float, default=0.02)
    parser.add_argument("--init_Q_std", type=float, default=None,
                        help="absolute initial model-error std, overriding "
                             "--init_Q_frac (a fraction of eddy_std)")
    parser.add_argument("--lr_covinfl", type=float, default=None)
    parser.add_argument("--lr_alpha", type=float, default=None)
    parser.add_argument("--clip_grad", action="store_true")
    parser.add_argument("--clip_norm", type=float, default=1.0)
    parser.add_argument("--print_update_mae", action="store_true",
                        help="print the relative parameter MAE after every update")
    parser.add_argument("--log_updates", action="store_true",
                        help="record gradient norm and physical values per update")

    # ---- bookkeeping ----------------------------------------------------------- #
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--eval_seed", type=int, default=1234)
    parser.add_argument("--folder_name", default="qg_param_estim")
    parser.add_argument("--data_cache", default="results3/qg_data_cache")
    parser.add_argument("--save_res", action="store_true")
    parser.add_argument("--eval_only", action="store_true",
                        help="load the --resume checkpoint and only run the final "
                             "evaluation")
    parser.add_argument("--checkpoint_every", type=int, default=1,
                        help="write {folder}/checkpoint.pt every N epochs (0 = off)")
    parser.add_argument("--no_best_checkpoint", action="store_true",
                        help="do not save {folder}/best.pt (best val_ll weights)")
    parser.add_argument("--eval_best", action="store_true",
                        help="with --eval_only, evaluate best.pt; outputs get a "
                             "_best suffix")
    parser.add_argument("--resume_from", default=None,
                        help="explicit checkpoint path")
    parser.add_argument("--resume", action="store_true",
                        help="continue from {folder}/checkpoint.pt if it exists; "
                             "--epochs may be raised, other settings must match")
    parser.add_argument("--dry_run", action="store_true",
                        help="build everything, print the plan, and exit before "
                             "baselines and training")
    parser.add_argument("--no_baseline", action="store_true")
    parser.add_argument("--profile", action="store_true",
                        help="cost probe: write per-epoch training wall time and peak "
                             "GPU memory to {folder}/profile.npy, and per-update "
                             "costs to profile_updates.npy")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64 if args.param_dtype == "float64" else torch.float32
    print(f"device: {device}   dtype: {dtype}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # ---- argument consistency ------------------------------------------------- #
    if args.method in ("3DVar", "3DVarK") and args.N_ensem > 1:
        sys.exit(f"N_ensem can only be 1 if selecting {args.method}")
    if args.method == "3DVarK":
        if args.time_varying_H:
            sys.exit("--method 3DVarK learns ONE gain for ONE network; it is "
                     "undefined under --time_varying_H")
        if args.lr_K is None:
            sys.exit("--method 3DVarK needs --lr_K")
    elif args.lr_K is not None:
        sys.exit("--lr_K is only meaningful for --method 3DVarK")
    if args.method == "EnKF" and args.p is not None:
        sys.exit("--p is only meaningful for 3DVar / Ens3DVar (EnKF has no B)")
    if (args.tv_no_woodbury or args.tv_cache_localized_C) and args.method != "3DVar":
        sys.exit(f"--tv_no_woodbury / --tv_cache_localized_C are 3DVar-only "
                 f"(the gain they act on does not exist for {args.method}).")
    if (args.tv_no_woodbury or args.tv_cache_localized_C) and not args.time_varying_H:
        sys.exit("--tv_no_woodbury / --tv_cache_localized_C only affect the "
                 "moving-network path; without --time_varying_H the gain is built "
                 "once per window and neither flag does anything.")
    if args.b_param == "factor":
        if args.method == "EnKF":
            sys.exit("--b_param factor is only meaningful for 3DVar / Ens3DVar "
                     "(EnKF has no B)")
        if args.p is not None:
            sys.exit(
                f"--b_param factor sets --p itself: L0 is the climatological "
                f"factor, so its column count IS the snapshot count. A wider B "
                f"only adds columns where L0 is zero, and those columns carry "
                f"just the quadratic B B^T -- stationary at B = 0, which is the "
                f"whole thing this parametrization exists to avoid. Drop "
                f"--p {args.p}.")
        if args.c0_init != "none":
            sys.exit(
                f"--b_param factor absorbs C0 into L0 (C0 = L0 L0^T), so "
                f"--c0_init must stay 'none'; got '{args.c0_init}'. The scale is "
                f"still --c0_std_frac and the snapshots are still --c0_snaps.")
        if args.b_init != "climatology":
            sys.exit(
                f"--b_param factor starts B at exactly 0 by construction, so "
                f"--b_init is meaningless here; got '{args.b_init}'. Note this is "
                f"NOT --b_init zeros: there dC/dB = 0 and B never moves, here "
                f"dC/dB = L0.")
    elif args.method in ("3DVar", "Ens3DVar") and args.p is None:
        args.p = 64
        print(f"--p not given; using a rank-{args.p} background factor B")
    if args.method == "Ens3DVar" and not 0 < args.alpha < 1:
        sys.exit("--alpha must lie strictly in (0, 1)")
    if not 1.0 <= args.cov_inflation < 2.0:
        sys.exit(f"--cov_inflation must lie in [1, 2); got {args.cov_inflation}")
    if args.cov_inflation == 1.0 and args.lr_covinfl is not None:
        sys.exit("--cov_inflation 1.0 turns inflation off entirely, so it cannot "
                 "also be learned")
    if args.epochs < 1:
        sys.exit("--epochs must be at least 1")
    if args.obs_stride < 1:
        sys.exit("--obs_stride must be at least 1")
    if not 0 < args.split_frac < 1:
        sys.exit("--split_frac must lie strictly in (0, 1)")

    if args.max_snaps < 0:
        sys.exit("--max_snaps must be >= 0")
    # spacing and layout come from the record itself
    args.record_layout = record_layout(args.snap_dir)
    args.snap_dt = record_snap_dt(args.snap_dir)
    t_obs_step = args.snap_dt * args.obs_stride
    n_sub = t_obs_step / args.ode_step
    if abs(n_sub - round(n_sub)) > 1e-9:
        sys.exit(f"--ode_step {args.ode_step} does not divide the window "
                 f"{t_obs_step} into a whole number of sub-steps ({n_sub:.4f}). "
                 f"torchdiffeq would take a short final step of a different size, "
                 f"so the propagator would not be the one reported.")
    n_sub = int(round(n_sub))

    learn_arg = [s for s in args.learn]
    if learn_arg == ["all"]:
        learn = "all"
    elif learn_arg == ["none"]:
        learn = ()
    else:
        learn = tuple(learn_arg)

    folder = (f"results3/{args.folder_name}/QGparam_{args.method}"
              f"_coarsen{args.coarsen}_N{args.N_ensem}_obsevery{args.obs_every}"
              f"_stride{args.obs_stride}_L{args.L}_ep{args.epochs}"
              f"_lrp{args.lr_params}_step{args.ode_step}"
              f"_taper{args.tapering}_infl{args.cov_inflation}_seed{args.seed}"
              # suffixes below are appended only for non-default settings
              + (f"_{args.obs_layout}{args.obs_frac}"
                 if args.obs_layout != "grid" else "")
              + ("_varyH" if args.time_varying_H else "")
              + (f"_emulator_lre{args.lr_emulator}_w{args.emulator_width}"
                 f"_d{args.emulator_depth}_{args.forecast_mode}"
                 f"{qg_emulator.init_suffix(args)}"
                 if args.model == "emulator" else "")
              + (f"_sdt{args.snap_dt:g}" if args.record_layout != "npz" else "")
              + (f"_ns{args.max_snaps}" if args.max_snaps > 0 else ""))
    os.makedirs(folder, exist_ok=True)
    print(f"results -> {folder}")

    ######### Grid #########
    if args.record_layout == "memmap":
        X_all, info = open_memmap_record(args.snap_dir, args.coarsen, device,
                                         args.max_snaps)
    else:
        _, info = load_phillips_snapshot(args.snap_dir, 0, args.coarsen)
    Ny, Nx = info["Ny"], info["Nx"]
    x_dim = 2 * Ny * Nx
    n_files = info["n_files"]

    print(f"grid          {Ny} x {Nx} per layer  (coarsen={args.coarsen})")
    print(f"x_dim         {x_dim}")
    print(f"snapshots     {n_files} at dt {args.snap_dt:g} ({args.record_layout} "
          f"record); window {t_obs_step} "
          f"= {n_sub} RK4 sub-steps of {args.ode_step}")
    print(f"eddy PV std   {info['eddy_std']:.4f}")
    if args.coarsen != 1:
        print(f"  WARNING: --coarsen {args.coarsen} changes the grid, and nu is "
              f"resolution-specific (it scales as 2**8 per halving). The saved "
              f"true nu is NOT the right target on this grid.")

    ######### Ground truth: the saved trajectory itself #########
    if args.record_layout == "memmap":
        print(f"              read lazily from pv.npy: only the rows this run "
              f"touches are loaded")
    else:
        X_all = load_trajectory(args.snap_dir, args.coarsen, n_files, device,
                                cache_dir=args.data_cache or None).to(device)
        if args.max_snaps > 0:
            X_all = X_all[:min(args.max_snaps, X_all.shape[0])]
            n_files = X_all.shape[0]

    ######### 80/20 contiguous split #########
    split = int(round(args.split_frac * n_files))
    k = args.obs_stride
    if split < k or split + 1 + k >= n_files:
        sys.exit(f"--split_frac {args.split_frac} and --obs_stride {k} leave no "
                 f"room in a {n_files}-snapshot run (split at {split})")
    train_ic = 0
    train_idx = list(range(train_ic + k, split + 1, k))

    # held-out region: validation from its front, test from the rest
    if not 0.0 <= args.val_frac < 1.0:
        sys.exit("--val_frac must lie in [0, 1)")
    n_hold = n_files - (split + 1)
    val_ic = val_idx = None
    if args.val_frac > 0:
        n_val_snaps = int(round(args.val_frac * n_hold))
        if n_val_snaps <= k or n_hold - n_val_snaps <= k:
            sys.exit(f"--val_frac {args.val_frac} leaves no room: the held-out "
                     f"region is {n_hold} snapshots and --obs_stride {k} needs "
                     f"more than {k} on each side of the val/test boundary.")
        val_ic = split + 1
        val_idx = list(range(val_ic + k, val_ic + n_val_snaps, k))
        test_ic = val_ic + n_val_snaps
    else:
        test_ic = split + 1
    test_idx = list(range(test_ic + k, n_files, k))

    if args.n_train > 0:
        train_idx = train_idx[:args.n_train]
    if args.n_test > 0:
        test_idx = test_idx[:args.n_test]
    if val_idx is not None and args.n_val > 0:
        val_idx = val_idx[:args.n_val]
    if not train_idx or not test_idx or (val_idx is not None and not val_idx):
        sys.exit("empty split; reduce --obs_stride or adjust --split_frac / "
                 "--val_frac")
    n_train, n_test = len(train_idx), len(test_idx)
    n_val = len(val_idx) if val_idx is not None else 0
    burn_in = min(args.burn_in if args.burn_in > 0 else n_test // 5, n_test - 1)
    val_burn_in = (min(args.burn_in if args.burn_in > 0 else n_val // 5, n_val - 1)
                   if n_val else 0)

    print(f"split         train {n_train} timepoints (snapshots {train_idx[0]}"
          f"-{train_idx[-1]}, IC {train_ic}) | "
          + (f"val {n_val} (snapshots {val_idx[0]}-{val_idx[-1]}, IC {val_ic}) | "
             if n_val else "val OFF (--val_frac 0) | ")
          + f"test {n_test} (snapshots {test_idx[0]}-{test_idx[-1]}, IC {test_ic})"
          f" | burn_in {burn_in}")
    if n_val:
        print(f"              MODEL SELECTION reads val_ll. test_ll is reported "
              f"but must not be used to choose hyperparameters.")
    print(f"              --L {args.L} = {args.L * t_obs_step} time units per "
          f"truncation window (predictability horizon for this perturbation: "
          f"~7 t.u.)")

    x_truth_train = X_all.index_select(0, torch.tensor(train_idx, device=device)
                                       ).unsqueeze(1)
    x_truth_test = X_all.index_select(0, torch.tensor(test_idx, device=device)
                                      ).unsqueeze(1)
    x0_train = X_all[train_ic].unsqueeze(0)
    x0_test = X_all[test_ic].unsqueeze(0)
    X_train_span = X_all[:split + 1]

    x_truth_val = x0_val = t_obs_val = None
    if n_val:
        x_truth_val = X_all.index_select(
            0, torch.tensor(val_idx, device=device)).unsqueeze(1)
        x0_val = X_all[val_ic].unsqueeze(0)
        t_obs_val = t_obs_step * torch.arange(1, n_val + 1, device=device)

    t_obs_train = t_obs_step * torch.arange(1, n_train + 1, device=device)
    t_obs_test = t_obs_step * torch.arange(1, n_test + 1, device=device)
    t0 = 0.

    ######### Observation model #########
    # one rng stream (seeded by --obs_seed) for all networks
    _obs_rng = np.random.default_rng(args.obs_seed)
    if args.time_varying_H:
        sched_train, y_dim = build_obs_schedule(args, Ny, Nx, x_dim, n_train, _obs_rng)
        sched_test, y_dim_test = build_obs_schedule(args, Ny, Nx, x_dim, n_test,
                                                    _obs_rng)
        if y_dim_test != y_dim:
            sys.exit(f"train and test networks disagree on y_dim "
                     f"({y_dim} vs {y_dim_test})")
        # drawn last so train/test networks don't depend on --val_frac
        sched_val = (build_obs_schedule(args, Ny, Nx, x_dim, n_val, _obs_rng)[0]
                     if n_val else None)
    else:
        # one fixed network shared by train, val and test
        _idx0 = build_obs_indices(args, Ny, Nx, x_dim, _obs_rng)
        sched_train, sched_test = [_idx0] * n_train, [_idx0] * n_test
        sched_val = [_idx0] * n_val if n_val else None
        y_dim = len(_idx0)

    tv = args.time_varying_H
    # filters take a list of operators when H varies, else a single module
    obs_funcs = [nn_templates_QG.Selection(x_dim, y_dim, i).to(device)
                 for i in (sched_train if tv else sched_train[:1])]
    obs_funcs_test = [nn_templates_QG.Selection(x_dim, y_dim, i).to(device)
                      for i in (sched_test if tv else sched_test[:1])]
    obs_funcs_val = ([nn_templates_QG.Selection(x_dim, y_dim, i).to(device)
                      for i in (sched_val if tv else sched_val[:1])]
                     if n_val else None)
    true_obs_func = obs_funcs if tv else obs_funcs[0]
    true_obs_func_test = obs_funcs_test if tv else obs_funcs_test[0]
    true_obs_func_val = (None if not n_val else
                         (obs_funcs_val if tv else obs_funcs_val[0]))
    # index schedules handed to the fast analysis path, in the same shape
    obs_indices = ([f.indices for f in obs_funcs] if tv else obs_funcs[0].indices)
    obs_indices_test = ([f.indices for f in obs_funcs_test] if tv
                        else obs_funcs_test[0].indices)
    obs_indices_val = (None if not n_val else
                       ([f.indices for f in obs_funcs_val] if tv
                        else obs_funcs_val[0].indices))

    obs_std = args.obs_noise_frac * info["eddy_std"]
    noise_R_true = noise.AddGaussian(
        y_dim, torch.tensor(obs_std), param_type="scalar").to(device)
    # R = sigma^2 I at every time; repeated per time when H varies
    noise_R_arg = ([noise_R_true] * max(n_train, n_test, n_val) if tv
                   else noise_R_true)
    R_span = dict(train=noise_R_arg, test=noise_R_arg, val=noise_R_arg)

    print(f"obs           Selection, y_dim {y_dim} "
          f"({100 * y_dim / x_dim:.1f}% of the state), noise std {obs_std:.4f}")
    print(f"obs layout    {args.obs_layout}"
          + (f", all {2} layers at each of {y_dim // 2} grid locations "
             f"({100 * (y_dim // 2) / (Ny * Nx):.1f}% of {Ny * Nx} locations)"
             if args.obs_layout == "column" else ""))
    if tv:
        # state coverage of the moving network over one window and the whole span
        L_win = min(args.L, n_train)
        cov_win = np.unique(np.concatenate(sched_train[:L_win])).size
        cov_all = np.unique(np.concatenate(sched_train)).size
        print(f"obs network   TIME-VARYING, redrawn independently at each of "
              f"{n_train} train / {n_test} test times (seed {args.obs_seed})")
        print(f"              union over one L={L_win} window: {cov_win} of {x_dim} "
              f"components ({100 * cov_win / x_dim:.1f}%);  over the whole train "
              f"span: {cov_all} ({100 * cov_all / x_dim:.1f}%)")
        if args.method in ("3DVar",):
            print(f"              COST: 3DVar rebuilds its gain at every observation "
                  f"time (H_t moves, C does not), instead of once per filter call. "
                  f"Expect a large slowdown vs a fixed network; smoke-test first.")
    else:
        print(f"obs network   FIXED for the whole run (seed {args.obs_seed}); "
              f"the unobserved components are never observed at any time")

    with torch.no_grad():
        def _observe(x_truth, sched):
            """y[j] = H_j x[j] + noise, with H_j the network at time j."""
            if not tv:
                return noise_R_true(true_obs_func(x_truth))
            rows = torch.stack([
                x_truth[j].index_select(-1, torch.as_tensor(idx, device=device).long())
                for j, idx in enumerate(sched)])
            return noise_R_true(rows)

        y_obs_train = _observe(x_truth_train, sched_train)
        y_obs_test = _observe(x_truth_test, sched_test)
        y_obs_val = _observe(x_truth_val, sched_val) if n_val else None


    ######### One-step forecast-evaluation pairs, from the test span #########
    fc_pool = [i for i in range(test_ic, n_files - k)]
    if not fc_pool:
        sys.exit("test span too short for forecast-evaluation pairs")
    sel = torch.linspace(0, len(fc_pool) - 1,
                         steps=min(args.n_fc, len(fc_pool))).round().long()
    fc_from = torch.tensor([fc_pool[i] for i in sel.tolist()], device=device)
    x0_fc = X_all.index_select(0, fc_from)
    true_fc = X_all.index_select(0, fc_from + k)
    persistence_rmse = torch.sqrt(utils.mse_loss(true_fc, x0_fc))
    persistence_mae = (true_fc - x0_fc).abs().mean()
    print(f"forecast set  {x0_fc.shape[0]} test-span pairs; persistence one-step "
          f"RMSE {persistence_rmse.item():.5f}"
          + (f", MAE {persistence_mae.item():.5f}" if args.model == "emulator" else ""))

    ######### The forecast model: true structure, wrong coefficients #########
    true_vals = da_methods.load_qg_params(args.true_params)
    print(f"\ntarget coefficients ({args.true_params}):")
    for n, v in true_vals.items():
        print(f"    {n:>10} = {v:.6g}")

    EMU = args.model == "emulator"
    if EMU:
        # normalization is fitted on the training span only
        _emu_span = as_tensor(X_train_span[:min(
            split + 1, max(args.emulator_norm_samples, 2) + k)])
        learned_ode_func = qg_emulator.build(
            args, Ny=Ny, Nx=Nx, n_layers=2, t_obs_step=t_obs_step,
            device=device, dtype=dtype,
            # pairs are k = obs_stride snapshots apart (one window)
            x_train=_emu_span[:-k], x_train_next=_emu_span[k:],
            save_init_to=folder)
    else:
        learned_ode_func = da_methods.qg_ode_func(
            args.init_params, Ny=Ny, Nx=Nx, Lx=info["Lx"], Ly=info["Ly"],
            forcing="phillips", learn=learn, device=device, dtype=dtype,
            dt=args.ode_step)

    mae0, rel0, _ = param_report(learned_ode_func, true_vals)
    if EMU:
        print("\ninitial parameter error vs truth: N/A -- the emulator has no "
              "physical coefficients. Skill is forecast_rmse against the "
              "persistence RMSE above, and val_ll for selection.")
    else:
        print(f"\ninitial parameter error vs truth: relative MAE {100*mae0:.2f}%")
        for n, r in rel0.items():
            print(f"    {n:>10} {100*r:+8.2f}%")
    trainable = [n for n, p in learned_ode_func.named_parameters() if p.requires_grad]
    if not trainable:
        print("NOTE: no coefficient is being learned (--learn none) -- this is the "
              "frozen-model control, and the only thing that can move is Q/B.")

    hyper_limit = learned_ode_func.max_stable_dt()
    if args.ode_step > args.nu_max_frac * hyper_limit:
        sys.exit(
            f"--ode_step {args.ode_step} is {100*args.ode_step/hyper_limit:.0f}% of "
            f"the hyperviscous stability limit {hyper_limit:.4g} at the INITIAL nu "
            f"= {learned_ode_func.physical_parameters()['nu']:.4g}, above the "
            f"--nu_max_frac {args.nu_max_frac:g} threshold. The same check runs "
            f"after every optimizer step, so this would stop the run immediately. "
            f"Lower --ode_step (5e-3 is a third of the limit) or raise "
            f"--nu_max_frac if you accept less headroom for nu to grow.")

    if EMU:
        # no hyperviscous limit for a U-Net (max_stable_dt() is +inf)
        print("\nstability     no hyperviscous limit: a U-Net has no nu, so the "
              "check that stops a coefficient run when nu grows is inert here")
        learned_method, learned_step, learned_ode_options, use_adjoint = \
            qg_emulator.forecast_settings(args, t_obs_step)
    else:
        print(f"\nstability     ode_step {args.ode_step} vs hyperviscous limit "
              f"{hyper_limit:.4g} ({100*args.ode_step/hyper_limit:.0f}% of it); "
              f"stop threshold {100*args.nu_max_frac:.0f}%")
        print(f"              truth was generated at dt {info['gen_dt']:g} with an "
              f"integrating factor; this is RK4 without one, so the perfect-model "
              f"baseline below is NOT zero error")

        learned_method, learned_step = "rk4", args.ode_step
        learned_ode_options = dict(step_size=learned_step)
        use_adjoint = not args.no_adjoint

    ######### Filter setup #########
    N_ensem = args.N_ensem
    init_std = args.init_noise_frac * info["eddy_std"]
    init_C_param = noise.AddGaussian(
        x_dim, torch.tensor(init_std), param_type="scalar").to(device)
    init_m = x0_train[0]
    print(f"init noise std {init_std:.4f}")

    taper = da_methods.GaspariCohn2d(args.tapering, Ny, Nx, 2, device,
                                     periodic_y=args.periodic_y)
    chunk = args.analysis_chunk if args.analysis_chunk > 0 else None
    cache_rows = not args.no_cache_taper_rows
    print(f"taper         GaspariCohn2d {tuple(taper.kernel.shape)}, "
          f"radius {args.tapering} cells, periodic_y {args.periodic_y}")
    fc_mem = ("adjoint ON, backward ODE" if use_adjoint
              else (f"ADJOINT OFF, 1 retained Euler step per window"
                    if EMU and args.forecast_mode == "onestep"
                    else f"ADJOINT OFF, {n_sub} retained RK4 sub-steps per window"))
    print(f"training mem  ~{args.L * y_dim * x_dim * 4 * 2 / 1e9:.2f} GB of "
          f"retained analysis blocks, plus the forecast graph ({fc_mem})")

    B = None
    C0 = None
    L0 = None
    learned_model_Q = None
    cov_infl = None
    alpha_latent = None

    def make_Q():
        q0 = (args.init_Q_std if args.init_Q_std is not None
              else args.init_Q_frac * info["eddy_std"])
        return noise.AddGaussian(
            x_dim, q0 * torch.ones(x_dim), "diag").to(device)

    # one optimizer group per learning rate; names are 'params.<coeff>.latent'
    if EMU and args.lr_param:
        sys.exit("--lr_param names a physical coefficient, which --model "
                 "emulator does not have. Use --lr_emulator.")
    _named = [(n, q) for n, q in learned_ode_func.named_parameters()
              if q.requires_grad]
    _coeff = lambda n: n.split(".")[1] if n.startswith("params.") else n
    _learnable = [_coeff(n) for n, _ in _named]

    lr_overrides = {}
    for _spec in args.lr_param:
        _name, _sep, _val = _spec.partition("=")
        _name = _name.strip()
        if not _sep:
            sys.exit(f"--lr_param wants NAME=LR; got '{_spec}'")
        try:
            _lr = float(_val)
        except ValueError:
            sys.exit(f"--lr_param {_name}: '{_val}' is not a number")
        if _lr < 0:
            sys.exit(f"--lr_param {_name}: rate must be >= 0; got {_lr}")
        if _name not in _learnable:
            sys.exit(
                f"--lr_param {_name}: '{_name}' is not a learnable coefficient "
                f"in this run. Learnable: {', '.join(_learnable)}. A "
                f"coefficient held out of --learn gets no gradient at all, so a "
                f"learning rate for it would do nothing.")
        lr_overrides[_name] = _lr

    _by_lr = {}
    for _n, _q in _named:
        # emulator weights form one group at --lr_emulator
        _by_lr.setdefault(args.lr_emulator if EMU
                          else lr_overrides.get(_coeff(_n), args.lr_params),
                          []).append((_coeff(_n), _q))
    param_group = [{"params": [q for _, q in _v], "lr": _lr}
                   for _lr, _v in sorted(_by_lr.items(), reverse=True)]
    param_group = [g for g in param_group if g["params"]]
    if lr_overrides:
        print(f"lr_params     {args.lr_params} default, "
              f"{len(param_group)} optimizer groups (on the LATENTS):")
        for _lr, _v in sorted(_by_lr.items(), reverse=True):
            _tag = "" if _lr == args.lr_params else "   <-- --lr_param override"
            print(f"              {_lr:<9g} {', '.join(c for c, _ in _v)}{_tag}")

    if args.method == "EnKF":
        if args.cov_inflation == 1.0:
            cov_infl = None
            print("cov inflation OFF (--cov_inflation 1.0)")
        else:
            cov_infl = nn_templates.cov_inflation(
                torch.logit(torch.tensor(args.cov_inflation - 1)), device=device)
        learned_model_Q = make_Q()
        groups = param_group + [{"params": learned_model_Q.parameters(),
                                 "lr": args.lr_Q}]
        if args.lr_covinfl is not None:
            groups.append({"params": cov_infl.parameters(), "lr": args.lr_covinfl})
        elif cov_infl is not None:
            for prm in cov_infl.parameters():
                prm.requires_grad_(False)
    else:
        if args.b_param == "factor":
            # C = (L0 + B)(L0 + B)^T with C0 = L0 L0^T: cross terms are linear
            # in B, so dC/dB = L0 at B = 0. p = snapshot count (no zero columns).
            _X0 = load_c0_snapshots(args.c0_snaps, X_train_span, x_dim, device,
                                    X_train_span.dtype)
            args.p = _X0.shape[0]
            args.b_init = "zeros"     # B is 0; the gradient comes from L0
            L0 = climatological_B(_X0, args.p, scale=args.c0_std_frac)
        B = torch.nn.Linear(args.p, x_dim, bias=False).to(device)
        with torch.no_grad():
            bg_scale = args.bg_scale if args.bg_scale > 0 else obs_std
            if args.b_init == "obsop":
                # B = bg_scale * H^T (needs p == y_dim)
                if args.p != y_dim:
                    sys.exit(f"--b_init obsop needs --p equal to y_dim ({y_dim}), "
                             f"because B = bg_scale * H^T is (x_dim, y_dim); got "
                             f"--p {args.p}.")
                if tv:
                    sys.exit("--b_init obsop is undefined under --time_varying_H: "
                             "B = bg_scale * H^T needs ONE H, and there are "
                             f"{n_train} of them. Use --b_init climatology or "
                             "zeros, whose background does not reference the "
                             "observation network.")
                B.weight.zero_()
                B.weight[obs_indices, torch.arange(y_dim, device=device)] = bg_scale
            elif args.b_init == "climatology":
                B.weight.copy_(climatological_B(X_train_span, args.p,
                                                scale=args.b_std_frac))
            elif args.b_init == "zeros":
                B.weight.zero_()
            else:
                B.weight.normal_(0., args.b_std_frac * info["eddy_std"]
                                 / math.sqrt(args.p))
            print(f"B init        {args.b_init}, rank {args.p}, sqrt(diag BB^T) mean "
                  f"{(B.weight ** 2).sum(-1).mean().sqrt().item():.4f} "
                  f"(obs noise std {obs_std:.4f})")
            if L0 is not None:
                print(f"B param       FACTOR: C = (L0 + B)(L0 + B)^T, not "
                      f"C0 + B B^T. B is 0 here but NOT inert -- dC/dB = L0.")
                print(f"L0            climatological factor {tuple(L0.shape)} "
                      f"({L0.numel() * L0.element_size() / 1e9:.3f} GB), scale "
                      f"{args.c0_std_frac}, rank <= {args.p - 1}; L0 L0^T IS the "
                      f"C0 the dense path would build, at "
                      f"{x_dim * x_dim * L0.element_size() / 1e9:.2f} GB")
                print(f"              sqrt(diag L0 L0^T) mean "
                      f"{(L0 ** 2).sum(-1).mean().sqrt().item():.4f}  "
                      f"COMBINED sqrt(diag C) mean "
                      f"{((L0 + B.weight) ** 2).sum(-1).mean().sqrt().item():.4f}")
            if args.c0_init == "identity":
                C0 = (bg_scale ** 2) * torch.eye(x_dim, device=device,
                                                 dtype=B.weight.dtype)
                diag_tot = (C0.diagonal() + (B.weight ** 2).sum(-1)).mean().sqrt()
                print(f"C0 init       identity * {bg_scale:.4f}^2, dense "
                      f"{tuple(C0.shape)} "
                      f"({C0.numel() * C0.element_size() / 1e9:.2f} GB), full rank")
                print(f"              sqrt(diag C0) {bg_scale:.4f} everywhere; "
                      f"COMBINED sqrt(diag C) mean {diag_tot.item():.4f} "
                      f"(obs noise std {obs_std:.4f})")
                print(f"              NOTE both terms are DIAGONAL at init, so the "
                      f"Gaspari-Cohn taper is a no-op and the analysis increment "
                      f"is nonzero only at observed points. B must learn the "
                      f"off-diagonal structure that spreads information.")
            elif args.c0_init == "climatology":
                _X0 = load_c0_snapshots(args.c0_snaps, X_train_span, x_dim,
                                        device, B.weight.dtype)
                C0 = climatological_C0(_X0, scale=args.c0_std_frac)
                diag_tot = (C0.diagonal() + (B.weight ** 2).sum(-1)).mean().sqrt()
                print(f"C0 init       climatology, dense {tuple(C0.shape)} "
                      f"({C0.numel() * C0.element_size() / 1e9:.2f} GB), scale "
                      f"{args.c0_std_frac}, rank <= {_X0.shape[0] - 1}")
                print(f"              sqrt(diag C0) mean "
                      f"{C0.diagonal().mean().sqrt().item():.4f}; "
                      f"COMBINED sqrt(diag C) mean {diag_tot.item():.4f}")
            elif args.p < x_dim and L0 is None:
                sys.exit(
                    f"--p {args.p} < x_dim {x_dim} but --c0_init is 'none'. "
                    f"B B^T would have rank at most {args.p}, so the analysis "
                    f"increment could never leave that subspace; "
                    f"torchEnKF/da_methods_QG.py now raises on this. Pass "
                    f"--c0_init climatology (or use --p {x_dim}).")
        groups = param_group + [{"params": B.parameters(), "lr": args.lr_B}]
        if args.method == "3DVarK":
            # K0 = 3DVar gain from the background above; the background is
            # then discarded.
            _idx = obs_indices
            _tv = da_methods._b_taper_view(
                taper, None, _idx, args.tapering, args.localization_mode,
                cache_rows, who="3DVarK init")
            with torch.no_grad():
                _, _K0 = da_methods.HCH_TR_chol_K(
                    true_obs_func, B.weight, R_span["train"], (1,),
                    taper if args.tapering is not None else None,
                    C0=C0, L0=L0, obs_indices=_idx, taper_view=_tv,
                    analysis_chunk=chunk, psd_ridge=args.psd_ridge)
            # K is stored in the slot named B
            B = torch.nn.Linear(y_dim, x_dim, bias=False).to(device)
            with torch.no_grad():
                B.weight.copy_(_K0[0].t())        # update = innov @ weight^T
            del _K0, _tv
            C0 = L0 = None
            groups = param_group + [{"params": B.parameters(), "lr": args.lr_K}]
            print(f"K init        3DVar gain from the background above, "
                  f"{tuple(B.weight.shape)} = {B.weight.numel() / 1e6:.1f}M "
                  f"free entries ({B.weight.numel() * 4 / 1e9:.2f} GB); "
                  f"background discarded. Loss: forecast-innovation MSE.")
        if args.method == "Ens3DVar":
            learned_model_Q = make_Q()
            alpha_latent = torch.nn.Parameter(
                torch.logit(torch.tensor(args.alpha)).to(device),
                requires_grad=args.lr_alpha is not None)
            groups.append({"params": learned_model_Q.parameters(), "lr": args.lr_Q})
            if args.lr_alpha is not None:
                groups.append({"params": [alpha_latent], "lr": args.lr_alpha})

    optimizer = torch.optim.Adam(groups)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=5)
    L = args.L

    ######### Dry run: the plan, then stop #########
    if args.dry_run:
        _upd = math.ceil(n_train / L)
        _mem = args.L * y_dim * x_dim * 4 * 2 / 1e9
        print(f"\nDRY RUN  method {args.method}  N_ensem {N_ensem}")
        print(f"  obs        {100 * y_dim / x_dim:5.1f}% of the state "
              f"(y_dim {y_dim} of {x_dim}), layout {args.obs_layout}, "
              f"{'MOVING' if tv else 'fixed'} network")
        print(f"  cadence    dt_obs {t_obs_step:g} t.u. "
              f"(--obs_stride {args.obs_stride} x snapshot dt {args.snap_dt:g}), "
              + (f"1 Euler step of {t_obs_step:g} per window (the U-Net map)"
                 if EMU and args.forecast_mode == "onestep"
                 else f"{n_sub} RK4 sub-steps of {args.ode_step:g} per window"))
        print(f"  window     --L {L} x dt_obs = {L * t_obs_step:g} t.u. per "
              f"truncation window (predictability horizon ~7 t.u.)")
        print(f"  train      {n_train} timepoints = {n_train * t_obs_step:g} t.u., "
              f"{_upd} updates/epoch x {args.epochs} epochs = "
              f"{_upd * args.epochs} updates")
        print(f"  val        " + (f"{n_val} timepoints = {n_val * t_obs_step:g} "
                                       f"t.u., burn_in {val_burn_in}  "
                                       f"<-- model selection reads val_ll"
                                       if n_val else "OFF (--val_frac 0)"))
        print(f"  test       {n_test} timepoints = {n_test * t_obs_step:g} t.u., "
              f"burn_in {burn_in}")
        print(f"  memory     ~{_mem:.2f} GB of retained analysis blocks"
              + (f" x {N_ensem} ensemble members on the forecast"
                 if N_ensem > 1 else ""))
        print(f"  results -> {folder}")
        print("DRY RUN OK")
        sys.exit(0)

    ######### Filter call, in one place so training and evaluation agree #########
    def run_filter(t_obs, y_obs, init_X, t_slice=None, t_start=t0, ode_func=None,
                   ode_method=None, ode_options=None, adjoint=None, span=None):
        start, end = (0, y_obs.shape[0]) if t_slice is None else t_slice
        # observation networks are per span (train / val / test)
        if span is None:
            span = ("test" if y_obs is y_obs_test else
                    "val" if n_val and y_obs is y_obs_val else "train")
        ofun = {"test": true_obs_func_test, "val": true_obs_func_val}.get(
            span, true_obs_func)
        oidx = {"test": obs_indices_test, "val": obs_indices_val}.get(
            span, obs_indices)
        nR = R_span[span]
        if tv:
            # must use the same [start:end] slice as t_obs and y_obs below
            ofun, oidx = ofun[start:end], oidx[start:end]
            nR = nR[start:end]
        common = dict(
            save_filter_step={"mean"},
            t0=t_start, init_X=init_X,
            ode_method=learned_method if ode_method is None else ode_method,
            ode_options=learned_ode_options if ode_options is None else ode_options,
            adjoint=use_adjoint if adjoint is None else adjoint,
            tqdm=None, time_varying_obs=tv, example="QG",
            obs_indices=oidx, analysis_chunk=chunk,
            cache_taper_rows=cache_rows, taper=taper)
        f = learned_ode_func if ode_func is None else ode_func
        if args.method == "EnKF":
            return da_methods.EnKF(
                f, ofun, t_obs[start:end], y_obs[start:end],
                N_ensem, init_m, init_C_param, learned_model_Q, nR, device,
                var_inflation=None if cov_infl is None else cov_infl(),
                **common)
        if args.method == "3DVarK":
            return da_methods._3DVar(
                f, ofun, t_obs[start:end], y_obs[start:end],
                N_ensem, init_m, init_C_param, nR, device,
                K_learned=B, localization_radius=args.tapering,
                localization_mode=args.localization_mode, **common)
        if args.method == "3DVar":
            return da_methods._3DVar(
                f, ofun, t_obs[start:end], y_obs[start:end],
                N_ensem, init_m, init_C_param, nR, device,
                B=B.weight, C0=C0, L0=L0, localization_radius=args.tapering,
                localization_mode=args.localization_mode, psd_ridge=args.psd_ridge,
                tv_woodbury=not args.tv_no_woodbury,
                tv_cache_localized_C=args.tv_cache_localized_C,
                **common)
        return da_methods.ens3DVar(
            f, ofun, t_obs[start:end], y_obs[start:end],
            N_ensem, init_m, init_C_param, learned_model_Q, nR,
            torch.sigmoid(alpha_latent), device, B=B.weight, C0=C0, L0=L0,
            var_inflation=args.cov_inflation,
            localization_radius=args.tapering,
            localization_mode=args.localization_mode, psd_ridge=args.psd_ridge,
            **common)

    def rmse_pair(x_filter):
        return (torch.sqrt(utils.mse_loss(x_filter, x_truth_test)).item(),
                torch.sqrt(utils.mse_loss(x_filter[burn_in:],
                                          x_truth_test[burn_in:])).item())

    ######### Reference points #########
    clim_rmse = torch.sqrt(utils.mse_loss(
        X_train_span.mean(dim=0, keepdim=True).unsqueeze(1), x_truth_test))
    print(f"\nreference points on the test trajectory:")
    print(f"  climatology RMSE          {clim_rmse.item():.5f}")
    print(f"  initial-condition RMSE    {init_std:.5f}")
    print(f"  observation noise std     {obs_std:.5f}")

    perfect_rmse = perfect_rmse_bi = init_rmse = init_rmse_bi = float("nan")
    if not args.no_baseline:
        # use the same initial-ensemble draw as the per-epoch eval, then
        # restore the RNG so training is unaffected
        _ref_rng = torch.get_rng_state()
        _ref_cuda = (torch.cuda.get_rng_state_all()
                     if torch.cuda.is_available() else None)
        torch.manual_seed(args.eval_seed)
        with torch.no_grad():
            # (a) perfect model (true coefficients); nonzero error due to
            #     discretization differences from the data generator
            perfect = da_methods.qg_ode_func(
                args.true_params, Ny=Ny, Nx=Nx, Lx=info["Lx"], Ly=info["Ly"],
                forcing="phillips", learn=(), device=device, dtype=dtype,
                dt=args.ode_step, verbose=False)
            _, p_res, p_ll = run_filter(
                t_obs_test, y_obs_test,
                make_ensemble(x0_test, N_ensem, init_C_param),
                ode_func=perfect, adjoint=False)
            perfect_rmse, perfect_rmse_bi = rmse_pair(p_res["mean"])
            print(f"  perfect model (TRUE coefficients): RMSE {perfect_rmse:.5f} "
                  f"(post-burn-in {perfect_rmse_bi:.5f}), LL {p_ll.mean().item():.2f}"
                  f"   <-- the floor")

            # (b) initial (perturbed) model; re-seed to reuse the same draw
            torch.manual_seed(args.eval_seed)
            _, i_res, i_ll = run_filter(
                t_obs_test, y_obs_test,
                make_ensemble(x0_test, N_ensem, init_C_param), adjoint=False)
            init_rmse, init_rmse_bi = rmse_pair(i_res["mean"])
            print(f"  initial (PERTURBED coefficients):  RMSE {init_rmse:.5f} "
                  f"(post-burn-in {init_rmse_bi:.5f}), LL {i_ll.mean().item():.2f}"
                  f"   <-- the start")
        np.save(f"{folder}/baseline.npy",
                np.array([perfect_rmse, perfect_rmse_bi, p_ll.mean().item(),
                          init_rmse, init_rmse_bi, i_ll.mean().item(),
                          clim_rmse.item(), init_std, obs_std,
                          persistence_rmse.item(), mae0]))
        torch.set_rng_state(_ref_rng)
        if _ref_cuda is not None:
            torch.cuda.set_rng_state_all(_ref_cuda)
        del p_res, p_ll, i_res, i_ll, perfect

    ######### Training #########
    monitor = []
    param_hist = [[0] + [float(learned_ode_func.physical_parameters()[n])
                         for n in learned_ode_func.param_names] + [mae0]]
    update_log = []

    ######### Resume #########
    # checkpoints live one level above `folder`, whose name embeds --epochs
    ckpt_path = (args.resume_from or
                 os.path.join(os.path.dirname(folder), "checkpoint.pt"))
    best_path = os.path.join(os.path.dirname(ckpt_path), "best.pt")
    fingerprint = checkpoint_fingerprint(args, x_dim, y_dim, trainable)
    start_epoch = 0
    if args.resume and os.path.exists(ckpt_path):
        start_epoch, monitor, param_hist, update_log = load_checkpoint(
            ckpt_path, ode_func=learned_ode_func, B=B, Q=learned_model_Q,
            cov_infl=cov_infl, alpha_latent=alpha_latent, optimizer=optimizer,
            scheduler=scheduler, fingerprint=fingerprint)
        _mae_now = param_hist[-1][-1] if param_hist else float("nan")
        print(f"RESUMED       {ckpt_path}: {start_epoch} epochs already done, "
              f"param MAE {100 * _mae_now:.2f}%, continuing to {args.epochs}")
        print(f"              optimizer and scheduler state restored, so this "
              f"is a continuation and not a warm restart")
        if start_epoch >= args.epochs and not args.eval_only:
            sys.exit(f"--resume: the checkpoint already has {start_epoch} "
                     f"epochs and --epochs is {args.epochs}; nothing to do. "
                     f"Raise --epochs to train further, or pass --eval_only to "
                     f"evaluate this checkpoint without training it.")
    elif args.resume:
        print(f"--resume     no checkpoint at {ckpt_path}; starting fresh")
    if args.eval_only and start_epoch == 0:
        sys.exit("--eval_only evaluates a TRAINED checkpoint, but none was "
                 f"loaded (looked for {ckpt_path}). Pass --resume and make sure "
                 "the arm has a checkpoint, or drop --eval_only.")
    if args.eval_best and not args.eval_only:
        sys.exit("--eval_best only means something with --eval_only: during "
                 "training the model in memory is the current epoch's, never "
                 "the best one.")

    # best val_ll so far, recovered from the (possibly resumed) monitor
    best_val_ll, best_epoch = -float("inf"), -1
    _best_written = False           # has THIS process written best.pt yet?
    if n_val:
        # val_ll column: 8 shared columns, +1 for cov_inflation / alpha
        _vi = 8 + (args.method in ("EnKF", "Ens3DVar"))
        for _i, _row in enumerate(monitor):
            _sc = _row[_vi]
            if _sc == _sc and _sc > best_val_ll:
                best_val_ll, best_epoch = float(_sc), _i + 1
        if best_epoch > 0 and start_epoch:
            print(f"best so far   epoch {best_epoch}, val_ll {best_val_ll:.2f} "
                  f"(read from the resumed monitor)")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    test_res = None                 # set by the per-epoch eval, or by --eval_only
    n_updates = math.ceil(n_train / L)
    print(f"\ntraining      {n_train} timepoints, {n_updates} updates/epoch "
          f"(L={L}), {args.epochs} epochs")
    print(f"learning      {trainable if trainable else 'nothing (control run)'}\n")

    PROF = args.profile and torch.cuda.is_available()
    prof_rows = []
    prof_upd = []         # [epoch, update, time_s, peak_alloc_gb, peak_reserved_gb]
    if PROF:
        # static memory before training (data, taper, L0/C0, model, Q)
        torch.cuda.synchronize(device)
        prof_static = torch.cuda.memory_allocated(device)

    for epoch in tqdm(range(start_epoch, args.epochs), desc="Training",
                      initial=start_epoch, total=args.epochs, leave=False):
        if PROF:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        s_time = time.time()
        train_log_likelihood = torch.zeros(1, device=device)
        train_state_est_loss = torch.tensor(0., device=device)
        t_start = t0
        X = make_ensemble(x0_train, N_ensem, init_C_param)

        if PROF:
            _ep_peak = _ep_resv = 0
        for start in range(0, n_train, L):
            if PROF:
                # per-update timing and peak memory
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                _u0 = time.time()
            optimizer.zero_grad()
            end = min(start + L, n_train)

            X, res, log_likelihood = run_filter(
                t_obs_train, y_obs_train, X, t_slice=(start, end), t_start=t_start)
            t_start = t_obs_train[end - 1]

            (-log_likelihood).mean().backward()
            if args.clip_grad:
                for g in optimizer.param_groups:
                    torch.nn.utils.clip_grad_norm_(g["params"], max_norm=args.clip_norm)

            if args.log_updates:
                def _gnorm(params):
                    gs = [p.grad.detach().norm() for p in params if p.grad is not None]
                    return torch.norm(torch.stack(gs)).item() if gs else 0.0
                with torch.no_grad():
                    win_rmse = torch.sqrt(
                        utils.mse_loss(res["mean"], x_truth_train[start:end])).item()
                    row = [epoch, start // L, float(t_start),
                           -log_likelihood.mean().item() / (end - start),
                           win_rmse,
                           _gnorm([p for p in learned_ode_func.parameters()
                                   if p.requires_grad]),
                           (_gnorm(learned_model_Q.parameters())
                            if learned_model_Q is not None else 0.0)]
                    row += [float(learned_ode_func.physical_parameters()[n])
                            for n in learned_ode_func.param_names]
                    update_log.append(row)

            optimizer.step()
            if PROF:
                torch.cuda.synchronize(device)
                _pk = torch.cuda.max_memory_allocated(device)
                _rv = torch.cuda.max_memory_reserved(device)
                _ep_peak, _ep_resv = max(_ep_peak, _pk), max(_ep_resv, _rv)
                prof_upd.append([epoch + 1, start // L + 1, time.time() - _u0,
                                 _pk / 1e9, _rv / 1e9])

            if args.print_update_mae and not EMU:
                with torch.no_grad():
                    u_mae, u_rel, _ = param_report(learned_ode_func, true_vals)
                    u_worst = (max(u_rel, key=lambda n: abs(u_rel[n]))
                               if u_rel else None)
                    tqdm.write(
                        f"  update {epoch:3d}.{start // L:<2d} "
                        f"({epoch * n_updates + start // L + 1:3d}/"
                        f"{args.epochs * n_updates}) | "
                        f"t {float(t_start):6.1f} | "
                        f"win RMSE {torch.sqrt(utils.mse_loss(res['mean'], x_truth_train[start:end])).item():8.4f} | "
                        f"param MAE {100 * u_mae:6.2f}% (from {100 * mae0:.2f}%)"
                        + (f" | worst {u_worst} {100 * u_rel[u_worst]:+.1f}%"
                           if u_worst else "")
                        + " | " + "  ".join(
                            f"{n} {100 * u_rel[n]:+.2f}%"
                            for n in learned_ode_func.param_names if n in u_rel))

            # the hyperviscous stability limit moves with nu; re-check it
            lim = learned_ode_func.max_stable_dt()
            if args.ode_step > args.nu_max_frac * lim:
                sys.exit(
                    f"\nSTOP at epoch {epoch}, update {start // L}: nu rose to "
                    f"{learned_ode_func.physical_parameters()['nu']:.4g}, whose "
                    f"hyperviscous stability limit is {lim:.4g}, and --ode_step "
                    f"{args.ode_step} is now above {args.nu_max_frac:g} of it. "
                    f"Lower --ode_step, lower --lr_params, or exclude nu from "
                    f"--learn (its KE elasticity is only -0.17, so it is weakly "
                    f"identifiable anyway).")

            train_log_likelihood += log_likelihood.detach().clone()
            train_state_est_loss += (
                utils.mse_loss(res["mean"], x_truth_train[start:end]) * (end - start))
        if PROF:
            torch.cuda.synchronize(device)
            prof_train_peak = max(_ep_peak, torch.cuda.max_memory_allocated(device))
            prof_train_resv = max(_ep_resv, torch.cuda.max_memory_reserved(device))
            torch.cuda.reset_peak_memory_stats(device)
            np.save(f"{folder}/profile_updates.npy", np.asarray(prof_upd))
            np.save(f"{folder}/profile_updates_columns.npy", np.array(
                ["epoch", "update", "time_s", "peak_alloc_gb",
                 "peak_reserved_gb"]))
        e_time = time.time()

        ######### Evaluation #########
        rng_state = torch.get_rng_state()
        cuda_state = (torch.cuda.get_rng_state_all()
                      if torch.cuda.is_available() else None)
        torch.manual_seed(args.eval_seed)
        with torch.no_grad():
            filter_rmse = torch.sqrt(train_state_est_loss / n_train)

            val_ll = val_rmse = val_rmse_bi = float("nan")
            if n_val:
                # re-seed afterwards so the test IC draw is unaffected
                _, v_res, v_ll = run_filter(
                    t_obs_val, y_obs_val,
                    make_ensemble(x0_val, N_ensem, init_C_param), adjoint=False)
                val_ll = v_ll.mean().item()
                val_rmse = torch.sqrt(
                    utils.mse_loss(v_res["mean"], x_truth_val)).item()
                val_rmse_bi = torch.sqrt(utils.mse_loss(
                    v_res["mean"][val_burn_in:],
                    x_truth_val[val_burn_in:])).item()
                del v_res, v_ll
                torch.manual_seed(args.eval_seed)

            X_test = make_ensemble(x0_test, N_ensem, init_C_param)
            _, test_res, test_log_likelihood = run_filter(
                t_obs_test, y_obs_test, X_test, adjoint=False)
            test_rmse, test_rmse_bi = rmse_pair(test_res["mean"])

            fc, _ = generate_data.generate(
                learned_ode_func, None,
                torch.tensor([t_obs_step], device=device), x0_fc, None, None, device,
                ode_method=learned_method, ode_options=learned_ode_options)
            forecast_rmse = torch.sqrt(utils.mse_loss(true_fc, fc[0]))
            forecast_mae = (true_fc - fc[0]).abs().mean()

            mae, rel, cur = param_report(learned_ode_func, true_vals)
            curr = [forecast_rmse.item(), filter_rmse.item(),
                    test_log_likelihood.mean().item(), e_time - s_time,
                    test_rmse, test_rmse_bi, train_log_likelihood.mean().item(),
                    mae]
            if args.method == "EnKF":
                curr.append(1.0 if cov_infl is None
                            else cov_infl().detach().cpu().item())
            if args.method == "Ens3DVar":
                curr.append(torch.sigmoid(alpha_latent).detach().cpu().item())
            curr += [val_ll, val_rmse, val_rmse_bi]
            if EMU:
                # NaN-pad older rows to keep the monitor rectangular
                curr.append(forecast_mae.item())
                for _r in monitor:
                    _r.extend([float("nan")] * (len(curr) - len(_r)))
            monitor.append(curr)
            param_hist.append([epoch + 1]
                              + [float(cur[n]) for n in learned_ode_func.param_names]
                              + [mae])
            np.save(f"{folder}/monitor.npy", np.asarray(monitor))
            np.save(f"{folder}/param_history.npy", np.asarray(param_hist))
            if args.log_updates:
                np.save(f"{folder}/updates.npy", np.asarray(update_log))
        torch.set_rng_state(rng_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)

        if PROF:
            torch.cuda.synchronize(device)
            prof_rows.append([epoch + 1, e_time - s_time,
                              (e_time - s_time) / n_updates,
                              prof_train_peak / 1e9, prof_train_resv / 1e9,
                              time.time() - e_time,
                              torch.cuda.max_memory_allocated(device) / 1e9,
                              prof_static / 1e9])
            np.save(f"{folder}/profile.npy", np.asarray(prof_rows))
            np.save(f"{folder}/profile_columns.npy", np.array(
                ["epoch", "train_time_s", "time_per_update_s",
                 "train_peak_alloc_gb", "train_peak_reserved_gb",
                 "eval_time_s", "eval_peak_alloc_gb", "static_alloc_gb"]))
            if epoch == start_epoch:
                with open(f"{folder}/profile_meta.json", "w") as _f:
                    json.dump(dict(
                        method=args.method, model=getattr(args, "model", None),
                        N_ensem=N_ensem, p=args.p, b_param=args.b_param,
                        c0_snaps=args.c0_snaps, obs_frac=args.obs_frac,
                        x_dim=int(x_dim), y_dim=int(y_dim), L=L,
                        n_train=n_train, n_updates=n_updates,
                        gpu=torch.cuda.get_device_name(device),
                        gpu_total_gb=torch.cuda.get_device_properties(
                            device).total_memory / 1e9,
                        n_trainable=int(sum(p_.numel() for g in groups
                                            for p_ in g["params"]))),
                        _f, indent=1)

        # schedule on val LL if available, else train LL
        val_score = val_ll
        scheduler.step(val_score if n_val else train_log_likelihood.mean())

        worst = max(rel, key=lambda n: abs(rel[n])) if rel else None
        tqdm.write(
            f"Epoch {epoch:3d} | train LL {train_log_likelihood.mean().item():12.2f}"
            + (f" | VAL LL {val_ll:12.2f}" if n_val else "")
            + (f" | forecast MAE {forecast_mae.item():.5f} (persistence "
               f"{persistence_mae.item():.5f}) | forecast RMSE "
               f"{forecast_rmse.item():.5f}" if EMU else
               f" | test RMSE {test_rmse_bi:.5f}"
               + (f" ({test_rmse_bi / perfect_rmse_bi:.2f}x perfect)"
                  if perfect_rmse == perfect_rmse else "")
               + f" | param MAE {100*mae:6.2f}% (from {100*mae0:.2f}%)")
            + (f" | worst {worst} {100*rel[worst]:+.1f}%" if worst else "")
            + f" | {e_time - s_time:.1f}s")

        # written at a completed epoch boundary; resume starts at epoch + 1
        if args.checkpoint_every and (
                (epoch + 1) % args.checkpoint_every == 0
                or epoch + 1 == args.epochs):
            _sz = save_checkpoint(
                ckpt_path, epoch=epoch + 1, ode_func=learned_ode_func, B=B,
                Q=learned_model_Q, cov_infl=cov_infl,
                alpha_latent=alpha_latent, optimizer=optimizer,
                scheduler=scheduler, monitor=monitor, param_hist=param_hist,
                update_log=update_log, fingerprint=fingerprint)
            if epoch == start_epoch:
                tqdm.write(f"checkpoint    {ckpt_path} ({_sz / 1e6:.0f} MB per "
                           f"write, rewritten every {args.checkpoint_every} "
                           f"epoch(s))")

        # best-validation checkpoint (every epoch; `x == x` guards against NaN)
        if n_val and not args.no_best_checkpoint and val_score == val_score \
                and val_score > best_val_ll:
            best_val_ll, best_epoch = val_score, epoch + 1
            _bsz = save_best_checkpoint(
                best_path, epoch=epoch + 1, val_ll=val_score,
                ode_func=learned_ode_func, B=B, Q=learned_model_Q,
                cov_infl=cov_infl, alpha_latent=alpha_latent,
                fingerprint=fingerprint)
            if not _best_written:
                _best_written = True
                tqdm.write(f"best.pt       {best_path} ({_bsz / 1e6:.0f} MB, "
                           f"rewritten whenever val_ll improves)")

    ######### Where the validation peak fell #########
    if n_val and not args.no_best_checkpoint and best_epoch > 0:
        _tail = ("  <-- the LAST epoch, so early stopping changes nothing here"
                 if best_epoch >= args.epochs else
                 f"  <-- training ran {args.epochs - best_epoch} epoch(s) PAST "
                 f"it; --eval_only --eval_best evaluates that model")
        print(f"\nbest val_ll   epoch {best_epoch} of {args.epochs}, "
              f"val_ll {best_val_ll:.2f}{_tail}")

    ######### Evaluate a finished checkpoint (--eval_only) #########
    # same seeding as the per-epoch eval, so results match monitor.npy
    if args.eval_only and test_res is None:
        if args.eval_best:
            if not os.path.exists(best_path):
                sys.exit(f"--eval_best: no best checkpoint at {best_path}. It is "
                         "written during training, so an arm trained before "
                         "best.pt existed has none -- retrain the arm, or drop "
                         "--eval_best to evaluate the end-of-training model.")
            _bep, _bvll = load_best_checkpoint(
                best_path, ode_func=learned_ode_func, B=B, Q=learned_model_Q,
                cov_infl=cov_infl, alpha_latent=alpha_latent,
                fingerprint=fingerprint)
            print(f"\n--eval_best   evaluating best.pt: epoch {_bep}, val_ll "
                  f"{_bvll:.2f}"
                  + (f". The validation peak IS the last trained epoch here, so "
                     f"this is the same model --eval_only would have evaluated."
                     if _bep == start_epoch else
                     f". This is NOT the end-of-training model at epoch "
                     f"{start_epoch}, so its numbers will not match "
                     f"monitor.npy's last row."))
        else:
            print(f"\n--eval_only   evaluating the checkpoint at epoch {start_epoch}, "
                  f"no training performed")
        torch.manual_seed(args.eval_seed)
        with torch.no_grad():
            if n_val:
                _, _v_res, _ = run_filter(
                    t_obs_val, y_obs_val,
                    make_ensemble(x0_val, N_ensem, init_C_param), adjoint=False)
                del _v_res
                torch.manual_seed(args.eval_seed)
            X_test = make_ensemble(x0_test, N_ensem, init_C_param)
            _, test_res, test_log_likelihood = run_filter(
                t_obs_test, y_obs_test, X_test, adjoint=False)
            test_rmse, test_rmse_bi = rmse_pair(test_res["mean"])
        print(f"              test RMSE {test_rmse:.5f}  "
              f"burn-in {test_rmse_bi:.5f}  "
              f"test LL {test_log_likelihood.mean().item():.2f}")

    ######### Save #########
    if not args.eval_only:
        np.save(f"{folder}/monitor.npy", np.asarray(monitor))
        cols = ["forecast_rmse", "train_filter_rmse", "test_ll", "epoch_time",
                "test_rmse", "test_rmse_burnin", "train_ll", "param_rel_mae"]
        if args.method == "EnKF":
            cols.append("cov_inflation")
        if args.method == "Ens3DVar":
            cols.append("alpha")
        cols += ["val_ll", "val_rmse", "val_rmse_burnin"]
        if EMU:
            cols.append("forecast_mae")
        np.save(f"{folder}/monitor_columns.npy", np.asarray(cols))
        np.save(f"{folder}/param_history.npy", np.asarray(param_hist))
        np.save(f"{folder}/param_history_columns.npy",
                np.asarray(["epoch"] + list(learned_ode_func.param_names) + ["rel_mae"]))
    if args.log_updates:
        np.save(f"{folder}/updates.npy", np.asarray(update_log))
        np.save(f"{folder}/updates_columns.npy", np.asarray(
            ["epoch", "update", "t_end", "neg_ll_per_step", "window_rmse",
             "grad_params", "grad_Q"] + list(learned_ode_func.param_names)))

    ######### Final verdict #########
    mae, rel, cur = param_report(learned_ode_func, true_vals)
    if EMU:
        # report forecast skill vs persistence (read from monitor)
        _fc0 = persistence_rmse.item()
        _fc = monitor[-1][0] if monitor else float("nan")
        _tr = monitor[-1][5] if monitor else float("nan")
        _fm = monitor[-1][-1] if monitor else float("nan")
        _fm0 = persistence_mae.item()
        print(f"\nfinal emulator after {args.epochs} epochs "
              f"({learned_ode_func.n_weights():,} weights):")
        print(f"  one-step forecast RMSE  {_fc:.5f}   "
              f"vs persistence {_fc0:.5f} "
              f"({'BEATS' if _fc < _fc0 else 'does NOT beat'} the identity map)")
        print(f"  one-step forecast MAE   {_fm:.5f}   vs persistence {_fm0:.5f}")
        print(f"  test filter RMSE        {_tr:.5f} (post-burn-in)")
        print("  no parameter MAE: the emulator has no physical coefficients")
    else:
        print(f"\nfinal coefficients after {args.epochs} epochs:")
        print(f"{'param':>10} {'true':>13} {'initial':>13} {'learned':>13} "
              f"{'init err':>10} {'final err':>10}")
    init_vals = da_methods.load_qg_params(args.init_params)
    if not EMU:
        for n in learned_ode_func.param_names:
            if n not in true_vals:
                continue
            print(f"{n:>10} {true_vals[n]:13.6g} {init_vals[n]:13.6g} "
                  f"{float(cur[n]):13.6g} {100*rel0[n]:+9.2f}% {100*rel[n]:+9.2f}%")
        print(f"\nrelative MAE {100*mae0:.2f}% -> {100*mae:.2f}%"
              f"   ({'IMPROVED' if mae < mae0 else 'NOT improved'})")

    if torch.cuda.is_available():
        print(f"peak GPU memory: "
              f"{torch.cuda.max_memory_allocated(device) / 1e9:.2f} GB allocated, "
              f"{torch.cuda.max_memory_reserved(device) / 1e9:.2f} GB reserved")

    if args.save_res:
        _sfx = "_best" if args.eval_best else ""
        torch.save(dict(theta={n: float(cur[n]) for n in learned_ode_func.param_names},
                        names=list(learned_ode_func.param_names),
                        true=true_vals, initial=init_vals,
                        rel_mae_initial=mae0, rel_mae_final=mae,
                        learned=trainable, Ny=Ny, Nx=Nx, coarsen=args.coarsen,
                        t_obs_step=t_obs_step, ode_step=args.ode_step,
                        train_idx=train_idx, test_idx=test_idx),
                   f"{folder}/learned_params{_sfx}.pt")
        torch.save(learned_ode_func.state_dict(), f"{folder}/learned_latents{_sfx}.pt")
        torch.save(dict(mean=test_res["mean"].cpu(), truth=x_truth_test.cpu(),
                        y_obs=y_obs_test.cpu(),
                        # (y_dim,) if fixed, (n_test, y_dim) if time-varying
                        obs_indices=(torch.as_tensor(np.stack(sched_test)) if tv
                                     else torch.as_tensor(sched_test[0])),
                        time_varying_H=tv, obs_layout=args.obs_layout),
                   f"{folder}/test_res{_sfx}.pt")
        if learned_model_Q is not None:
            torch.save(learned_model_Q.q_true().detach().cpu(), f"{folder}/Q{_sfx}.pt")
        if B is not None:
            torch.save(B.weight.detach().cpu(),
                       f"{folder}/{'K' if args.method == '3DVarK' else 'B'}{_sfx}.pt")
        if L0 is not None:
            # needed to reconstruct C = (L0 + B)(L0 + B)^T
            torch.save(L0.detach().cpu(), f"{folder}/L0.pt")
        print(f"saved learned coefficients and test results to {folder}"
              + (f"  (files suffixed _best)" if _sfx else ""))

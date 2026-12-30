"""Fine-cadence continuation of ``phillips_qg_U1_seed0_N48x96`` (emulation data).

Restarts from snap_000999 (t = 800.0025, already on the attractor) and integrates
the true two-layer Phillips model (QGTwoLayerLearnable, RK4, dt 2.5e-3, half the
filter's --ode_step) for 2500 t.u., saving PV every snap_dt = 0.05 t.u. to one
memory-mapped float64 array pv.npy of shape (n_snaps, 2, Ny, Nx). Checkpoints
every --ckpt_every snapshots; re-running the same command resumes.

    python QG/datagen/make_phillips_fine.py --verify   # reproduce saved snapshots
    python QG/datagen/make_phillips_fine.py --smoke    # 20 snapshots
    python QG/datagen/make_phillips_fine.py            # full run (resumable)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from torchEnKF.nn_templates_QG import QGTwoLayerLearnable  # noqa: E402

SRC = os.path.join(REPO, "data", "phillips_qg_U1_seed0_N48x96")
OUT = os.path.join(REPO, "data", "phillips_qg_U1_seed0_N48x96_dt005")

DT = 2.5e-3          # integration step; 2x finer than the filter's --ode_step
SNAP_DT = 0.05       # saved spacing; divides the old 0.5 exactly
PROD_TIME = 2500.0   # t.u. of new record, continuing from t = 800.0025
RESTART_SNAP = 999   # last snapshot of the existing record


def build_model(P, Ny, Nx, device, dtype=torch.float64):
    return QGTwoLayerLearnable(
        Ny=Ny, Nx=Nx, Lx=P["Lx"], Ly=P["Ly"], forcing="phillips",
        device=device, dtype=dtype,
        beta=P["beta"], nu=P["nu"], tau_f=P["tau_f"], kd=1.0, U=P["U"])


def rk4(f, x, dt):
    k1 = f(0.0, x)
    k2 = f(0.0, x + 0.5 * dt * k1)
    k3 = f(0.0, x + 0.5 * dt * k2)
    k4 = f(0.0, x + dt * k3)
    return x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0


def kinetic_energy(f, x, Ny, Nx):
    """KE as in the source snapshots' ``energy`` field (mean over layers, y, x)."""
    q = x.reshape(2, Ny, Nx)
    qh = torch.fft.rfft2(q, norm="forward")
    psi1h, psi2h = f.invert(qh[0], qh[1])
    psih = torch.stack((psi1h, psi2h), dim=0)
    u = torch.fft.irfft2(-f.iKY * psih, s=(Ny, Nx), norm="forward")
    v = torch.fft.irfft2(f.iKX * psih, s=(Ny, Nx), norm="forward")
    return float(0.5 * (u ** 2 + v ** 2).mean())


def load_src_snapshot(i):
    d = np.load(os.path.join(SRC, f"snap_{i:06d}.npz"))
    x = np.concatenate([d["pv_1"].ravel(), d["pv_2"].ravel()])
    return x, float(d["time"]), d["pv_1"].shape


def verify(f, Ny, Nx, device, starts=(100, 300, 500, 700, 900)):
    """Reproduce saved snapshots 0.5 t.u. ahead using the production stepping loop."""
    sd = 8.624
    print(f"\n=== fidelity: {len(starts)} starts, {SNAP_DT} t.u. blocks of "
          f"{int(round(SNAP_DT / DT))} RK4 steps, compared at lag 0.5 ===")
    errs = []
    for s in starts:
        x0, t0, _ = load_src_snapshot(s)
        ref, t1, _ = load_src_snapshot(s + 1)
        x = torch.as_tensor(x0, dtype=torch.float64, device=device)
        for _ in range(int(round(0.5 / SNAP_DT))):
            for _ in range(int(round(SNAP_DT / DT))):
                x = rk4(f, x, DT)
        e = float(torch.sqrt(((x.cpu() - torch.as_tensor(ref)) ** 2).mean()))
        errs.append(e)
        print(f"  snap {s:4d} (t={t0:8.2f}) -> {s+1:4d} (t={t1:8.2f}): "
              f"RMSE {e:.3e}  ({e / sd * 100:.2e}% of PV std)")
    m = float(np.mean(errs))
    print(f"  mean {m:.3e}  =  {m / sd:.2e} of the PV std")
    ok = m < 1e-5
    print("  VERDICT:", "PASS" if ok else "FAIL -- do not generate")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--prod_time", type=float, default=PROD_TIME)
    ap.add_argument("--snap_dt", type=float, default=SNAP_DT)
    ap.add_argument("--dt", type=float, default=DT)
    ap.add_argument("--ckpt_every", type=int, default=1000,
                    help="snapshots between checkpoints (1000 = 50 t.u.)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--verify", action="store_true", help="fidelity check, then exit")
    ap.add_argument("--smoke", action="store_true",
                    help="write only 20 snapshots, to a _smoke directory")
    args = ap.parse_args()

    meta = np.load(os.path.join(SRC, "metadata.npz"), allow_pickle=False)
    P = json.loads(str(meta["params_json"]))
    _, _, shape = load_src_snapshot(0)
    Ny, Nx = shape
    dev = args.device
    print(f"device {dev}   grid (Ny,Nx)=({Ny},{Nx})   Lx={P['Lx']} Ly={P['Ly']}")
    print(f"params beta={P['beta']} nu={P['nu']} tau_f={P['tau_f']} U={P['U']} kd=1.0")

    f = build_model(P, Ny, Nx, dev)
    lim = 0.9 * 2.78 / (P["nu"] * float(f.Grad8.max()))
    print(f"hyperviscous explicit dt limit {lim:.3e};  using dt={args.dt}")
    if args.dt >= lim:
        sys.exit("dt exceeds the explicit hyperviscous stability limit")

    if args.verify:
        sys.exit(0 if verify(f, Ny, Nx, dev) else 1)

    out = args.out + ("_smoke" if args.smoke else "")
    n_snaps = 20 if args.smoke else int(round(args.prod_time / args.snap_dt))
    steps_per_snap = int(round(args.snap_dt / args.dt))
    if abs(steps_per_snap * args.dt - args.snap_dt) > 1e-12:
        sys.exit(f"snap_dt {args.snap_dt} is not an integer multiple of dt {args.dt}")
    os.makedirs(out, exist_ok=True)
    pv_path = os.path.join(out, "pv.npy")
    ck_path = os.path.join(out, "checkpoint.npz")

    x0, t_restart, _ = load_src_snapshot(RESTART_SNAP)
    print(f"restart from {SRC}/snap_{RESTART_SNAP:06d}.npz at t = {t_restart}")
    print(f"writing {n_snaps} snapshots at snap_dt {args.snap_dt} "
          f"({steps_per_snap} RK4 steps each) -> t = "
          f"{t_restart + n_snaps * args.snap_dt}")
    print(f"pv.npy will be {n_snaps * 2 * Ny * Nx * 8 / 1e9:.2f} GB (float64)")

    if os.path.exists(pv_path):
        pv = np.lib.format.open_memmap(pv_path, mode="r+")
        if pv.shape != (n_snaps, 2, Ny, Nx):
            sys.exit(f"existing {pv_path} has shape {pv.shape}, expected "
                     f"{(n_snaps, 2, Ny, Nx)}; move it aside")
    else:
        pv = np.lib.format.open_memmap(pv_path, mode="w+", dtype=np.float64,
                                       shape=(n_snaps, 2, Ny, Nx))
    times = np.zeros(n_snaps, dtype=np.float64)
    energy = np.zeros(n_snaps, dtype=np.float64)

    done = 0
    x = torch.as_tensor(x0, dtype=torch.float64, device=dev)
    if os.path.exists(ck_path):
        ck = np.load(ck_path)
        done = int(ck["n_done"])
        x = torch.as_tensor(ck["state"], dtype=torch.float64, device=dev)
        times[:done] = ck["times"][:done]
        energy[:done] = ck["energy"][:done]
        print(f"RESUMING from checkpoint: {done}/{n_snaps} snapshots already "
              f"written, t = {ck['t']:.4f}")

    def checkpoint(k):
        pv.flush()
        tmp = ck_path + ".tmp"
        # file handle so np.savez does not append ".npz" (keeps rename atomic)
        with open(tmp, "wb") as fh:
            np.savez(fh, n_done=k, state=x.cpu().numpy(),
                     t=t_restart + k * args.snap_dt, times=times, energy=energy)
        os.replace(tmp, ck_path)

    t0 = time.perf_counter()
    for k in range(done, n_snaps):
        for _ in range(steps_per_snap):
            x = rk4(f, x, args.dt)
        pv[k] = x.detach().cpu().numpy().reshape(2, Ny, Nx)
        times[k] = t_restart + (k + 1) * args.snap_dt   # exact, no drift
        energy[k] = kinetic_energy(f, x, Ny, Nx)
        if not np.isfinite(energy[k]):
            checkpoint(k + 1)
            sys.exit(f"non-finite energy at snapshot {k}; integration blew up")
        if (k + 1) % args.ckpt_every == 0 or k + 1 == n_snaps:
            checkpoint(k + 1)
            el = time.perf_counter() - t0
            rate = (k + 1 - done) / el
            print(f"  {k+1:6d}/{n_snaps}  t={times[k]:9.3f}  KE={energy[k]:.4f}  "
                  f"[{rate:.1f} snap/s, ETA {(n_snaps - k - 1) / rate / 3600:.2f} h]",
                  flush=True)

    np.save(os.path.join(out, "time.npy"), times)
    np.save(os.path.join(out, "energy.npy"), energy)
    params = dict(P)
    params.update(dict(dt=args.dt, snap_dt=args.snap_dt, n_snaps=n_snaps,
                       prod_time=n_snaps * args.snap_dt, spinup_time=0.0,
                       sub_steps=steps_per_snap,
                       restarted_at=f"phillips_qg_U1_seed0_N48x96/snap_{RESTART_SNAP:06d}.npz",
                       restart_time=t_restart, t_start=t_restart,
                       t_end=float(times[-1]), fields="pv only (psi recoverable)",
                       dtype="float64", layout="pv.npy (n_snaps, 2, Ny, Nx) memmap",
                       generator="QG/datagen/make_phillips_fine.py",
                       integrator="RK4, QGTwoLayerLearnable(forcing='phillips')"))
    # mirror the source metadata layout; scalars only so allow_pickle=False works
    flat = {k: v for k, v in params.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)}
    np.savez(os.path.join(out, "metadata.npz"), x=meta["x"], y=meta["y"],
             params_json=json.dumps(params), **flat)
    print(f"\ndone: {n_snaps} snapshots, t = {t_restart:.4f} -> {times[-1]:.4f}")
    print(f"      {out}")


if __name__ == "__main__":
    main()

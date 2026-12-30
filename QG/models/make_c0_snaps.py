"""Climatological snapshot matrix of a perturbed QG model, for use as the C0.

Integrates the given (wrong) model to its own attractor, discarding a spin-up,
with the filter's step (RK4, dt 0.005), and saves p snapshots X for --c0_snaps:
C0 = c0_std_frac^2 * A^T A / (n - 1), A = X - mean(X).
Refuses to overwrite an existing output unless --overwrite is passed.

    python QG/models/make_c0_snaps.py <params.pt> <out.pt> [spinup_t.u.]
        [--snap_dir DIR] [--ic_snap NAME] [--init_tag TAG] [--overwrite]
"""
import argparse
import os
import re
import sys
import time

import numpy as np
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", ".."))
sys.path.insert(0, REPO)
from torchEnKF.nn_templates_QG import QGTwoLayerLearnable

ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
ap.add_argument("params", help="perturbed coefficient set, e.g. "
                               "QG/models/phillips_qg_perturbed_btu50_r3.pt")
ap.add_argument("out", help="snapshot matrix to write (unique per initialization)")
ap.add_argument("spinup", nargs="?", type=float, default=200.0,
                help="t.u. discarded before any snapshot is kept (default 200)")
ap.add_argument("--snap_dir", default="data/phillips_qg_U1_seed0_N48x96",
                help="truth run the initial condition is taken from")
ap.add_argument("--ic_snap", default="snap_000999.npz",
                help="snapshot in --snap_dir used as the IC (discarded in spin-up)")
ap.add_argument("--n_snap", type=int, default=801,
                help="snapshots kept (default 801, the truth training span)")
ap.add_argument("--init_tag", default=None,
                help="initialization label stored in the output; default: btu50_* "
                     "suffix of the params basename")
ap.add_argument("--overwrite", action="store_true",
                help="allow writing over an existing out file")
args = ap.parse_args()


def abspath(p):
    """Repo-relative unless already absolute, so jobs need no cd."""
    return p if os.path.isabs(p) else os.path.join(REPO, p)


PARAMS, OUT = abspath(args.params), abspath(args.out)
RUN = abspath(args.snap_dir)

if os.path.exists(OUT) and not args.overwrite:
    sys.exit(f"REFUSING to overwrite {OUT}\n"
             f"  It already holds a climatology -- probably another "
             f"initialization's. Pass a tagged --out (c0_snaps_btu50_r<i>.pt) "
             f"or --overwrite if replacing it is really the intent.")

INIT_TAG = args.init_tag
if INIT_TAG is None:
    m = re.search(r"btu50_(\w+)", os.path.basename(PARAMS))
    INIT_TAG = m.group(1) if m else os.path.basename(PARAMS)[:-3]

DT = 5e-3           # the filter's --ode_step
SPINUP = args.spinup
SNAP_DT = 0.5       # matches the truth run's snapshot spacing
N_SNAP = args.n_snap    # 801 matches the truth training span (rank <= 800)
CFL_MAX = 0.6
DTYPE = torch.float64

dev = "cuda" if torch.cuda.is_available() else "cpu"
P = torch.load(PARAMS, weights_only=False)
names = list(P["names"])
vals = {n: float(v) for n, v in P["values"].items()}
Ny, Nx = P["grid"]["Ny"], P["grid"]["Nx"]
Lx, Ly = P["grid"]["Lx"], P["grid"]["Ly"]
x_dim = 2 * Ny * Nx
print(f"device {dev}   grid {Ny}x{Nx}   x_dim {x_dim}")
print(f"init    {INIT_TAG}")
print(f"params  {PARAMS}")
print(f"out     {OUT}")
print(f"coefficients: {vals}")
if "realized_mae" in P:
    print(f"relative MAE vs truth {100*float(P['realized_mae']):.2f}%", flush=True)

f = QGTwoLayerLearnable(Ny=Ny, Nx=Nx, Lx=Lx, Ly=Ly, forcing="phillips",
                        device=dev, dtype=DTYPE, **vals)
dt_hyper = f.max_stable_dt()
print(f"hyperviscous dt limit {dt_hyper:.4e}   using dt = {DT} "
      f"({100*DT/dt_hyper:.0f}% of it)")
assert DT < dt_hyper, "dt exceeds the hyperviscous stability limit"

snap = np.load(os.path.join(RUN, args.ic_snap))
q0 = np.stack([snap["pv_1"], snap["pv_2"]]).reshape(-1)
x = torch.as_tensor(q0, dtype=DTYPE, device=dev)
print(f"IC: truth {args.ic_snap} at t = {float(snap['time']):.1f} "
      f"(discarded during spin-up)", flush=True)


def rk4(fn, u, dt):
    k1 = fn(0.0, u); k2 = fn(0.0, u + 0.5*dt*k1)
    k3 = fn(0.0, u + 0.5*dt*k2); k4 = fn(0.0, u + dt*k3)
    return u + dt*(k1 + 2*k2 + 2*k3 + k4)/6.0


def diag(u):
    q = u.reshape(1, 2, Ny, Nx)
    qh = torch.fft.rfft2(q, norm="forward")
    p1h, p2h = f.invert(qh[:, 0], qh[:, 1])
    ph = torch.stack((p1h, p2h), dim=1)
    uu = torch.fft.irfft2(-f.iKY*ph, s=(Ny, Nx), norm="forward")
    vv = torch.fft.irfft2(f.iKX*ph, s=(Ny, Nx), norm="forward")
    ke = float(0.5*(uu**2 + vv**2).mean())
    umax = float(torch.sqrt(uu**2 + vv**2).amax())
    return ke, umax*DT/min(Lx/Nx, Ly/Ny)


sub = int(round(SNAP_DT/DT))
n_spin = int(round(SPINUP/DT))
t0 = time.time()
print(f"\nspin-up {SPINUP:g} t.u. ({n_spin} steps), discarded", flush=True)
with torch.no_grad():
    for i in range(n_spin):
        x = rk4(f, x, DT)
        if (i+1) % max(1, n_spin//8) == 0:
            ke, cfl = diag(x)
            print(f"  t={(i+1)*DT:6.1f}  KE={ke:9.4f}  CFL={cfl:.3f}"
                  f"  [{(i+1)/(time.time()-t0):.0f} steps/s]", flush=True)
            assert np.isfinite(ke), "non-finite during spin-up"

print(f"\ncollecting {N_SNAP} snapshots at {SNAP_DT} t.u. "
      f"({N_SNAP*SNAP_DT:g} t.u.)", flush=True)
X = torch.empty(N_SNAP, x_dim, dtype=torch.float32)
kes = np.empty(N_SNAP)
with torch.no_grad():
    for k in range(N_SNAP):
        for _ in range(sub):
            x = rk4(f, x, DT)
        ke, cfl = diag(x)
        assert np.isfinite(ke), f"non-finite at snapshot {k}"
        assert cfl < CFL_MAX, f"CFL {cfl:.3f} at snapshot {k}"
        X[k] = x.to(torch.float32).cpu()
        kes[k] = ke
        if (k+1) % max(1, min(200, N_SNAP//4)) == 0:
            print(f"  snap {k+1:4d}/{N_SNAP}  t={SPINUP+(k+1)*SNAP_DT:7.1f}  "
                  f"KE={ke:9.4f}  CFL={cfl:.3f}", flush=True)

A = X - X.mean(dim=0, keepdim=True)
sd = A.pow(2).mean(dim=0).sqrt()
drift = (100*np.polyfit(np.arange(N_SNAP), kes, 1)[0]*N_SNAP/abs(kes.mean())
         if N_SNAP > 1 else float("nan"))
print(f"\nKE over the collected span: mean {kes.mean():.4f} "
      f"std {kes.std():.4f}  drift {drift:+.1f}%")
print(f"anomaly std: mean {float(sd.mean()):.4f} "
      f"min {float(sd.min()):.4f} max {float(sd.max()):.4f}")
if abs(drift) > 20:
    print("WARNING: KE still drifting -- the span may not be the attractor")

tmp = OUT + ".partial"
torch.save({"X": X, "ke": torch.as_tensor(kes),
            "params_file": PARAMS, "values": vals, "init_tag": INIT_TAG,
            "dt": DT, "spinup": SPINUP, "snap_dt": SNAP_DT, "n_snap": N_SNAP,
            "grid": dict(P["grid"]),
            "note": (f"Snapshot matrix (n, x_dim) of {os.path.basename(PARAMS)} on ITS "
                     "OWN attractor, for --c0_snaps. Integrated at the filter's "
                     "ode_step with RK4, spin-up discarded. Initialization "
                     f"'{INIT_TAG}' -- this matrix is valid ONLY for that "
                     "coefficient set.")}, tmp)
# atomic rename so an interrupted save cannot clobber an existing matrix
os.replace(tmp, OUT)
print(f"\nwrote {OUT}  X {tuple(X.shape)} "
      f"({X.numel()*4/1e6:.0f} MB)  in {(time.time()-t0)/60:.1f} min")

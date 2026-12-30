"""Serial (sequential) EnKF analysis in ``da_methods_QG.EnKF`` vs the joint update.

Exact agreement for y_dim == 1; close (O(1/N_ensem)) agreement for y_dim > 1.
var_inflation=None throughout, since the paths differ by construction under inflation.
"""
import math
import os
import sys

import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from torchEnKF import da_methods_QG as da, nn_templates_QG, noise

DEV = torch.device("cpu")
FAIL = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}{'   ' + detail if detail else ''}")
    if not cond:
        FAIL.append(name)


class Linear(torch.nn.Module):
    """dx/dt = A x -- a cheap, exactly integrable stand-in for the forecast model."""

    def __init__(self, x_dim, scale=0.05):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.A = torch.nn.Parameter(scale * torch.randn(x_dim, x_dim, generator=g))

    def forward(self, t, x):
        return x @ self.A.t()


def setup(x_dim=12, y_dim=4, N=64, n_obs=3, seed=0, obs_std=0.3):
    torch.manual_seed(seed)
    idx = torch.arange(0, y_dim, device=DEV) * (x_dim // max(y_dim, 1))
    obs_func = nn_templates_QG.Selection(x_dim, y_dim, idx).to(DEV)
    R = noise.AddGaussian(y_dim, torch.tensor(obs_std), "scalar").to(DEV)
    Q = noise.AddGaussian(x_dim, 0.05 * torch.ones(x_dim), "diag").to(DEV)
    init_C = noise.AddGaussian(x_dim, torch.tensor(0.5), "scalar").to(DEV)
    t_obs = 0.1 * torch.arange(1, n_obs + 1, device=DEV)
    y_obs = 0.4 * torch.randn(n_obs, y_dim, device=DEV)
    init_X = 0.5 * torch.randn(N, x_dim, device=DEV)
    return dict(ode_func=Linear(x_dim), obs_func=obs_func, t_obs=t_obs, y_obs=y_obs,
                N_ensem=N, init_m=torch.zeros(x_dim, device=DEV), init_C_param=init_C,
                model_Q_param=Q, noise_R_param=R, device=DEV, init_X=init_X,
                obs_indices=idx, x_dim=x_dim, y_dim=y_dim)


def run(s, serial, taper=None, var_inflation=None, seed=7, model_Q=True):
    torch.manual_seed(seed)                      # same perturbed-obs / Q draws both paths
    return da.EnKF(
        s["ode_func"], s["obs_func"], s["t_obs"], s["y_obs"], s["N_ensem"],
        s["init_m"], s["init_C_param"], s["model_Q_param"] if model_Q else None,
        s["noise_R_param"], s["device"], init_X=s["init_X"], ode_method="rk4",
        ode_options=dict(step_size=0.05), adjoint=False, save_filter_step={"mean"},
        t0=0., var_inflation=var_inflation, compute_likelihood=True, linear_obs=True,
        time_varying_obs=False, example="QG", obs_indices=s["obs_indices"],
        taper=taper, serial_analysis=serial)


print("\n=== 1. y_dim == 1: serial and joint are the same algebra ===")
s = setup(x_dim=10, y_dim=1, N=32, n_obs=3)
Xa, ra, lla = run(s, serial=False, model_Q=False)
Xb, rb, llb = run(s, serial=True, model_Q=False)
dX = (Xa - Xb).abs().max().item()
dm = (ra["mean"] - rb["mean"]).abs().max().item()
dll = (lla - llb).abs().max().item()
check("ensemble identical", dX < 1e-5, f"max|dX| = {dX:.3e}")
check("filter mean identical", dm < 1e-5, f"max|dmean| = {dm:.3e}")
check("log-likelihood identical", dll < 1e-4, f"|dLL| = {dll:.3e}")

print("\n=== 2. y_dim > 1: agreement improves as N_ensem grows (O(1/N)) ===")
prev = None
for N in (64, 256, 1024, 4096):
    s = setup(x_dim=12, y_dim=4, N=N, n_obs=2)
    Xa, ra, lla = run(s, serial=False, model_Q=False)
    Xb, rb, llb = run(s, serial=True, model_Q=False)
    rel = ((ra["mean"] - rb["mean"]).norm() / ra["mean"].norm()).item()
    print(f"      N_ensem {N:5d}   relative mean difference {rel:.4e}   "
          f"|dLL| {(lla - llb).abs().max().item():.3e}")
    prev = rel if prev is None else prev
    last = rel
check("difference shrinks with ensemble size", last < prev, f"{prev:.3e} -> {last:.3e}")
check("large-N agreement within 2%", last < 2e-2, f"relative {last:.3e}")

print("\n=== 3. localization: taper row is applied ===")
s = setup(x_dim=16, y_dim=4, N=256, n_obs=2)
tap = da.GaspariCohn2d(2.0, 4, 2, 2, DEV)          # 2 layers x 4 x 2 = 16 = x_dim
Xn, rn, _ = run(s, serial=True, taper=None)
Xt, rt, _ = run(s, serial=True, taper=tap)
check("tapered analysis differs from untapered",
      (rn["mean"] - rt["mean"]).abs().max().item() > 1e-6)
Xj, rj, _ = run(s, serial=False, taper=tap)
rel = ((rj["mean"] - rt["mean"]).norm() / rj["mean"].norm()).item()
check("tapered serial tracks tapered joint", rel < 0.10, f"relative {rel:.3e}")

print("\n=== 4. gradients flow through the serial analysis ===")
s = setup(x_dim=12, y_dim=4, N=32, n_obs=3)
_, _, ll = run(s, serial=True)
(-ll).mean().backward()
g = s["ode_func"].A.grad
check("ode_func receives a gradient", g is not None and torch.isfinite(g).all()
      and g.abs().max().item() > 0, f"max|grad| = {g.abs().max().item():.3e}")
gq = s["model_Q_param"].q.grad
check("model_Q receives a gradient", gq is not None and torch.isfinite(gq).all()
      and gq.abs().max().item() > 0, f"max|grad| = {gq.abs().max().item():.3e}")

print("\n=== 5. gradient agrees with finite differences ===")
s = setup(x_dim=8, y_dim=3, N=128, n_obs=2)
p = s["ode_func"].A
_, _, ll = run(s, serial=True, model_Q=False)
(-ll).mean().backward()
ga = p.grad.clone()
eps, i, j = 1e-3, 2, 3
with torch.no_grad():
    p[i, j] += eps
_, _, lp = run(s, serial=True, model_Q=False)
with torch.no_grad():
    p[i, j] -= 2 * eps
_, _, lm = run(s, serial=True, model_Q=False)
with torch.no_grad():
    p[i, j] += eps
fd = (-(lp - lm) / (2 * eps)).item()
rel = abs(fd - ga[i, j].item()) / max(abs(fd), 1e-12)
check("autograd vs central difference", rel < 5e-2,
      f"autograd {ga[i, j].item():.5f} vs FD {fd:.5f} (rel {rel:.2e})")

print("\n=== 6. guards ===")
s = setup(x_dim=10, y_dim=3, N=32, n_obs=2)
try:
    s2 = dict(s)
    s2["noise_R_param"] = noise.AddGaussian(3, torch.eye(3) * 0.3, "full").to(DEV)
    run(s2, serial=True)
    check("non-diagonal R rejected", False, "no error raised")
except ValueError as e:
    check("non-diagonal R rejected", "diagonal" in str(e).lower(), str(e)[:60] + "...")
try:
    da.EnKF(s["ode_func"], s["obs_func"], s["t_obs"], s["y_obs"], s["N_ensem"],
            s["init_m"], s["init_C_param"], None, s["noise_R_param"], DEV,
            init_X=s["init_X"], ode_options=dict(step_size=0.05), adjoint=False,
            linear_obs=True, example="QG", obs_indices=None, serial_analysis=True)
    check("missing obs_indices rejected", False, "no error raised")
except ValueError as e:
    check("missing obs_indices rejected", "obs_indices" in str(e), str(e)[:60] + "...")

print("\n=== 7. diagonal (non-scalar) R is accepted ===")
s = setup(x_dim=12, y_dim=4, N=256, n_obs=2)
s["noise_R_param"] = noise.AddGaussian(
    4, torch.tensor([0.2, 0.3, 0.4, 0.5]), "diag").to(DEV)
Xa, ra, lla = run(s, serial=False, model_Q=False)
Xb, rb, llb = run(s, serial=True, model_Q=False)
rel = ((ra["mean"] - rb["mean"]).norm() / ra["mean"].norm()).item()
check("per-component R matches joint path", rel < 5e-2, f"relative {rel:.3e}")

print("\n" + "=" * 62)
print(f"{'ALL CHECKS PASSED' if not FAIL else 'FAILURES: ' + ', '.join(FAIL)}")
print("=" * 62)
sys.exit(1 if FAIL else 0)

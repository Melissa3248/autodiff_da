"""Learned-gain 3DVar (QG_param_estim --method 3DVarK) against fixed-gain 3DVar.

With K_learned initialized to the fixed gain, both filters must give the same
analysis; also checks that the gradient reaches K and the loss is the innovation MSE.
"""
import os, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import numpy as np
import torch
import torch.nn as nn

from torchEnKF import da_methods_QG as new
from torchEnKF import nn_templates, noise

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
device = torch.device("cpu")

Ny, Nx, n_layers = 8, 6, 2
x_dim = n_layers * Ny * Nx               # 96
n_obs, p, RADIUS = 5, 12, 2.5


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(3)
        self.A = nn.Parameter(0.05 * torch.randn(x_dim, x_dim, generator=g))

    def forward(self, t, u):
        return torch.tanh(u @ self.A.t()) - 0.3 * u


ode_func = Toy()
rng = np.random.default_rng(7)
# column layout, as the cost probe uses: all layers at a random 40% of (y, x)
cols = rng.choice(Ny * Nx, size=int(0.4 * Ny * Nx), replace=False)
indices = np.sort(np.concatenate([cols + l * Ny * Nx for l in range(n_layers)]))
y_dim = len(indices)
H = torch.zeros(y_dim, x_dim)
H[torch.arange(y_dim), torch.as_tensor(indices)] = 1.0
obs_func = nn_templates.Linear(x_dim, y_dim, H=H)
obs_indices = torch.as_tensor(indices).long()

noise_R = noise.AddGaussian(y_dim, torch.tensor(0.2), param_type="scalar").double()
init_C = noise.AddGaussian(x_dim, torch.tensor(0.5), param_type="scalar").double()
init_m = torch.randn(x_dim)
t_obs = 0.25 * torch.arange(1, n_obs + 1, dtype=torch.float64)
loc = new.GaspariCohn2d(RADIUS, Ny, Nx, n_layers, device, dtype=torch.float64)

# --b_param factor: C = (L0 + B)(L0 + B)^T with B = 0 at init
L0 = 0.3 * torch.randn(x_dim, p)
Bz = torch.zeros(x_dim, p)

common = dict(ode_method="rk4", ode_options=dict(step_size=0.05), adjoint=False,
              save_filter_step={"mean"}, time_varying_obs=False, example="QG",
              obs_indices=obs_indices, localization_radius=RADIUS,
              localization_mode="taper", taper=loc)

fails = 0
# bs=() is skipped: fixed-gain _3DVar needs a batch dimension
for bs in ((1,), (3,)):
    y_obs = torch.randn(n_obs, *bs, y_dim)

    # K0 as the driver builds it
    tv = new._b_taper_view(loc, None, obs_indices, RADIUS, "taper", True,
                           who="test")
    _, K0 = new.HCH_TR_chol_K(obs_func, Bz, noise_R, (1,), loc, C0=None, L0=L0,
                              obs_indices=obs_indices, taper_view=tv)
    K = nn.Linear(y_dim, x_dim, bias=False)
    with torch.no_grad():
        K.weight.copy_(K0[0].t())

    torch.manual_seed(11)
    with torch.no_grad():
        Xa, ra, _ = new._3DVar(ode_func, obs_func, t_obs, y_obs, 1, init_m, init_C,
                               noise_R, device, B=Bz, L0=L0,
                               compute_likelihood=False, **common)
    torch.manual_seed(11)
    Xb, rb, llb = new._3DVar(ode_func, obs_func, t_obs, y_obs, 1, init_m, init_C,
                             noise_R, device, K_learned=K,
                             compute_likelihood=True, **common)
    dX = (Xa - Xb).abs().max().item()
    dM = (ra["mean"] - rb["mean"]).abs().max().item()
    ok = dX < 1e-10 and dM < 1e-10
    print(f"bs={bs!s:5s} 3DVarK(K=K0) vs 3DVar: max|dX| {dX:.2e}  "
          f"max|d mean| {dM:.2e}  {'OK' if ok else 'FAIL'}")
    fails += not ok

    # loss is -MSE of the forecast innovation, and its gradient reaches K
    (-llb).sum().backward()
    g = K.weight.grad
    ok = g is not None and torch.isfinite(g).all() and g.abs().max() > 0
    print(f"           grad reaches K: |grad|max "
          f"{0 if g is None else g.abs().max().item():.3e}  {'OK' if ok else 'FAIL'}")
    fails += not ok
    ok = bool((llb <= 0).all())
    print(f"           loss is -MSE (<= 0): {llb.detach().flatten().tolist()}  "
          f"{'OK' if ok else 'FAIL'}")
    fails += not ok

print("ALL PASS" if not fails else f"{fails} FAILURES")
sys.exit(1 if fails else 0)

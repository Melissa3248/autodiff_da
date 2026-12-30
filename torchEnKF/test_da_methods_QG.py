"""Toy-scale equivalence test: da_methods_QG fast path vs da_methods_hybrid dense path (CPU)."""
import os, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)

import numpy as np
import torch
import torch.nn as nn
import time
torch.set_num_threads(2)

from torchEnKF import da_methods_hybrid as ref
from torchEnKF import da_methods_QG as new
from torchEnKF import nn_templates, noise


# Independent reference Gaspari-Cohn taper (from the original QG demo), used to
# check da_methods_QG.GaspariCohn2d.
def _gaspari_cohn(z):
    z = z.clamp(min=0.0)
    zs = z.clamp(min=1e-12)          # keep 2/(3z) finite where it is masked out
    near = 1. - 5. / 3 * z**2 + 5. / 8 * z**3 + 1. / 2 * z**4 - 1. / 4 * z**5
    far = (4. - 5. * z + 5. / 3 * z**2 + 5. / 8 * z**3
           - 1. / 2 * z**4 + 1. / 12 * z**5 - 2. / (3 * zs))
    out = torch.where(z < 1, near, torch.where(z < 2, far, torch.zeros_like(z)))
    return out.clamp(min=0.0)


def gc2d_ref(loc_radius, Ny, Nx, n_layers, device, periodic_y=False):
    """(n_layers*Ny*Nx)^2 taper: grid distance, periodic in x (and y if asked)."""
    iy = torch.arange(Ny, device=device)
    ix = torch.arange(Nx, device=device)
    dy = (iy[:, None] - iy[None, :]).abs().float()
    if periodic_y:
        dy = torch.minimum(dy, Ny - dy)
    dx = (ix[:, None] - ix[None, :]).abs().float()
    dx = torch.minimum(dx, Nx - dx)
    dist = torch.sqrt(dy[:, None, :, None] ** 2 + dx[None, :, None, :] ** 2)
    taper = _gaspari_cohn(dist / loc_radius).reshape(Ny * Nx, Ny * Nx)
    if n_layers > 1:
        taper = taper.repeat(n_layers, n_layers)
    return taper


device = torch.device("cpu")
torch.set_default_dtype(torch.float64)   # tighten tolerances; both paths use same dtype

Ny, Nx, n_layers = 8, 6, 2
x_dim = n_layers * Ny * Nx               # 96
N_ensem = 7
n_obs = 4
RADIUS = 2.5

# ---------------------------------------------------------------- taper equality
# gc2d_ref uses float32 distances, so agreement is to float32 eps
for per_y in (False, True):
    T_ref = gc2d_ref(RADIUS, Ny, Nx, n_layers, device, periodic_y=per_y).double()
    T_new = new.GaspariCohn2d(RADIUS, Ny, Nx, n_layers, device, periodic_y=per_y,
                              dtype=torch.float64).dense()
    T_f32 = new.GaspariCohn2d(RADIUS, Ny, Nx, n_layers, device, periodic_y=per_y,
                              dtype=torch.float32).dense().double()
    print(f"taper periodic_y={per_y}:  max|ref - kernel(f64)| = "
          f"{(T_ref - T_new).abs().max().item():.3e}   "
          f"max|ref - kernel(f32)| = {(T_ref - T_f32).abs().max().item():.3e}   "
          f"symmetric={torch.allclose(T_new, T_new.T)}")
    assert torch.allclose(T_ref, T_new, atol=1e-6), "taper mismatch"
    assert torch.allclose(T_ref, T_f32, atol=1e-6), "taper mismatch (f32)"

# Use one float64 taper for both sides so the EnKF comparison is exact.
loc = new.GaspariCohn2d(RADIUS, Ny, Nx, n_layers, device, dtype=torch.float64)
taper_dense = loc.dense()

# ---------------------------------------------------------------- problem setup
class Toy(nn.Module):
    """Mildly nonlinear, well-behaved dynamics; deterministic."""
    def __init__(self, x_dim):
        super().__init__()
        g = torch.Generator().manual_seed(3)
        self.A = nn.Parameter(0.05 * torch.randn(x_dim, x_dim, generator=g).double(),
                              requires_grad=False)
    def forward(self, t, u):
        return torch.tanh(u @ self.A.t()) - 0.3 * u

ode_func = Toy(x_dim).to(device)

k = 2
sel = np.zeros((n_layers, Ny, Nx), dtype=bool)
sel[:, ::k, ::k] = True
indices = np.flatnonzero(sel.reshape(-1))
y_dim = len(indices)
H = torch.zeros(y_dim, x_dim, device=device, dtype=torch.float64)
H[torch.arange(y_dim), torch.as_tensor(indices)] = 1.0
obs_func = nn_templates.Linear(x_dim, y_dim, H=H).to(device)
obs_indices = torch.as_tensor(indices, device=device).long()
print(f"\nx_dim={x_dim}  y_dim={y_dim}  N_ensem={N_ensem}  n_obs={n_obs}")

noise_R = noise.AddGaussian(y_dim, torch.tensor(0.2, dtype=torch.float64),
                            param_type="scalar").to(device).double()
init_C = noise.AddGaussian(x_dim, torch.tensor(0.5, dtype=torch.float64),
                           param_type="scalar").to(device).double()
init_m = torch.randn(x_dim, dtype=torch.float64)
t_obs = 0.25 * torch.arange(1, n_obs + 1, dtype=torch.float64)
y_obs = torch.randn(n_obs, y_dim, dtype=torch.float64)
ode_options = dict(step_size=0.05)

common = dict(ode_method="rk4", ode_options=ode_options, adjoint=False,
              save_filter_step={"mean"}, var_inflation=1.05,
              time_varying_obs=False, example="QG", compute_likelihood=True)


def run(fn, **kw):
    torch.manual_seed(1234)
    _t = time.time()
    with torch.no_grad():
        out = fn(ode_func, obs_func, t_obs, y_obs, N_ensem, init_m, init_C,
                  None, noise_R, device, **common, **kw)
    print(f"      [{time.time()-_t:.2f}s]", flush=True)
    return out


def compare(label, a, b):
    dX = (a[0] - b[0]).abs().max().item()
    dM = (a[1]["mean"] - b[1]["mean"]).abs().max().item()
    dL = 0.0 if a[2] is None else (a[2] - b[2]).abs().max().item()
    scale = b[1]["mean"].abs().max().item()
    ok = dX < 1e-9 and dM < 1e-9 and dL < 1e-8
    print(f"  {label:<44s} dX={dX:.2e}  dmean={dM:.2e}  dloglik={dL:.2e}  "
          f"(|mean|max={scale:.2f})  {'OK' if ok else 'FAIL'}")
    assert ok, label


# ---------------------------------------------------------------- EnKF
print("\nEnKF  (reference = da_methods_hybrid, dense taper + dense H)")
base = run(ref.EnKF, taper=taper_dense)
compare("QG: GaspariCohn2d, cached rows",
        run(new.EnKF, taper=loc, obs_indices=obs_indices), base)
compare("QG: GaspariCohn2d, analysis_chunk=7",
        run(new.EnKF, taper=loc, obs_indices=obs_indices, analysis_chunk=7), base)
compare("QG: GaspariCohn2d, cached rows + chunk=13",
        run(new.EnKF, taper=loc, obs_indices=obs_indices, analysis_chunk=13), base)
compare("QG: GaspariCohn2d, no row cache, chunk=13",
        run(new.EnKF, taper=loc, obs_indices=obs_indices,
            analysis_chunk=13, cache_taper_rows=False), base)
compare("QG: GaspariCohn2d, no row cache, chunk=None",
        run(new.EnKF, taper=loc, obs_indices=obs_indices,
            cache_taper_rows=False), base)
compare("QG: legacy dense taper tensor",
        run(new.EnKF, taper=taper_dense, obs_indices=obs_indices), base)
compare("QG: precomputed taper_rows",
        run(new.EnKF, taper_rows=loc.rows(obs_indices), obs_indices=obs_indices), base)
compare("QG: fallback (no obs_indices) == original",
        run(new.EnKF, taper=taper_dense), base)

base_nt = run(ref.EnKF, taper=None)
compare("QG: no localization",
        run(new.EnKF, taper=None, obs_indices=obs_indices), base_nt)
compare("QG: no localization, chunk=5",
        run(new.EnKF, taper=None, obs_indices=obs_indices, analysis_chunk=5), base_nt)

# ---------------------------------------------------------------- ens3DVar
print("\nens3DVar  (low-rank B, alpha blend)")
g = torch.Generator().manual_seed(11)
B = 0.3 * torch.randn(x_dim, 5, generator=g, dtype=torch.float64)
e3_common = dict(ode_method="rk4", ode_options=ode_options, adjoint=False,
                 save_filter_step={"mean"}, var_inflation=1.05,
                 time_varying_obs=False, example="QG", compute_likelihood=True)


def run_e3(fn, **kw):
    torch.manual_seed(4321)
    with torch.no_grad():
        return fn(ode_func, obs_func, t_obs, y_obs, N_ensem, init_m, init_C,
                  None, noise_R, 0.4, device, B=B, **e3_common, **kw)


b3 = run_e3(ref.ens3DVar, taper=taper_dense)
compare("QG: GaspariCohn2d",
        run_e3(new.ens3DVar, taper=loc, obs_indices=obs_indices), b3)
compare("QG: GaspariCohn2d, analysis_chunk=9",
        run_e3(new.ens3DVar, taper=loc, obs_indices=obs_indices, analysis_chunk=9), b3)
compare("QG: GaspariCohn2d, no row cache, chunk=9",
        run_e3(new.ens3DVar, taper=loc, obs_indices=obs_indices,
               analysis_chunk=9, cache_taper_rows=False), b3)
compare("QG: fallback (no obs_indices)",
        run_e3(new.ens3DVar, taper=taper_dense), b3)

# ---------------------------------------------------------------- _3DVar
# The reference path needs a batch dimension and compute_likelihood=False;
# this isolates the gain computation, the only thing the fast path changes.
print("\n_3DVar  (precomputed gain, batched: bs=(1,))")
y_obs_b = y_obs.unsqueeze(1)                      # (n_obs, 1, y_dim)
tdv_common = dict(ode_method="rk4", ode_options=ode_options, adjoint=False,
                  save_filter_step={"mean"}, time_varying_obs=False,
                  example="QG", compute_likelihood=False)   # see note above


def run_tdv(fn, **kw):
    torch.manual_seed(999)
    with torch.no_grad():
        return fn(ode_func, obs_func, t_obs, y_obs_b, N_ensem, init_m, init_C,
                  noise_R, device, B=B, **tdv_common, **kw)


for lr, tp in ((None, None), (RADIUS, taper_dense)):
    bt = run_tdv(ref._3DVar, localization_radius=lr, taper=tp)
    compare(f"QG: localization_radius={lr}",
            run_tdv(new._3DVar, localization_radius=lr,
                    taper=loc if lr is not None else None,
                    obs_indices=obs_indices, localization_mode="taper"), bt)


# ---------------------------------------------------------------- localization_mode
print("\n_3DVar localization_mode  (support = GC sparsity structure, no weights)")
T_supp = loc.support().dense()
print(f"  support kernel values: {sorted(set(T_supp.reshape(-1).tolist()))}")
print(f"  nnz(support) == nnz(taper): {bool(((T_supp > 0) == (taper_dense > 0)).all())}")
print(f"  nnz fraction: reported {loc.nnz_fraction():.4f}   "
      f"measured {(taper_dense > 0).double().mean().item():.4f}")

# mode='taper' must reproduce the stock dense-taper result exactly
bt = run_tdv(ref._3DVar, localization_radius=RADIUS, taper=taper_dense)
compare("QG: mode='taper' == stock dense taper",
        run_tdv(new._3DVar, localization_radius=RADIUS, taper=loc,
                obs_indices=obs_indices, localization_mode="taper"), bt)

# mode='support' must equal the stock path fed the dense support mask; use a
# full-rank B (the toy B is rank 5, so masking it breaks PSD)
g2 = torch.Generator().manual_seed(23)
Bfull = 0.15 * torch.randn(x_dim, x_dim, generator=g2, dtype=torch.float64)
Bfull = Bfull + 1.2 * torch.eye(x_dim, dtype=torch.float64)


def run_tdv_B(fn, Bm, **kw):
    torch.manual_seed(999)
    with torch.no_grad():
        return fn(ode_func, obs_func, t_obs, y_obs_b, N_ensem, init_m, init_C,
                  noise_R, device, B=Bm, **tdv_common, **kw)


bs_ = run_tdv_B(ref._3DVar, Bfull, localization_radius=RADIUS, taper=T_supp)
compare("QG: mode='support' == stock w/ dense mask",
        run_tdv_B(new._3DVar, Bfull, localization_radius=RADIUS, taper=loc,
                  obs_indices=obs_indices, localization_mode="support"), bs_)
compare("QG: mode='support', analysis_chunk=11",
        run_tdv_B(new._3DVar, Bfull, localization_radius=RADIUS, taper=loc,
                  obs_indices=obs_indices, localization_mode="support",
                  analysis_chunk=11), bs_)

bn = run_tdv_B(ref._3DVar, Bfull, localization_radius=None, taper=None)
compare("QG: mode='none'",
        run_tdv_B(new._3DVar, Bfull, localization_radius=None, taper=None,
                  obs_indices=obs_indices, localization_mode="none"), bn)

# the three modes must actually differ
gm = {m: run_tdv_B(new._3DVar, Bfull, localization_radius=RADIUS, taper=loc,
                   obs_indices=obs_indices, localization_mode=m)[1]["mean"]
      for m in ("taper", "support", "none")}
print(f"  taper vs support  max|diff| {(gm['taper']-gm['support']).abs().max():.3e}")
print(f"  taper vs none     max|diff| {(gm['taper']-gm['none']).abs().max():.3e}")
assert (gm['taper']-gm['support']).abs().max() > 1e-6, "support == taper"
assert (gm['taper']-gm['none']).abs().max() > 1e-6, "taper == none"

# a rank-deficient B must fail loudly under support masking
try:
    run_tdv(new._3DVar, localization_radius=RADIUS, taper=loc,
            obs_indices=obs_indices, localization_mode="support")
    raise AssertionError("rank-5 B should have tripped the PSD guard")
except RuntimeError as e:
    assert "SUPPORT only" in str(e) and "LOW-RANK" in str(e)
    print("  rank-5 B under support masking: raises with the PSD explanation")
out = run_tdv(new._3DVar, localization_radius=RADIUS, taper=loc,
              obs_indices=obs_indices, localization_mode="support", psd_ridge=0.9)
print(f"  psd_ridge=0.9 makes it run (|mean|max {out[1]['mean'].abs().max():.3f}) "
      f"-- but that ridge is the size of the covariance itself")

# error paths
for kw, want in ((dict(localization_mode="support"), "needs obs_indices"),
                 (dict(localization_mode="bogus", obs_indices=obs_indices),
                  "unknown localization_mode")):
    try:
        run_tdv(new._3DVar, localization_radius=RADIUS, taper=loc, **kw)
        raise AssertionError(f"{kw} did not raise")
    except ValueError as e:
        assert want in str(e), str(e)
        print(f"  raises as expected: {str(e).splitlines()[0][:70]}")

# mode='taper' without obs_indices must still take the original dense path
compare("QG: mode='taper', no obs_indices (dense fallback)",
        run_tdv(new._3DVar, localization_radius=RADIUS, taper=taper_dense,
                localization_mode="taper"), bt)

# ---------------------------------------------------------------- ens3DVar B-term
print("\nens3DVar localization_mode (B term; default 'none' = stock)")
compare("QG: ens3DVar default unchanged",
        run_e3(new.ens3DVar, taper=loc, obs_indices=obs_indices), b3)
def run_e3B(fn, Bm, **kw):
    torch.manual_seed(4321)
    with torch.no_grad():
        return fn(ode_func, obs_func, t_obs, y_obs, N_ensem, init_m, init_C,
                  None, noise_R, 0.4, device, B=Bm, **e3_common, **kw)


# full-rank B, so support masking of the B term stays definite
h_n = run_e3B(new.ens3DVar, Bfull, taper=loc, obs_indices=obs_indices)[1]["mean"]
h_s = run_e3B(new.ens3DVar, Bfull, taper=loc, obs_indices=obs_indices,
              localization_radius=RADIUS, localization_mode="support")[1]["mean"]
h_t = run_e3B(new.ens3DVar, Bfull, taper=loc, obs_indices=obs_indices,
              localization_radius=RADIUS, localization_mode="taper")[1]["mean"]
print(f"  B-term none vs taper    max|diff| {(h_n-h_t).abs().max():.3e}")
print(f"  B-term none vs support  max|diff| {(h_n-h_s).abs().max():.3e}")
assert (h_n-h_s).abs().max() > 1e-6, "B-term localization had no effect"

print("\nall equivalence checks passed")

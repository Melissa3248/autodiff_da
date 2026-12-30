"""Time-varying observation networks on the da_methods_QG fast path (CPU, float64).

The per-step schedule (_ObsSchedule) is checked against the dense obs_func path:
  A/B  EnKF     fast schedule vs dense obs_func list, without and with localization
  C/D  3DVar    the same, including the per-step gain rebuild
  E    ens3DVar the same
  F    static equivalence: identical networks under time_varying_obs=True
       reproduce the single-array static path
  G    the schedule's guards fire (ragged, wrong length)
"""
import os, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)

import numpy as np
import torch
import torch.nn as nn
torch.set_num_threads(2)

from torchEnKF import da_methods_QG as new
from torchEnKF import nn_templates, nn_templates_QG, noise

device = torch.device("cpu")
torch.set_default_dtype(torch.float64)

Ny, Nx, n_layers = 8, 6, 2
x_dim = n_layers * Ny * Nx               # 96
n_loc = Ny * Nx                          # 48 grid locations
N_ensem = 7
n_obs = 5
RADIUS = 2.5
OBS_FRAC = 0.5

loc_gen = new.GaspariCohn2d(RADIUS, Ny, Nx, n_layers, device, dtype=torch.float64)
taper_dense = loc_gen.dense()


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


def column_network(rng):
    """The driver's --obs_layout column rule: all layers at random grid locations."""
    n_pick = int(round(OBS_FRAC * n_loc))
    sel = rng.choice(n_loc, size=n_pick, replace=False)
    return np.sort(np.concatenate([sel + L * n_loc for L in range(n_layers)]))


rng = np.random.default_rng(0)
sched = [column_network(rng) for _ in range(n_obs)]
y_dim = len(sched[0])
assert all(len(s) == y_dim for s in sched)

# every network observes both layers at its locations, and the networks move
for s in sched:
    lay0 = set(int(v) for v in s if v < n_loc)
    lay1 = set(int(v) - n_loc for v in s if v >= n_loc)
    assert lay0 == lay1, "column layout must observe all layers at each location"
assert any(not np.array_equal(sched[0], s) for s in sched[1:]), "networks do not move"
print(f"x_dim={x_dim}  y_dim={y_dim} ({100*y_dim/x_dim:.0f}% of state)  "
      f"n_obs={n_obs}  N_ensem={N_ensem}")
print(f"union over all {n_obs} steps: "
      f"{np.unique(np.concatenate(sched)).size} of {x_dim} components")


def dense_H(idx):
    H = torch.zeros(y_dim, x_dim, device=device, dtype=torch.float64)
    H[torch.arange(y_dim), torch.as_tensor(idx)] = 1.0
    return H


obs_dense = [nn_templates.Linear(x_dim, y_dim, H=dense_H(i)).to(device) for i in sched]
obs_sel = [nn_templates_QG.Selection(x_dim, y_dim, i).to(device) for i in sched]
idx_sched = [f.indices for f in obs_sel]

noise_R = noise.AddGaussian(y_dim, torch.tensor(0.2, dtype=torch.float64),
                            param_type="scalar").to(device).double()
init_C = noise.AddGaussian(x_dim, torch.tensor(0.5, dtype=torch.float64),
                           param_type="scalar").to(device).double()
init_m = torch.randn(x_dim, dtype=torch.float64)
t_obs = 0.25 * torch.arange(1, n_obs + 1, dtype=torch.float64)
# (n_obs, 1, y_dim): bs = (1,) as in the driver; HCH_TR_chol_K needs bs non-empty
y_obs = torch.randn(n_obs, 1, y_dim, dtype=torch.float64)
R_list = [noise_R] * n_obs

g = torch.Generator().manual_seed(11)
B_sq = (0.4 * torch.randn(x_dim, x_dim, generator=g, dtype=torch.float64)).to(device)

base = dict(ode_method="rk4", ode_options=dict(step_size=0.05), adjoint=False,
            save_filter_step={"mean"}, example="QG", compute_likelihood=True)

fails = []


def check(name, a, b, atol=1e-9):
    """Compare (mean, log-likelihood) from two runs."""
    dm = (a[1]["mean"] - b[1]["mean"]).abs().max().item()
    dl = (a[2] - b[2]).abs().max().item()
    ok = (dm <= atol) and (dl <= atol)
    print(f"  {'PASS' if ok else 'FAIL'}  {name:52s} "
          f"max|dmean| {dm:.3e}   max|dLL| {dl:.3e}")
    if not ok:
        fails.append(name)


def enkf(**kw):
    torch.manual_seed(1234)
    with torch.no_grad():
        return new.EnKF(ode_func, kw.pop("ofun"), t_obs, y_obs, N_ensem, init_m,
                        init_C, None, kw.pop("R"), device, var_inflation=1.05,
                        **base, **kw)


def tdvar(**kw):
    # 3DVar carries a single trajectory (N_ensem 1); its likelihood squeezes that axis
    torch.manual_seed(1234)
    with torch.no_grad():
        return new._3DVar(ode_func, kw.pop("ofun"), t_obs, y_obs, 1, init_m,
                          init_C, kw.pop("R"), device, B=kw.pop("B", B_sq),
                          **base, **kw)


def ens(**kw):
    torch.manual_seed(1234)
    with torch.no_grad():
        return new.ens3DVar(ode_func, kw.pop("ofun"), t_obs, y_obs, N_ensem, init_m,
                            init_C, None, kw.pop("R"), torch.tensor(0.5), device,
                            B=B_sq, var_inflation=1.05, **base, **kw)


print("\nA/B. EnKF -- fast per-step schedule vs dense obs_func[j].H")
check("EnKF, no localization",
      enkf(ofun=obs_sel, R=R_list, time_varying_obs=True, obs_indices=idx_sched),
      enkf(ofun=obs_dense, R=R_list, time_varying_obs=True, obs_indices=None))
check("EnKF, Gaspari-Cohn taper",
      enkf(ofun=obs_sel, R=R_list, time_varying_obs=True, obs_indices=idx_sched,
           taper=loc_gen),
      enkf(ofun=obs_dense, R=R_list, time_varying_obs=True, obs_indices=None,
           taper=taper_dense))

print("\nC/D. 3DVar -- includes the per-step gain rebuild")
check("3DVar, no localization",
      tdvar(ofun=obs_sel, R=R_list, time_varying_obs=True, obs_indices=idx_sched),
      tdvar(ofun=obs_dense, R=R_list, time_varying_obs=True, obs_indices=None))
check("3DVar, Gaspari-Cohn taper",
      tdvar(ofun=obs_sel, R=R_list, time_varying_obs=True, obs_indices=idx_sched,
            taper=loc_gen, localization_radius=RADIUS, localization_mode="taper"),
      tdvar(ofun=obs_dense, R=R_list, time_varying_obs=True, obs_indices=None,
            taper=taper_dense, localization_radius=RADIUS,
            localization_mode="taper"))

print("\nE. ens3DVar")
check("ens3DVar, no localization",
      ens(ofun=obs_sel, R=R_list, time_varying_obs=True, obs_indices=idx_sched),
      ens(ofun=obs_dense, R=R_list, time_varying_obs=True, obs_indices=None))

print("\nF. static equivalence -- a schedule of IDENTICAL networks must reproduce")
print("   the single-array static path exactly (guards against a silent regression")
print("   in the overwhelmingly common fixed-network case)")
same = [sched[0]] * n_obs
same_sel = [nn_templates_QG.Selection(x_dim, y_dim, sched[0]).to(device)] * n_obs
same_idx = [f.indices for f in same_sel]
check("EnKF, repeated network == static",
      enkf(ofun=same_sel, R=R_list, time_varying_obs=True, obs_indices=same_idx,
           taper=loc_gen),
      enkf(ofun=obs_sel[0], R=noise_R, time_varying_obs=False,
           obs_indices=idx_sched[0], taper=loc_gen),
      atol=0.0)
# Not atol=0 for 3DVar: the moving path applies the gain via cholesky_solve
# instead of building K, so agreement is to float64 eps, not bitwise.
check("3DVar, repeated network == static",
      tdvar(ofun=same_sel, R=R_list, time_varying_obs=True, obs_indices=same_idx,
            taper=loc_gen, localization_radius=RADIUS, localization_mode="taper"),
      tdvar(ofun=obs_sel[0], R=noise_R, time_varying_obs=False,
            obs_indices=idx_sched[0], taper=loc_gen, localization_radius=RADIUS,
            localization_mode="taper"),
      atol=1e-12)

print("\nI. the fast gain routes agree -- every shortcut in _GainOp is supposed")
print("   to be an exact reassociation, so all of them must land on the SAME")
print("   answer as the dense obs_func[j].H reference")
ref_noloc = tdvar(ofun=obs_dense, R=R_list, time_varying_obs=True, obs_indices=None)
ref_taper = tdvar(ofun=obs_dense, R=R_list, time_varying_obs=True, obs_indices=None,
                  taper=taper_dense, localization_radius=RADIUS,
                  localization_mode="taper")
# Woodbury needs a low-rank factor and no dense C0 (as with --b_param factor:
# B = 0, factor as L0, C0 = None); otherwise it falls back to full Cholesky.
L0_low = torch.randn(x_dim, 12, generator=torch.Generator().manual_seed(9)).double() / 8
B_zero = torch.zeros(x_dim, 12).double()
low = dict(B=B_zero, L0=L0_low)
check("3DVar, Woodbury == full Cholesky",
      tdvar(ofun=obs_sel, R=R_list, time_varying_obs=True, obs_indices=idx_sched,
            tv_woodbury=True, **low),
      tdvar(ofun=obs_sel, R=R_list, time_varying_obs=True, obs_indices=idx_sched,
            tv_woodbury=False, **low))
check("3DVar, Woodbury == dense reference",
      tdvar(ofun=obs_sel, R=R_list, time_varying_obs=True, obs_indices=idx_sched,
            tv_woodbury=True, **low),
      tdvar(ofun=obs_dense, R=R_list, time_varying_obs=True, obs_indices=None,
            **low))
check("3DVar, factored apply == dense reference",
      tdvar(ofun=obs_sel, R=R_list, time_varying_obs=True, obs_indices=idx_sched),
      ref_noloc)
check("3DVar, Woodbury off == dense reference",
      tdvar(ofun=obs_sel, R=R_list, time_varying_obs=True, obs_indices=idx_sched,
            tv_woodbury=False),
      ref_noloc)
check("3DVar, cached localized C == dense reference",
      tdvar(ofun=obs_sel, R=R_list, time_varying_obs=True, obs_indices=idx_sched,
            taper=loc_gen, localization_radius=RADIUS, localization_mode="taper",
            tv_cache_localized_C=True),
      ref_taper)
check("3DVar, cached localized C == uncached",
      tdvar(ofun=obs_sel, R=R_list, time_varying_obs=True, obs_indices=idx_sched,
            taper=loc_gen, localization_radius=RADIUS, localization_mode="taper",
            tv_cache_localized_C=True),
      tdvar(ofun=obs_sel, R=R_list, time_varying_obs=True, obs_indices=idx_sched,
            taper=loc_gen, localization_radius=RADIUS, localization_mode="taper"))
# check which route each configuration actually took
C0_d = (B_sq @ B_sq.t()).clone()
i0 = new._as_index(idx_sched[0], device)
tv_probe = new._TaperRows(i0, taper=loc_gen)
for label, B_p, kw, want in [
        ("low-rank L0, no localization", B_zero, dict(L0=L0_low), "woodbury"),
        ("low-rank L0, woodbury off",    B_zero, dict(L0=L0_low, woodbury=False), "factored"),
        ("low-rank L0, under a taper",   B_zero, dict(L0=L0_low, taper_view=tv_probe), "dense"),
        ("dense C0 kills the factor",    B_zero, dict(L0=L0_low, C0=C0_d), "dense"),
        ("square B, no localization",    B_sq,   dict(), "factored"),
        ("square B, under a taper",      B_sq,   dict(taper_view=tv_probe), "dense")]:
    got = new.gain_op(None, B_p, noise_R, (1,), obs_indices=i0, **kw).mode
    ok = (got == want)
    print(f"  {'PASS' if ok else 'FAIL'}  route: {label:26s} -> {got:9s}"
          f"  expected {want}")
    if not ok:
        fails.append(f"route: {label}")

print("\nJ. the C_loc guards fire")
for name, kw in [
        ("C_loc without localization",
         dict(ofun=obs_sel, R=R_list, time_varying_obs=True,
              obs_indices=idx_sched, tv_cache_localized_C=True)),
        ("C_loc without obs_indices",
         dict(ofun=obs_dense, R=R_list, time_varying_obs=True, obs_indices=None,
              taper=taper_dense, localization_radius=RADIUS,
              localization_mode="taper", tv_cache_localized_C=True))]:
    try:
        tdvar(**kw)
    except ValueError as e:
        print(f"  PASS  {name:52s} raised: {str(e).splitlines()[0][:60]}...")
    else:
        print(f"  FAIL  {name:52s} did NOT raise")
        fails.append(name)


print("\nG. the schedule's guards fire")
for name, bad in [("wrong length", idx_sched[:-1]),
                  ("ragged y_dim", idx_sched[:-1] + [idx_sched[-1][:-2]])]:
    try:
        enkf(ofun=obs_sel, R=R_list, time_varying_obs=True, obs_indices=bad)
    except ValueError as e:
        print(f"  PASS  {name:52s} raised: {str(e).splitlines()[0][:60]}...")
    else:
        print(f"  FAIL  {name:52s} did NOT raise")
        fails.append(name)

print("\nH. a moving network is NOT the same as a frozen one")
mov = enkf(ofun=obs_sel, R=R_list, time_varying_obs=True, obs_indices=idx_sched,
           taper=loc_gen)
frz = enkf(ofun=obs_sel[0], R=noise_R, time_varying_obs=False,
           obs_indices=idx_sched[0], taper=loc_gen)
d = (mov[1]["mean"] - frz[1]["mean"]).abs().max().item()
print(f"  {'PASS' if d > 1e-3 else 'FAIL'}  moving vs frozen differ"
      f"{'':29s} max|dmean| {d:.3e}")
if d <= 1e-3:
    fails.append("moving vs frozen")

print("\nK. GRADIENTS agree across the routes")
print("   The filter is differentiated end to end -- B/L0 and the forecast")
print("   coefficients are learned THROUGH the assimilation -- so a route that")
print("   matched in value but not in derivative would train to a different")
print("   answer while passing every check above.")


def grad_wrt_L0(**kw):
    """d/dL0 of a scalar built from both outputs the filter is trained on."""
    torch.manual_seed(1234)
    L0 = (torch.randn(x_dim, 12,
                      generator=torch.Generator().manual_seed(5)).double() / 8
          ).requires_grad_()
    _, res, ll = new._3DVar(ode_func, kw.pop("ofun"), t_obs, y_obs, 1, init_m,
                            init_C, kw.pop("R"), device,
                            B=torch.zeros(x_dim, 12, dtype=torch.float64),
                            L0=L0, **base, **kw)
    (-ll.sum() + res["mean"].pow(2).sum()).backward()
    return L0.grad


ref_g = grad_wrt_L0(ofun=obs_dense, R=R_list, time_varying_obs=True,
                    obs_indices=None)
ref_gt = grad_wrt_L0(ofun=obs_dense, R=R_list, time_varying_obs=True,
                     obs_indices=None, taper=taper_dense,
                     localization_radius=RADIUS, localization_mode="taper")
for name, ref, kw in [
        ("Woodbury", ref_g,
         dict(ofun=obs_sel, R=R_list, time_varying_obs=True,
              obs_indices=idx_sched)),
        ("full Cholesky", ref_g,
         dict(ofun=obs_sel, R=R_list, time_varying_obs=True,
              obs_indices=idx_sched, tv_woodbury=False)),
        ("taper", ref_gt,
         dict(ofun=obs_sel, R=R_list, time_varying_obs=True,
              obs_indices=idx_sched, taper=loc_gen,
              localization_radius=RADIUS, localization_mode="taper")),
        ("taper + cached C_loc", ref_gt,
         dict(ofun=obs_sel, R=R_list, time_varying_obs=True,
              obs_indices=idx_sched, taper=loc_gen,
              localization_radius=RADIUS, localization_mode="taper",
              tv_cache_localized_C=True))]:
    rel = ((grad_wrt_L0(**kw) - ref).abs().max()
           / ref.abs().max().clamp(min=1e-30)).item()
    ok = rel < 1e-10
    print(f"  {'PASS' if ok else 'FAIL'}  dL/dL0, {name:34s} rel {rel:.3e}")
    if not ok:
        fails.append(f"gradient: {name}")

print("\n" + ("ALL PASS" if not fails else f"FAILURES: {fails}"))
sys.exit(1 if fails else 0)

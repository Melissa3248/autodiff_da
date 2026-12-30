"""Memory-efficient EnKF / 3DVar for the two-layer QG problem.

When ``obs_indices`` is given, H is a row selection (``H[i, :] = e_{idx[i]}``),
so only the observed rows of the tapered covariance are formed::

    HC     = taper[idx, :] * ( 1/(N-1) X_ct[:, idx]^T @ X_ct )   # (y_dim, x_dim)
    HCH^T  = HC[:, idx]

and the (x_dim, x_dim) covariance is never materialised. ``GaspariCohn2d``
stores the taper as an (Ny, Nx) displacement kernel. Without ``obs_indices``
the dense code path is used.

With ``time_varying_obs=True``, ``obs_indices`` may be a sequence of index
arrays, one per observation time, all of the same length (see
:class:`_ObsSchedule`). Under a moving H the 3DVar gain is applied rather than
formed (:class:`_GainOp`, :func:`gain_op`).

``_3DVar`` takes ``localization_mode`` in {"support", "taper", "none"}. Note a
0/1 support indicator is not a positive-definite function, so ``support * C``
can be indefinite; the Cholesky is guarded.
"""

import torch
import math
from torchEnKF import misc
from torchdiffeq import odeint_adjoint
from torchdiffeq import odeint
from torch.nn.functional import normalize
import sys

from tqdm import tqdm
import time


# Forecast model with the true QG structure and caller-supplied coefficients.


def load_qg_params(path):
    """Physical coefficients from a QG/models/*.pt file, as a plain dict.

    These files store physical values, not a ``state_dict`` of latents.
    """
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(blob, dict) and "values" in blob:
        return {str(k): float(v) for k, v in blob["values"].items()}
    if isinstance(blob, dict) and "names" in blob and "theta" in blob:
        return {str(n): float(v)
                for n, v in zip(blob["names"], torch.as_tensor(blob["theta"]).reshape(-1))}
    raise ValueError(
        f"{path} is not a QG parameter file: expected a dict with 'values', or "
        f"with 'names' and 'theta'; got keys "
        f"{sorted(blob) if isinstance(blob, dict) else type(blob).__name__}")


def qg_ode_func(params=None, *, Ny, Nx, Lx=46.0, Ly=68.0, forcing="phillips",
                learn=(), transforms=None, device="cpu", dtype=torch.float32,
                dt=None, verbose=True, **overrides):
    """Build the true-structure QG vector field with caller-supplied coefficients.

    ``params``: None, a path to a .pt file, a dict, or a 1-D tensor ordered by
    ``param_names``; ``**overrides`` take precedence. ``learn``: coefficient
    names to make trainable (or "all"). If ``dt`` is given it is checked
    against the hyperviscous stability limit. Returns a ``QGTwoLayerLearnable``
    callable as ``f(t, x)`` with x of shape (*batch, 2 * Ny * Nx).
    """
    from torchEnKF.nn_templates_QG import QGTwoLayerLearnable

    if params is None:
        vals, source = {}, "class defaults"
    elif isinstance(params, str):
        vals, source = load_qg_params(params), params
    elif isinstance(params, dict):
        vals, source = {str(k): float(v) for k, v in params.items()}, "dict"
    else:
        t = torch.as_tensor(params, dtype=torch.float64).reshape(-1)
        probe = QGTwoLayerLearnable(Ny=Ny, Nx=Nx, forcing=forcing)
        if t.numel() != len(probe.param_names):
            raise ValueError(
                f"got {t.numel()} values for forcing={forcing!r}, which has "
                f"{len(probe.param_names)} coefficients {probe.param_names}. "
                f"Pass a dict if you mean only some of them.")
        vals = {n: float(v) for n, v in zip(probe.param_names, t)}
        source = "tensor, in param_names order"

    if overrides:
        vals = {**vals, **{str(k): float(v) for k, v in overrides.items()}}
        source += f" + overrides({', '.join(sorted(overrides))})"

    # Unsupplied coefficients fall back to class defaults (nu's is the fine-grid value).
    probe_names = QGTwoLayerLearnable(Ny=Ny, Nx=Nx, forcing=forcing).param_names
    missing = [n for n in probe_names if n not in vals]
    if missing and verbose:
        print(f"[qg_ode_func] NOT SUPPLIED, using class defaults: {missing}"
              + ("   <-- nu's default 4e-6 is the fine-grid value"
                 if "nu" in missing else ""))

    f = QGTwoLayerLearnable(Ny=Ny, Nx=Nx, Lx=Lx, Ly=Ly, forcing=forcing,
                            learn=learn, transforms=transforms,
                            device=device, dtype=dtype, **vals).to(device)

    unknown = set(vals) - set(f.param_names)
    if unknown:                      # the constructor would have raised, but say why
        raise ValueError(
            f"coefficients {sorted(unknown)} are not valid for forcing={forcing!r}; "
            f"it has {f.param_names}")

    f.param_source = source
    f.param_values = f.physical_parameters()

    if dt is not None:
        lim = f.max_stable_dt()
        if dt >= lim:
            raise ValueError(
                f"dt = {dt:g} is at or above the hyperviscous stability limit "
                f"{lim:.4g} for nu = {f.param_values['nu']:.4g}. RK4 will "
                f"diverge; this shows up as a blown-up filter, not as a step "
                f"error. Lower dt or lower nu.")

    if verbose:
        print(f"[qg_ode_func] {forcing} on {Ny}x{Nx}, x_dim = {f.x_dim}, "
              f"params from {source}")
        for n in f.param_names:
            v = f.param_values[n]
            print(f"    {n:>10} = {v:.6g}" if isinstance(v, float)
                  else f"    {n:>10} = {v}")
        free = [n for n, _ in f.named_parameters() if _.requires_grad]
        print(f"    learnable: {free if free else 'none (fixed forecast model)'}")
        if dt is not None:
            print(f"    dt = {dt:g} vs hyperviscous limit {f.max_stable_dt():.4g}")

    return f


def construct_Gaspari_Cohn(loc_radius, x_dim, device):
    def G(z):
        if z >= 0 and z < 1:
            return 1. - 5./3*z**2 + 5./8*z**3 + 1./2*z**4 - 1./4*z**5
        elif z >= 1 and z < 2:
            return 4. - 5.*z + 5./3*z**2 + 5./8*z**3 - 1./2*z**4 + 1./12*z**5 - 2./(3*z)
        else:
            return 0
    taper = torch.zeros(x_dim, x_dim, device=device)
    for i in range(x_dim):
        for j in range(x_dim):
            dist = min(abs(i-j), x_dim - abs(i-j))
            taper[i, j] = G(dist/loc_radius)
    return taper


# --------------------------------------------------------------------------- #
#  2-D Gaspari-Cohn localization, stored as a displacement kernel              #
# --------------------------------------------------------------------------- #

def gaspari_cohn(z):
    """Gaspari-Cohn correlation function, vectorized over a tensor of z = d/c."""
    z = z.clamp(min=0.0)
    zs = z.clamp(min=1e-12)          # keep 2/(3z) finite where it is masked out
    near = 1. - 5. / 3 * z**2 + 5. / 8 * z**3 + 1. / 2 * z**4 - 1. / 4 * z**5
    far = (4. - 5. * z + 5. / 3 * z**2 + 5. / 8 * z**3
           - 1. / 2 * z**4 + 1. / 12 * z**5 - 2. / (3 * zs))
    out = torch.where(z < 1, near, torch.where(z < 2, far, torch.zeros_like(z)))
    return out.clamp(min=0.0)


def construct_Gaspari_Cohn_2d(loc_radius, Ny, Nx, n_layers, device,
                              periodic_y=False):
    """Dense (x_dim, x_dim) 2-D Gaspari-Cohn taper (for small grids / testing)."""
    return GaspariCohn2d(loc_radius, Ny, Nx, n_layers, device,
                         periodic_y=periodic_y).dense()


class GaspariCohn2d:
    """Gaspari-Cohn taper for ``n_layers`` stacked (Ny, Nx) fields, stored as an
    (Ny, Nx) displacement kernel: taper[p, q] = G(sqrt(dy^2 + dx^2) / loc_radius),
    periodic in x (optionally in y), independent of layer. Flat layout is
    (n_layers, Ny, Nx).reshape(-1). ``rows``/``block`` expand sub-blocks without
    allocating at (x_dim, x_dim).
    """

    def __init__(self, loc_radius, Ny, Nx, n_layers, device,
                 periodic_y=False, dtype=torch.float32):
        self.loc_radius = float(loc_radius)
        self.Ny, self.Nx, self.n_layers = int(Ny), int(Nx), int(n_layers)
        self.h_dim = self.Ny * self.Nx
        self.x_dim = self.n_layers * self.h_dim
        self.periodic_y = bool(periodic_y)
        self.device = device
        self.dtype = dtype

        # kernel[a, b] = G(sqrt(a^2 + b^2)/r); minimum-image folding is done at lookup
        a = torch.arange(self.Ny, device=device, dtype=dtype)
        b = torch.arange(self.Nx, device=device, dtype=dtype)
        dist = torch.sqrt(a[:, None] ** 2 + b[None, :] ** 2)
        self.kernel = gaspari_cohn(dist / self.loc_radius).to(dtype)   # (Ny, Nx)
        self.kernel_flat = self.kernel.reshape(-1)
        self.is_support = False          # True on the object returned by .support()

    def support(self, dtype=None):
        """A copy whose kernel is the 0/1 indicator of this taper's support.

        Not a positive-definite function, so ``support * C`` can be indefinite.
        """
        out = GaspariCohn2d.__new__(GaspariCohn2d)
        out.__dict__.update(self.__dict__)
        out.dtype = dtype or self.dtype
        out.kernel = (self.kernel > 0).to(out.dtype)
        out.kernel_flat = out.kernel.reshape(-1)
        out.is_support = True
        return out

    def nnz_fraction(self):
        """Fraction of (x_dim, x_dim) entries this taper leaves nonzero."""
        iy = torch.arange(self.Ny, device=self.device)
        dy = (iy[:, None] - iy[None, :]).abs()
        if self.periodic_y:
            dy = torch.minimum(dy, self.Ny - dy)
        ix = torch.arange(self.Nx, device=self.device)
        dx = (ix[:, None] - ix[None, :]).abs()
        dx = torch.minimum(dx, self.Nx - dx)
        # count over the (Ny, Ny) x (Nx, Nx) separation pairs without expanding
        hit = (self.kernel > 0)                                    # (Ny, Nx)
        cy = torch.bincount(dy.reshape(-1), minlength=self.Ny).to(torch.float64)
        cx = torch.bincount(dx.reshape(-1), minlength=self.Nx).to(torch.float64)
        nnz = (cy[:, None] * cx[None, :] * hit.to(torch.float64)).sum()
        return float(nnz / (self.h_dim ** 2))

    def block(self, row_idx, col_idx):
        """``taper[row_idx][:, col_idx]``, shape (len(row_idx), len(col_idx))."""
        row_idx = torch.as_tensor(row_idx, device=self.device).long()
        col_idx = torch.as_tensor(col_idx, device=self.device).long()

        # position within the 2-D field; the layer index drops out
        iy = torch.div(row_idx % self.h_dim, self.Nx, rounding_mode='floor').int()
        ix = (row_idx % self.Nx).int()
        jy = torch.div(col_idx % self.h_dim, self.Nx, rounding_mode='floor').int()
        jx = (col_idx % self.Nx).int()

        dy = (iy[:, None] - jy[None, :]).abs()
        if self.periodic_y:
            dy = torch.minimum(dy, self.Ny - dy)
        dx = (ix[:, None] - jx[None, :]).abs()
        dx = torch.minimum(dx, self.Nx - dx)                  # zonally periodic

        flat = (dy * self.Nx + dx).long()
        return torch.take(self.kernel_flat, flat)

    def rows(self, row_idx, max_elems=8_000_000):
        """``taper[row_idx, :]`` as a dense (len(row_idx), x_dim) tensor, built in column chunks."""
        row_idx = torch.as_tensor(row_idx, device=self.device).long()
        m = row_idx.numel()
        out = torch.empty(m, self.x_dim, device=self.device, dtype=self.dtype)
        chunk = max(1, int(max_elems // max(m, 1)))
        for c0 in range(0, self.x_dim, chunk):
            c1 = min(c0 + chunk, self.x_dim)
            cols = torch.arange(c0, c1, device=self.device)
            out[:, c0:c1] = self.block(row_idx, cols)
        return out

    def dense(self):
        """The full (x_dim, x_dim) taper.  Only for small grids / testing."""
        return self.rows(torch.arange(self.x_dim, device=self.device))


class _TaperRows:
    """Supplies ``taper[obs_indices, cols]`` from a GaspariCohn2d, a dense
    taper, or None. With ``cache`` the observed rows are expanded once to
    (y_dim, x_dim); otherwise blocks are regenerated per chunk.
    """

    def __init__(self, obs_indices, taper=None, taper_rows=None, cache=True):
        self.obs = obs_indices
        self.rows = taper_rows
        self.gen = taper if isinstance(taper, GaspariCohn2d) else None
        if self.rows is None and torch.is_tensor(taper):
            self.rows = taper.index_select(0, obs_indices)      # dense taper
        if self.rows is None and self.gen is not None and cache:
            self.rows = self.gen.rows(obs_indices)
        self.is_none = (self.rows is None) and (self.gen is None)
        # True when the values are a 0/1 support mask rather than taper weights
        self.is_support = bool(getattr(taper, "is_support", False))
        self._obs_blk = None                    # cached taper[obs, obs]

    def cols(self, c0, c1):
        """taper[obs, c0:c1], or None if there is no localization."""
        if self.is_none:
            return None
        if self.rows is not None:
            return self.rows[:, c0:c1]                          # view, no copy
        return self.gen.block(self.obs, torch.arange(c0, c1, device=self.obs.device))

    def row(self, i):
        """taper[obs_indices[i], :], shape (x_dim,), or None if no localization."""
        if self.is_none:
            return None
        if self.rows is not None:
            return self.rows[i]                                 # view, no copy
        return self.gen.rows(self.obs[i:i + 1]).reshape(-1)

    def obs_block(self):
        """taper[obs, obs], or None if there is no localization."""
        if self.is_none:
            return None
        if self._obs_blk is None:
            self._obs_blk = (self.rows.index_select(-1, self.obs)
                             if self.rows is not None
                             else self.gen.block(self.obs, self.obs))
        return self._obs_blk


def _mul(A, B):
    """``A * B``, in place when autograd is not recording (A is a fresh temporary)."""
    if torch.is_grad_enabled() and (A.requires_grad
                                    or (torch.is_tensor(B) and B.requires_grad)):
        return A * B
    return A.mul_(B)


def _as_index(obs_indices, device):
    if obs_indices is None:
        return None
    return torch.as_tensor(obs_indices, device=device).long().reshape(-1)


def _diag_R_var(noise_R_param, y_dim):
    """(y_dim,) observation-error variances, without forming (y_dim, y_dim).

    Serial assimilation is exact only for diagonal R, so other types raise.
    """
    pt = getattr(noise_R_param, "param_type", None)
    shaped = getattr(noise_R_param, "q_shape", None) is not None
    if pt not in ("scalar", "diag") or shaped:
        raise ValueError(
            "serial_analysis=True requires a diagonal observation covariance R, "
            f"but noise_R_param.param_type is {pt!r}"
            + (" with q_shape set" if shaped else "")
            + ". Use param_type 'scalar' or 'diag'; 'tril'/'full' (and the "
              "q_shape variant) carry correlated observation errors, for which "
              "processing observations one at a time is not equivalent to the "
              "joint analysis.")
    # post_process returns the standard deviation; R's diagonal is its square.
    sd = noise_R_param.post_process(noise_R_param.q, pt)
    return (sd ** 2).reshape(-1).expand(y_dim)


def _add_ridge(M, ridge):
    """M + ridge * mean(diag M) * I, an opt-in shift to restore definiteness."""
    if not ridge:
        return M
    n = M.shape[-1]
    scale = M.diagonal(dim1=-2, dim2=-1).mean(-1)
    eye = torch.eye(n, device=M.device, dtype=M.dtype)
    return M + (ridge * scale)[..., None, None] * eye


def _cholesky_explained(M, where, views=()):
    """torch.linalg.cholesky, with a diagnostic when support-only localization is on."""
    try:
        return torch.linalg.cholesky(M)
    except Exception as exc:
        support = any(v is not None and getattr(v, "is_support", False) for v in views)
        raise RuntimeError(
            f"Cholesky of HCH^T + R failed while {where}"
            + (".\nA covariance here was localized by SUPPORT only. A 0/1 indicator "
               "is not a positive-definite function, so masking a covariance with it "
               "can leave HCH^T indefinite; R = sigma^2 I only shifts the spectrum up "
               "by sigma^2, which may not be enough. Use localization_mode='taper' to "
               "apply the Gaspari-Cohn weights instead -- those are positive definite, "
               "so the product stays PSD by the Schur product theorem.\n"
               "How bad this is depends on the conditioning of the covariance being "
               "masked. A full-rank, well-conditioned B survives masking with room to "
               "spare; a LOW-RANK B does not -- masking a rank-deficient B B^T "
               "typically needs a ridge of order the mean diagonal itself, which "
               "defeats the purpose. Check the spectrum before reaching for psd_ridge."
               if support else
               ".\nCheck that the covariance factor and R are positive definite.")
            + f"\noriginal error: {exc}") from exc


def _b_taper_view(taper, taper_rows, obs_indices, localization_radius,
                  localization_mode, cache_taper_rows, who="3DVar"):
    """Localization view for a 3DVar background covariance B B^T.

    ``localization_mode``: "support" (0/1 GC support mask), "taper" (GC
    weights) or "none". Returns None when nothing should be applied.
    """
    if localization_radius is None or localization_mode in (None, "none"):
        return None
    if localization_mode not in ("support", "taper"):
        raise ValueError(f"{who}: unknown localization_mode {localization_mode!r}; "
                         "expected 'support', 'taper', or 'none'")
    if obs_indices is None:
        # no selection H: the dense path applies `taper` itself
        if localization_mode == "taper":
            return None
        raise ValueError(
            f"{who}: localization_mode='support' needs obs_indices. Masking B B^T "
            "without a row-selection H would require forming the mask at "
            "(x_dim, x_dim), which is what this module exists to avoid. Pass "
            "obs_indices, or pass the dense support mask as `taper` with "
            "localization_mode='taper'.")
    if localization_mode == "support":
        if taper_rows is not None:
            src = (taper_rows > 0).to(taper_rows.dtype)
            v = _TaperRows(obs_indices, taper_rows=src, cache=True)
            v.is_support = True
            return v
        if not isinstance(taper, GaspariCohn2d):
            raise ValueError(
                f"{who}: localization_mode='support' needs `taper` to be a "
                "GaspariCohn2d (so its support can be taken without building the "
                f"dense matrix); got {type(taper).__name__}.")
        return _TaperRows(obs_indices, taper=taper.support(), cache=cache_taper_rows)
    return _TaperRows(obs_indices, taper=taper, taper_rows=taper_rows,
                      cache=cache_taper_rows)                       # "taper"


class _ObsSchedule:
    """Observed state indices at step j and the matching taper view.

    Static network: ``at(j)`` returns the same objects every step. Time-varying:
    a sequence of n_obs index arrays (all the same length); the taper view is
    rebuilt per step.
    """

    def __init__(self, obs_indices, device, n_obs, time_varying, make_view):
        self._make_view = make_view
        self._steps = None
        self._cache = (None, None, None)          # (j, indices, view)
        if obs_indices is None:
            self.idx, self.view = None, make_view(None)
            return
        if not time_varying:
            self.idx = _as_index(obs_indices, device)
            self.view = make_view(self.idx)
            return
        steps = [_as_index(s, device) for s in obs_indices]
        if len(steps) != n_obs:
            raise ValueError(
                f"time_varying_obs=True with {len(steps)} observation networks but "
                f"{n_obs} observation times. Pass exactly one index array per "
                f"observation time -- and when the filter runs on a WINDOW, slice "
                f"the schedule with the same [start:end] applied to t_obs and y_obs.")
        sizes = {int(s.numel()) for s in steps}
        if len(sizes) != 1:
            raise ValueError(
                f"every observation network must select the same NUMBER of state "
                f"components, because y_obs is a dense (n_obs, *bs, y_dim) tensor; "
                f"got sizes {sorted(sizes)}. Vary WHICH components, not how many.")
        self._steps = steps
        self.idx, self.view = steps[0], None

    @property
    def numel(self):
        return None if self.idx is None else int(self.idx.numel())

    def at(self, j):
        """``(indices, taper_view)`` for observation time j."""
        if self._steps is None:
            return self.idx, self.view
        if self._cache[0] != j:
            idx = self._steps[j]
            self._cache = (j, idx, self._make_view(idx))
        return self._cache[1], self._cache[2]


def power_iter(A, n_iter=1):
    device = A.device
    u_shape = A[...,0:1].shape  # (*bs, N_ensem, 1)
    v_shape = A[...,0:1,:].shape  # (*bs, 1, y_dim)
    u = normalize(A.new_empty(u_shape).normal_(0, 1), dim=-2)  # (*bs, N_ensem, 1)
    v = normalize(A.new_empty(v_shape).normal_(0, 1), dim=-1)  # (*bs, 1, y_dim)
    for i in range(n_iter):
        v = normalize(A.transpose(-1, -2) @ u, dim=-2) # (*bs, y_dim, 1)
        u = normalize(A @ v, dim=-2) # (*bs, N_ensem, 1)
        sigma = u.transpose(-1, -2) @ A @ v
        # A = A / sigma
        v = v.transpose(-1,-2) # (*bs, 1, y_dim)
    return sigma

def inv_logdet(v, Y_ct, R, R_inv, logdet_R):
    # (Y Y^T + R)^{-1} v and log det(Y Y^T + R), batched.
    # Y_ct: (*bs, N_ensem, y_dim), R: (y_dim, y_dim), v: (*bs, bs2, y_dim)
    # out (invv): (*bs, bs2, y_dim)
    device = Y_ct.device
    N_ensem = Y_ct.shape[-2]
    y_dim = Y_ct.shape[-1]
    if N_ensem >= y_dim:
        YYT_R = Y_ct.transpose(-1, -2) @ Y_ct + R
        YYT_R_chol = torch.linalg.cholesky(YYT_R)
        logdet = 2 * YYT_R_chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)
        invv = torch.cholesky_solve(v.transpose(-1,-2), YYT_R_chol).transpose(-1,-2)
    else:
        YTRinv = Y_ct @ R_inv  # (*bs, N_ensem, y_dim)
        YTRinvv = YTRinv @ v.transpose(-1, -2)  # (*bs, N_ensem, bs2)
        I_YTRinvY = torch.eye(N_ensem, device=device) + YTRinv @ Y_ct.transpose(-1, -2)  # (*bs, N_ensem, N_ensem)
        sc = power_iter(I_YTRinvY,n_iter=1)
        I_YTRinvY_sc = I_YTRinvY/sc
        I_YTRinvY_chol_sc = torch.linalg.cholesky(I_YTRinvY_sc)  # (*bs, N_ensem, N_ensem)
        I_YTRinvY_inv_YTRinvv = 1/sc * torch.cholesky_solve(YTRinvv, I_YTRinvY_chol_sc)   # (*bs, N_ensem, bs2)
        invv = v @ R_inv - I_YTRinvY_inv_YTRinvv.transpose(-1,-2) @ YTRinv  # (*bs, bs2, y_dim)
        logdet = y_dim * torch.log(sc).squeeze(-1).squeeze(-1) + 2 * I_YTRinvY_chol_sc.diagonal(dim1=-2, dim2=-1).log().sum(-1) + logdet_R
    return invv, logdet  # (*bs, bs2, y_dim), (*bs)

def EnKF(ode_func, obs_func, t_obs, y_obs, N_ensem, init_m, init_C_param, model_Q_param, noise_R_param, device,
                    init_X=None, ode_method='rk4', ode_options=None, adjoint=True, adjoint_method='rk4', adjoint_options=None, save_filter_step={'mean'},
                    smooth_lag=0, t0=0., var_inflation=None, localization_radius=None, compute_likelihood=True, linear_obs=True, time_varying_obs=False,
                    save_first=False, tqdm=None, taper = None, example = "L96",
                    obs_indices=None, analysis_chunk=None, taper_rows=None, cache_taper_rows=True,
                    serial_analysis=False, **ode_kwargs):
    """
    EnKF with stochastic perturbation.

    Key args:
        ode_func: vector field f(t, x) (torch.nn.Module).
        obs_func: observation model h(x) = Hx; a list per step if time_varying_obs.
        t_obs: (n_obs,) increasing observation times (t0 not included).
        y_obs: (n_obs, *bs, y_dim) observations.
        N_ensem: number of particles.
        init_m: (x_dim,) initial mean; init_C_param: initial covariance.
        model_Q_param, noise_R_param: model / observation error covariances.

    Optional args:
        init_X: (*bs, N_ensem, x_dim) initial ensemble.
        ode_method, ode_options, adjoint, adjoint_method, adjoint_options: torchdiffeq settings.
        save_filter_step: subset of {'mean', 'particles'} to save.
        t0: initial time.
        var_inflation, localization_radius: see paper.
        compute_likelihood: accumulate the data log-likelihood.
        linear_obs: obs_func is nn_templates.Linear (y = Hx + noise).
        time_varying_obs: obs_func / noise_R_param are lists indexed by step.
        save_first: also save the initial ensemble.
        tqdm: pass tqdm for a progress bar.

    Memory-efficiency args:
        obs_indices (tensor): flat state indices selected by H, shape (y_dim,). Enables the
                    selection path (no (x_dim, x_dim) arrays). With time_varying_obs, a
                    sequence of n_obs equal-length index arrays.
        taper: dense (x_dim, x_dim) tensor or a GaspariCohn2d.
        taper_rows (tensor): optional precomputed taper[obs_indices, :], (y_dim, x_dim).
        cache_taper_rows (bool): keep taper[obs_indices, :] resident (default).
        analysis_chunk (int): column block width for HC and the update.
        serial_analysis (bool): assimilate observations one at a time (needs obs_indices
                    and diagonal R). Lower filtering memory, but higher memory under
                    autograd and much slower.

    Returns:
        X (tensor): Tensor of shape (*bs, N_ensem, x_dim). Final ensemble.
        res (dict):
            If save_filter_step contains 'mean', then res['mean'] will be tensor of shape (n_obs, *bs, x_dim)
            If save_filter_step contains 'particles', then res['particles'] will be tensor of shape (n_obs, *bs, N_ensem, x_dim)
        log_likelihood (tensor): Log likelihood estimate # (*bs)
    """

    ode_integrator = odeint_adjoint if adjoint else odeint

    x_dim = init_m.shape[0]
    y_dim = y_obs.shape[-1]
    n_obs = y_obs.shape[0]
    bs = y_obs.shape[1:-1]

    if ode_options is None:
        if n_obs > 0:
            step_size = (t_obs[1:] - t_obs[:-1]).min()  # minimum obs interval; better to pass step_size explicitly
            ode_options = dict(step_size=step_size)

    log_likelihood = torch.zeros(bs, device=device) if compute_likelihood else None  # (*bs),  tensor(0.) if no batch dimension

    if init_X is not None:
        X = init_X.detach()
    else:
        X = init_C_param(init_m.expand(*bs, N_ensem, x_dim))
        if example == "GLV":
            X = torch.abs(X)

    with torch.no_grad():
        res = {}
        if 'particles' in save_filter_step:
            res['particles'] = torch.empty(n_obs + 1, *bs, N_ensem, x_dim, dtype=init_m.dtype, device=device)
            res['particles'][0] = X
        if 'mean' in save_filter_step:
            X_m = X.mean(dim=-2)
            res['mean'] = torch.empty(n_obs + 1, *bs, x_dim, dtype=init_m.dtype, device=device)
            res['mean'][0] = X_m.detach()

    # selection-H setup (no-op unless obs_indices is given)
    fast = linear_obs and (obs_indices is not None)
    obs_sched = None
    if fast:
        obs_sched = _ObsSchedule(
            obs_indices, device, n_obs, time_varying_obs,
            lambda idx: _TaperRows(idx, taper=taper, taper_rows=taper_rows,
                                   cache=cache_taper_rows))
        if obs_sched.numel != y_dim:
            raise ValueError(f"obs_indices has {obs_sched.numel} entries but y_dim is {y_dim}")
        obs_indices, taper_view = obs_sched.at(0)
        chunk = x_dim if analysis_chunk is None else int(analysis_chunk)

    serial = bool(serial_analysis)
    if serial:
        if not fast:
            raise ValueError(
                "serial_analysis=True needs the selection path: pass obs_indices "
                "(and keep linear_obs=True). Processing observations one at a time "
                "requires knowing which state component each one reads, which is "
                "exactly what obs_indices encodes; a general H does not have that.")
        # Python ints avoid a device sync per indexed observation
        r_var = _diag_R_var(noise_R_param if not time_varying_obs else noise_R_param[0],
                            y_dim)
        obs_pos = None if time_varying_obs else obs_indices.tolist()

    noise_R_fixed = None if time_varying_obs else noise_R_param.full()

    step_size = ode_options['step_size']

    t_cur = t0

    pbar = tqdm(range(n_obs), desc="Running EnKF", leave=False) if tqdm is not None else range(n_obs)
    for j in pbar:

        ################ Forecast step ##################
        n_intermediate_j = round(((t_obs[j] - t_cur) / step_size).item())
        if adjoint:
            X = ode_integrator(ode_func, X, torch.linspace(t_cur, t_obs[j], n_intermediate_j + 1, device=device), method=ode_method, adjoint_method=adjoint_method, adjoint_options=adjoint_options, **ode_kwargs)[-1]
        else:
            X = ode_integrator(ode_func, X, torch.linspace(t_cur, t_obs[j], n_intermediate_j + 1, device=device), method=ode_method,  **ode_kwargs)[-1]
        t_cur = t_obs[j]

        if example == "L96":
            X = torch.clip(X, min=-20, max=20) # stabilizes assimilation with sparse observations


        if model_Q_param is not None:
            X = model_Q_param(X)
            if example == "GLV":
                X = torch.abs(X)

        X_m = X.mean(dim=-2).unsqueeze(-2)  # (*bs, 1, x_dim)
        X_ct = X - X_m

        if var_inflation is not None:
            X = var_inflation * (X - X_m) + X_m


        ################ Analysis step ##################
        obs_func_j = obs_func[j] if time_varying_obs else obs_func
        noise_R_param_j = noise_R_param[j] if time_varying_obs else noise_R_param
        if fast:
            obs_indices, taper_view = obs_sched.at(j)
            if serial and time_varying_obs:
                obs_pos = obs_indices.tolist()
        y_obs_j = y_obs[j].unsqueeze(-2)  # (*bs, 1, y_dim)
        # Noise perturbation of observed data (key in stochastic EnKF)
        obs_perturb = noise_R_param_j(y_obs_j.expand(*bs, N_ensem, y_dim))
        if example == "GLV":
            obs_perturb= torch.abs(obs_perturb)
        noise_R = noise_R_fixed if noise_R_fixed is not None else noise_R_param_j.full()

        if serial:
            # Serial analysis: diagonal R, so p(x | y) propto p(x) prod_i p(y_i | x).
            # Anomalies are recomputed from the current X after each scalar update.
            r_var_j = (r_var if not time_varying_obs
                       else _diag_R_var(noise_R_param_j, y_dim))
            for i in range(y_dim):
                hx = X[..., obs_pos[i]]                              # (*bs, N_ensem)
                hx_m = hx.mean(-1, keepdim=True)                     # (*bs, 1)
                hx_ct = hx - hx_m
                # scalar HCH^T; taper[p_i, p_i] == 1, so localization does not enter
                hph = (hx_ct * hx_ct).sum(-1) / (N_ensem - 1)        # (*bs)
                denom = hph + r_var_j[i]                             # (*bs)

                if compute_likelihood:
                    # chain rule: log p(y_i | y_1..y_{i-1})
                    innov_m = y_obs_j[..., 0, i] - hx_m.squeeze(-1)  # (*bs)
                    log_likelihood = log_likelihood - 0.5 * (
                        math.log(2 * math.pi) + torch.log(denom)
                        + innov_m * innov_m / denom)

                # cross-covariance C H^T = 1/(N-1) sum_n X_ct[n] * hx_ct[n]
                X_ct_i = X - X.mean(dim=-2, keepdim=True)            # (*bs, N_ensem, x_dim)
                PH = (X_ct_i * hx_ct.unsqueeze(-1)).sum(-2) / (N_ensem - 1)  # (*bs, x_dim)
                t_row = taper_view.row(i)
                if t_row is not None:
                    PH = PH * t_row
                K = PH / denom.unsqueeze(-1)                         # (*bs, x_dim)

                innov = obs_perturb[..., i] - hx                     # (*bs, N_ensem)
                X = X + innov.unsqueeze(-1) * K.unsqueeze(-2)        # (*bs, N_ensem, x_dim)
                del hx, hx_ct, hph, denom, X_ct_i, PH, K, innov
        elif fast:
            # H is a row selection: H @ M = M[obs], M @ H^T = M[:, obs]
            S = X_ct.index_select(-1, obs_indices)                    # (*bs, N_ensem, y_dim)
            HX = X.index_select(-1, obs_indices)                      # (*bs, N_ensem, y_dim)
            HX_m = HX.mean(-2, keepdim=True)

            # HCH^T = taper[obs, obs] * ( 1/(N-1) X_ct[:, obs]^T X_ct[:, obs] )
            HCH_T = _mul(S.transpose(-1, -2) @ S, 1. / (N_ensem - 1))  # (*bs, y_dim, y_dim)
            taper_obs = taper_view.obs_block()
            if taper_obs is not None:
                HCH_T = _mul(HCH_T, taper_obs)

            HCH_TR_chol = torch.linalg.cholesky(HCH_T + noise_R)      # (*bs, y_dim, y_dim), lower-tril

            if compute_likelihood:
                d = torch.distributions.MultivariateNormal(HX_m.squeeze(-2), scale_tril=HCH_TR_chol, validate_args=False)
                log_likelihood += d.log_prob(y_obs_j.squeeze(-2))     # (*bs)

            # pre = (obs_perturb - HX) @ (HCH^T + R)^{-1}, without forming the inverse
            V = (obs_perturb - HX).transpose(-1, -2)                   # (*bs, y_dim, N_ensem)
            pre = torch.cholesky_solve(V, HCH_TR_chol).transpose(-1, -2)  # (*bs, N_ensem, y_dim)

            # X += pre @ HC, HC = taper[obs, :] * (1/(N-1) X_ct[:, obs]^T X_ct), in column blocks
            update = []
            for c0 in range(0, x_dim, chunk):
                c1 = min(c0 + chunk, x_dim)
                HC_b = _mul(S.transpose(-1, -2) @ X_ct[..., c0:c1], 1. / (N_ensem - 1))
                t_b = taper_view.cols(c0, c1)
                if t_b is not None:
                    HC_b = _mul(HC_b, t_b)
                update.append(pre @ HC_b)                              # (*bs, N_ensem, c1-c0)
                del HC_b, t_b
            X = X + (update[0] if len(update) == 1 else torch.cat(update, dim=-1))
            del update, S, pre, V
        elif linear_obs: #and localization_radius is not None:
            H = obs_func_j.H  # (y_dim, x_dim)

            C_uu = 1 / (N_ensem - 1) * X_ct.transpose(-1,-2) @ X_ct  # (*bs, x_dim, x_dim)

            if not(taper is None):
                C_uu = taper * C_uu
            HX = X @ H.transpose(-1, -2) # (*bs, N_ensem, y_dim)
            HX_m = HX.mean(-2, keepdim = True)
            HC = H @ C_uu # (*bs, y_dim, x_dim)
            HCH_T = HC @ H.transpose(-1, -2) # (*bs, y_dim, y_dim)

            HCH_TR_chol = torch.linalg.cholesky(HCH_T + noise_R ) # (*bs, y_dim, y_dim), lower-tril

            if compute_likelihood:
                d = torch.distributions.MultivariateNormal(HX_m.squeeze(-2), scale_tril=HCH_TR_chol) # (*bs, y_dim) and (*bs, y_dim, y_dim)
                log_likelihood += d.log_prob(y_obs_j.squeeze(-2)) # (*bs)
            pre = (obs_perturb - HX) @ torch.cholesky_inverse(HCH_TR_chol) # (*bs, N_ensem, y_dim)
            X = X + pre @ HC # (*bs, N_ensem, x_dim)
        else:
            # implements the SMW identity
            noise_R_inv = noise_R_param.inv()
            logdet_noise_R = noise_R_param.logdet()
            HX = obs_func_j(X)  # (*bs, N_ensem, y_dim)
            HX_m = HX.mean(dim=-2).unsqueeze(-2)  # (*bs, 1, y_dim)
            HX_ct = HX - HX_m
            C_ww_sqrt = 1/math.sqrt(N_ensem-1) * HX_ct  # (*bs, N_ensem, y_dim)
            v1 = obs_perturb - HX  # (*bs, N_ensem, y_dim)
            v2 = y_obs_j - HX_m  # (*bs, 1, y_dim)
            v = torch.cat((v1, v2), dim=-2)  # (*bs, N_ensem+1, y_dim)
            C_ww_R_invv, C_ww_R_logdet = inv_logdet(v, C_ww_sqrt, noise_R, noise_R_inv, logdet_noise_R)  # (*bs, N_ensem+1, y_dim), (*bs)
            pre = C_ww_R_invv[..., :N_ensem, :]  # (*bs, N_ensem, y_dim)  # (*bs, N_ensem, y_dim)
            if compute_likelihood:
                part1 = -1 / 2 * (y_dim * math.log(2 * math.pi) + C_ww_R_logdet)  # (1,)
                part2 = -1 / 2 * C_ww_R_invv[..., N_ensem:, :] @ (y_obs_j - HX_m).transpose(-1, -2)  # (*bs, 1, 1,)
                log_likelihood += (part1 + part2.squeeze(-1).squeeze(-1))  # (*bs)
            X = X + 1 / math.sqrt(N_ensem - 1) * (pre @ C_ww_sqrt.transpose(-1, -2)) @ X_ct  # (*bs, N_ensem, x_dim)
        with torch.no_grad():
            if 'particles' in save_filter_step:
                res['particles'][j+1] = X
            if 'mean' in save_filter_step:
                X_m = X.mean(dim=-2)
                res['mean'][j+1] = X_m.detach()
    with torch.no_grad():
        if not save_first:
            for key in res.keys():
                res[key] = res[key][1:]
    return X, res, log_likelihood


def _require_C0(B, C0, who, L0=None):
    """Require C0 or L0 when B is (x_dim, p) with p < x_dim (B B^T is rank-deficient).

    With L0 the background is C = (L0 + B)(L0 + B)^T; its cross terms are linear
    in B, so the gradient w.r.t. B is nonzero at B = 0 (unlike C0 + B B^T).
    """
    if B is None or C0 is not None or L0 is not None:
        return
    x_dim, p = B.shape[0], B.shape[-1]
    if p < x_dim:
        raise ValueError(
            f"{who}: B is ({x_dim}, {p}) with p < x_dim, so B B^T has rank at "
            f"most {p} of {x_dim} and the analysis increment cannot leave that "
            f"subspace. Pass C0 -- an (x_dim, x_dim) background covariance -- so "
            f"the background is C = C0 + B B^T. Only a square B (p = x_dim) may "
            f"omit it.")


def _HC_and_HCH(obs_func, G, taper=None, C0=None, obs_indices=None,
                taper_view=None, analysis_chunk=None, C_loc=None, factored=False):
    """``(HC, HCH^T, G_obs)`` for the background C = G G^T (+ C0), before R.

    ``G`` is the folded factor (L0 + B). ``C_loc``: precomputed localized dense
    background, so HC is a row gather. ``factored``: return (None, None, G[obs])
    when no localization or C0 is present. ``G_obs`` is None unless it is an
    exact factor of the observed block.
    """
    localized = taper_view is not None and not taper_view.is_none
    if obs_indices is not None:
        # H is a row selection: H @ M = M[obs_indices], M @ H^T = M[:, obs_indices].
        x_dim = G.shape[0]
        G_obs = G.index_select(0, obs_indices)                 # (y_dim, r)  == H @ G
        if C_loc is not None:
            HC = C_loc.index_select(0, obs_indices)            # rows only, no gemm
            HCH_T = HC.index_select(-1, obs_indices)
            return HC, (HCH_T + HCH_T.transpose(-1, -2)) / 2, None
        C0_rows = None if C0 is None else C0.index_select(0, obs_indices)
        if factored and not localized and C0_rows is None:
            return None, None, G_obs
        chunk = x_dim if analysis_chunk is None else int(analysis_chunk)
        blocks = []
        for c0 in range(0, x_dim, chunk):
            c1 = min(c0 + chunk, x_dim)
            blk = G_obs @ G[c0:c1].t()                         # (y_dim, c1-c0)
            if C0_rows is not None:
                blk = blk + C0_rows[:, c0:c1]
            if localized:
                blk = _mul(blk, taper_view.cols(c0, c1))
            blocks.append(blk)
        HC = blocks[0] if len(blocks) == 1 else torch.cat(blocks, dim=-1)
        del blocks
        HCH_T = HC.index_select(-1, obs_indices)               # (y_dim, y_dim)
        # enforce symmetry (masked block is only symmetric up to rounding)
        HCH_T = (HCH_T + HCH_T.transpose(-1, -2)) / 2
        return HC, HCH_T, (None if (localized or C0_rows is not None) else G_obs)
    if taper is None:
        H = obs_func.H
        HB = H @ G                                             # (y_dim, r)
        HC = HB @ G.t()                                        # (y_dim, x_dim)
        HCH_T = HB @ HB.transpose(-1, -2)                      # (y_dim, y_dim)
        if C0 is not None:
            HC0 = H @ C0
            HC = HC + HC0
            HCH_T = HCH_T + HC0 @ H.t()
        return HC, HCH_T, None
    H = obs_func.H
    C = G @ G.t()
    if C0 is not None:
        C = C + C0
    C = taper * C
    HC = H @ C
    return HC, HC @ H.transpose(-1, -2), None


class _GainOp:
    r"""The 3DVar analysis map ``innov -> innov @ K``, without forming K.

        innov @ K = cholesky_solve(innov^T, chol(HCH^T + R))^T HC

    Factored mode (no taper, no C0): HC = G_obs G^T is applied as two skinny
    products. Woodbury mode (additionally R = s I):
        (G_o G_o^T + s I)^{-1} = (I - G_o (s I_r + G_o^T G_o)^{-1} G_o^T) / s
    with logdet from the matrix determinant lemma.
    """

    def __init__(self, chol=None, HC=None, G_obs=None, Gt=None, wood=None,
                 y_dim=None):
        self.chol = chol        # (y_dim, y_dim) tril of HCH^T + R, or None
        self.HC = HC            # dense (y_dim, x_dim), or None when factored
        self.G_obs = G_obs      # (y_dim, r) == H @ (L0 + B)
        self.Gt = Gt            # (r, x_dim) == (L0 + B)^T, only when factored
        self.wood = wood        # (S_chol, sigma2, logdet) under Woodbury
        self.y_dim = int(y_dim)

    @property
    def mode(self):
        """Which route was taken: "woodbury", "factored" or "dense"."""
        if self.wood is not None:
            return "woodbury"
        return "factored" if self.HC is None else "dense"

    def _solve(self, V):
        """``(HCH^T + R)^{-1} V`` for V of shape ``(*bs, y_dim, k)``."""
        if self.wood is None:
            return torch.cholesky_solve(V, self.chol)
        S_chol, s, _ = self.wood
        Go = self.G_obs
        W = torch.cholesky_solve(Go.transpose(-1, -2) @ V, S_chol)   # (*bs, r, k)
        return (V - Go @ W) / s

    def apply(self, innov):
        """``innov @ K`` for innov of shape ``(*bs, N_ensem, y_dim)``."""
        z = self._solve(innov.transpose(-1, -2)).transpose(-1, -2)   # (*bs, N, y_dim)
        if self.HC is not None:
            return z @ self.HC
        return (z @ self.G_obs) @ self.Gt

    def log_prob(self, d):
        """``log N(d; 0, HCH^T + R)`` for d of shape ``(*bs, y_dim)``."""
        if self.wood is None:
            return torch.distributions.MultivariateNormal(
                torch.zeros(self.y_dim, device=d.device, dtype=d.dtype),
                scale_tril=self.chol).log_prob(d)
        quad = (d * self._solve(d.unsqueeze(-1)).squeeze(-1)).sum(-1)
        return -0.5 * (quad + self.wood[2] + self.y_dim * math.log(2 * math.pi))


def gain_op(obs_func, B, noise_R_param, bs, taper=None, C0=None,
            obs_indices=None, taper_view=None, analysis_chunk=None,
            psd_ridge=0.0, L0=None, C_loc=None, woodbury=True):
    """The 3DVar gain as a :class:`_GainOp`, for time-varying H.

    Same arguments and result as :func:`HCH_TR_chol_K`, but K is never formed.
    ``bs`` is unused (the operator broadcasts).
    """
    _require_C0(B, C0, "gain_op", L0=L0)
    G = B if L0 is None else B + L0     # C = (L0 + B)(L0 + B)^T, folded once
    HC, HCH_T, G_obs = _HC_and_HCH(obs_func, G, taper=taper, C0=C0,
                                   obs_indices=obs_indices, taper_view=taper_view,
                                   analysis_chunk=analysis_chunk, C_loc=C_loc,
                                   factored=True)
    y_dim = HCH_T.shape[-1] if HCH_T is not None else G_obs.shape[-2]

    # Woodbury requires exactly sigma^2 I + rank-r update with r < y_dim
    if (woodbury and G_obs is not None and HC is None
            and getattr(noise_R_param, "param_type", None) == "scalar"
            and getattr(noise_R_param, "q_shape", None) is None
            and not psd_ridge
            and G_obs.shape[-1] < G_obs.shape[-2]):
        r = G_obs.shape[-1]
        s = noise_R_param.q_true() ** 2                        # sigma^2, a scalar
        S = (s * torch.eye(r, device=G_obs.device, dtype=G_obs.dtype)
             + G_obs.transpose(-1, -2) @ G_obs)                # (r, r)
        S_chol = _cholesky_explained(
            S, "building the Woodbury factor of the 3DVar gain", (taper_view,))
        logdet = ((y_dim - r) * torch.log(s)
                  + 2 * S_chol.diagonal(dim1=-2, dim2=-1).log().sum(-1))
        return _GainOp(G_obs=G_obs, Gt=G.transpose(-1, -2),
                       wood=(S_chol, s, logdet), y_dim=y_dim)

    if HCH_T is None:                   # factored apply, but the full solve
        HCH_T = G_obs @ G_obs.transpose(-1, -2)
    chol = _cholesky_explained(_add_ridge(HCH_T + noise_R_param.full(), psd_ridge),
                               "applying the 3DVar gain", (taper_view,))
    return _GainOp(chol=chol, HC=HC, G_obs=G_obs,
                   Gt=None if HC is not None else G.transpose(-1, -2),
                   y_dim=y_dim)


def localized_background(B, taper, C0=None, L0=None, localization_mode="taper"):
    """``taper * (G G^T + C0)`` as a dense (x_dim, x_dim), built once.

    Independent of H_t, so under a moving network each step's HC is a row
    gather. Costs x_dim^2 memory; only useful with time-varying H.
    """
    G = B if L0 is None else B + L0
    if localization_mode in (None, "none"):
        raise ValueError("localized_background: nothing to precompute without "
                         "localization; leave C_loc as None.")
    if localization_mode == "support":
        if not isinstance(taper, GaspariCohn2d):
            raise ValueError(
                "localized_background: localization_mode='support' needs `taper` "
                f"to be a GaspariCohn2d, got {type(taper).__name__}.")
        T = taper.support().dense()
    elif isinstance(taper, GaspariCohn2d):
        T = taper.dense()
    elif torch.is_tensor(taper):
        T = taper
    else:
        raise ValueError(
            "localized_background: needs the taper as a GaspariCohn2d or a dense "
            f"(x_dim, x_dim) tensor, got {type(taper).__name__}. `taper_rows` "
            "alone is not enough -- it only covers one step's observed rows, and "
            "the whole point here is an array that outlives the row selection.")
    C = G @ G.t()
    if C0 is not None:
        C = C + C0
    return _mul(C, T)


def HCH_TR_chol_K(obs_func, B, noise_R_param, bs, taper = None, C0 = None,
                  obs_indices=None, taper_view=None, analysis_chunk=None,
                  psd_ridge=0.0, L0=None):
    """Precompute K = (HCH^T + R)^{-1} HC and chol(HCH^T + R) for static H.

    With ``obs_indices``: HC = (L * C)[obs, :] = L[obs, :] * (B[obs] @ B^T) and
    HCH^T = HC[:, obs], so C is never formed at (x_dim, x_dim). ``L0`` gives
    C = (L0 + B)(L0 + B)^T. Under support-only localization HCH^T + R may be
    indefinite and the Cholesky can fail.
    """
    _require_C0(B, C0, "HCH_TR_chol_K", L0=L0)
    B = B if L0 is None else B + L0     # C = (L0 + B)(L0 + B)^T, folded once
    noise_R = noise_R_param.full()
    HC, HCH_T, _ = _HC_and_HCH(obs_func, B, taper=taper, C0=C0,
                               obs_indices=obs_indices, taper_view=taper_view,
                               analysis_chunk=analysis_chunk)
    HCH_TR_chol = _cholesky_explained(_add_ridge(HCH_T + noise_R, psd_ridge),
                                      "precomputing the 3DVar gain", (taper_view,))
    K = torch.cholesky_solve(HC, HCH_TR_chol) # (y_dim, x_dim)
    return HCH_TR_chol.unsqueeze(0).expand(*bs, HCH_TR_chol.shape[0], HCH_TR_chol.shape[1]), K.unsqueeze(0).expand(*bs, K.shape[0], K.shape[1])

def _3DVar(ode_func, obs_func, t_obs, y_obs, N_ensem, init_m, init_C_param, noise_R_param, device,
                    init_X=None, ode_method='rk4', ode_options=None, adjoint=True, adjoint_method='rk4', adjoint_options=None, save_filter_step={'mean'},
                    t0=0., compute_likelihood=True, linear_obs=True, time_varying_obs=False,
                    save_first=False, tqdm=None, K_learned = None, localization_radius = None, B = None,  taper = None, C0=None, example = "L96", val = False,
                    obs_indices=None, taper_rows=None, cache_taper_rows=True,
                    localization_mode="support", analysis_chunk=None, psd_ridge=0.0, L0=None,
                    tv_woodbury=True, tv_cache_localized_C=False, **ode_kwargs):
    """
    3DVar.

    Key args:
        ode_func: vector field f(t, x) (torch.nn.Module).
        obs_func: observation model h(x) = Hx; a list per step if time_varying_obs.
        t_obs: (n_obs,) increasing observation times (t0 not included).
        y_obs: (n_obs, *bs, y_dim) observations.
        N_ensem: number of particles.
        init_m: (x_dim,) initial mean; init_C_param: initial covariance.
        model_Q_param, noise_R_param: model / observation error covariances.

    Optional args:
        init_X: (*bs, N_ensem, x_dim) initial ensemble.
        ode_method, ode_options, adjoint, adjoint_method, adjoint_options: torchdiffeq settings.
        save_filter_step: subset of {'mean', 'particles'} to save.
        t0: initial time.
        var_inflation, localization_radius: see paper.
        compute_likelihood: accumulate the data log-likelihood.
        linear_obs: obs_func is nn_templates.Linear (y = Hx + noise).
        time_varying_obs: obs_func / noise_R_param are lists indexed by step.
        save_first: also save the initial ensemble.
        tqdm: pass tqdm for a progress bar.
        obs_indices, taper_rows, cache_taper_rows, analysis_chunk: see EnKF.
        localization_mode: "support" (0/1 GC support mask; may be indefinite),
                    "taper" (GC weights) or "none".
        psd_ridge: shift added to HCH^T + R, as a fraction of its mean diagonal.

    Returns:
        X (tensor): Tensor of shape (*bs, N_ensem, x_dim). Final ensemble.
        res (dict):
            If save_filter_step contains 'mean', then res['mean'] will be tensor of shape (n_obs, *bs, x_dim)
            If save_filter_step contains 'particles', then res['particles'] will be tensor of shape (n_obs, *bs, N_ensem, x_dim)
        log_likelihood (tensor): Log likelihood estimate # (*bs)
    """

    ode_integrator = odeint_adjoint if adjoint else odeint

    x_dim = init_m.shape[0]
    y_dim = y_obs.shape[-1]
    n_obs = y_obs.shape[0]
    bs = y_obs.shape[1:-1]

    if ode_options is None:
        if n_obs > 0:
            step_size = (t_obs[1:] - t_obs[:-1]).min()  # minimum obs interval; better to pass step_size explicitly
            ode_options = dict(step_size=step_size)

    log_likelihood = torch.zeros(bs, device=device) if compute_likelihood else None  # (*bs),  tensor(0.) if no batch dimension


    if init_X is not None:
        X = init_X.detach()
    else:
        X = init_C_param(init_m.expand(*bs, N_ensem, x_dim))

    res = {}
    if 'particles' in save_filter_step:
        res['particles'] = torch.empty(n_obs + 1, *bs, N_ensem, x_dim, dtype=init_m.dtype, device=device)
        res['particles'][0] = X
    if 'mean' in save_filter_step:
        X_m = X.mean(dim=-2)
        res['mean'] = torch.empty(n_obs + 1, *bs, x_dim, dtype=init_m.dtype, device=device)
        res['mean'][0] = X_m.detach()


    step_size = ode_options['step_size']

    t_cur = t0

    # selection-H setup (no-op unless obs_indices is given)
    fast = linear_obs and (obs_indices is not None)
    obs_sched = _ObsSchedule(
        obs_indices, device, n_obs, time_varying_obs,
        lambda idx: _b_taper_view(taper, taper_rows, idx if fast else None,
                                  localization_radius, localization_mode,
                                  cache_taper_rows, who="_3DVar"))
    obs_indices, taper_view = obs_sched.at(0)

    # optional: precompute taper * C once for time-varying H (x_dim^2 memory)
    C_loc = None
    if tv_cache_localized_C and time_varying_obs and K_learned is None:
        if not fast:
            raise ValueError(
                "tv_cache_localized_C needs the selection path (pass obs_indices); "
                "without a row-selection H there is no per-step gather to save.")
        if localization_radius is None or localization_mode in (None, "none"):
            raise ValueError(
                "tv_cache_localized_C is only meaningful under localization -- "
                "without a taper the gain is already applied in factored form and "
                "no (y_dim, x_dim) block is ever built. Leave it off.")
        C_loc = localized_background(B, taper, C0=C0, L0=L0,
                                     localization_mode=localization_mode)

    if not(time_varying_obs) and (K_learned is None):
        # precompute the Kalman gain
        HCH_TR_chol, K = HCH_TR_chol_K(obs_func, B, noise_R_param, bs,
                                       taper if localization_radius is not None else None,
                                       C0=C0, L0=L0,
                                       obs_indices=obs_indices if fast else None,
                                       taper_view=taper_view,
                                       analysis_chunk=analysis_chunk,
                                       psd_ridge=psd_ridge)

    pbar = tqdm(range(n_obs), desc="Running EnKF", leave=False) if tqdm is not None else range(n_obs)
    for j in pbar:

        ################ Forecast step ##################
        n_intermediate_j = round(((t_obs[j] - t_cur) / step_size).item())
        if adjoint:

            X = ode_integrator(ode_func, X, torch.linspace(t_cur, t_obs[j], n_intermediate_j + 1, device=device), method=ode_method, adjoint_method=adjoint_method, adjoint_options=adjoint_options, **ode_kwargs)[-1]
        else:
            X = ode_integrator(ode_func, X, torch.linspace(t_cur, t_obs[j], n_intermediate_j + 1, device=device), method=ode_method,  **ode_kwargs)[-1]
        t_cur = t_obs[j]

        if example == "L96":
            X = torch.clip(X, min=-20, max=20) # stabilizes assimilation with sparse observations


        X_m = X.mean(dim=-2).unsqueeze(-2)  # (*bs, 1, x_dim)

        ################ Analysis step ##################
        obs_func_j = obs_func[j] if time_varying_obs else obs_func
        noise_R_param_j = noise_R_param[j] if time_varying_obs else noise_R_param
        obs_indices, taper_view = obs_sched.at(j)
        y_obs_j = y_obs[j].unsqueeze(-2)  # (*bs, 1, y_dim)
        obs_perturb = y_obs_j.expand(*bs, N_ensem, y_dim) # no perturbation b/c this is 3DVar

        if linear_obs:
            if fast:
                HX = X.index_select(-1, obs_indices) # (*bs, 1, y_dim)
            else:
                H = obs_func_j.H  # (y_dim, x_dim)
                HX = X @ H.transpose(-1, -2) # (*bs, 1, y_dim)
            if time_varying_obs and (K_learned is None): # only rebuild if it changes with H_t
                # gain depends on H_t: apply it as an operator rather than forming K
                gain = gain_op(obs_func_j, B, noise_R_param_j, bs,
                               taper if localization_radius is not None else None,
                               C0=C0, L0=L0,
                               obs_indices=obs_indices if fast else None,
                               taper_view=taper_view,
                               analysis_chunk=analysis_chunk,
                               psd_ridge=psd_ridge, C_loc=C_loc,
                               woodbury=tv_woodbury)
            innov = obs_perturb - HX                      # (*bs, N_ensem, y_dim)
            if K_learned is not None:
                update = innov @ K_learned.weight.t() # (*bs, N_ensem, x_dim)
            elif time_varying_obs:
                update = gain.apply(innov)                # innov @ K, without K
            else:
                update = innov @ K # (*bs, N_ensem, x_dim)
            X = X + update # (*bs, N_ensem, x_dim)

            if compute_likelihood:
                if K_learned is None:
                    if val:

                        log_likelihood += -((y_obs_j - HX)**2).mean((1,2))/n_obs
                    elif time_varying_obs:
                        # N(HX, HCH^T + R) from gain_op's factor
                        log_likelihood += gain.log_prob(
                            (y_obs_j - HX).squeeze(-2))      # (*bs)
                    else:
                        d = torch.distributions.MultivariateNormal(HX.squeeze(-2), scale_tril=HCH_TR_chol) # (*bs, y_dim) and (*bs, y_dim, y_dim)

                        log_likelihood += d.log_prob(y_obs_j.squeeze(-2)) # (*bs)
                else:
                    log_likelihood += -((y_obs_j - HX)**2).mean((1,2))/n_obs # negative MSE, stored as the log-likelihood

        else:
            sys.exit("Not implemented: nonlinear observations")

        if 'particles' in save_filter_step:
            res['particles'][j+1] = X
        if 'mean' in save_filter_step:
            X_m = X.mean(dim=-2)
            res['mean'][j+1] = X_m.detach()


    if not save_first:
        for key in res.keys():
            res[key] = res[key][1:]

    return X, res, log_likelihood

def ens_HCH_TR_chol(obs_func, X, X_m, B, noise_R_param, alpha, bs, taper = None, j = 0,
                    obs_indices=None, taper_view=None, analysis_chunk=None,
                    b_taper_view=None, psd_ridge=0.0, C0=None, L0=None):
    """Hybrid gain: C = alpha * C_3dvar + (1 - alpha) * C_enkf.

    C_3dvar = C0 + B B^T, or (L0 + B)(L0 + B)^T with ``L0``. Returns (chol, K).
    """
    _require_C0(B, C0, "ens_HCH_TR_chol", L0=L0)
    B = B if L0 is None else B + L0     # C_3dvar = (L0 + B)(L0 + B)^T
    noise_R = noise_R_param.full()


    if obs_indices is not None:
        # H is a row selection:
        #   3DVar   (B B^T)[obs, :]      = B[obs, :] @ B^T
        #   EnKF    C_uu[obs, :]         = 1/(N-1) X_ct[:, obs]^T @ X_ct
        # b_taper_view localizes the 3DVar term, taper_view the ensemble term.
        N_ensem = X.shape[1]
        x_dim = X.shape[-1]
        X_ct = X - X_m                                            # (bs, N_ensem, x_dim)
        S = X_ct.index_select(-1, obs_indices)                    # (bs, N_ensem, y_dim)
        HB = B.index_select(0, obs_indices)                       # (y_dim, r)  == H @ B
        C0_rows = None if C0 is None else C0.index_select(0, obs_indices)

        chunk = x_dim if analysis_chunk is None else int(analysis_chunk)
        blocks = []
        for c0 in range(0, x_dim, chunk):
            c1 = min(c0 + chunk, x_dim)
            HC_3dvar_b = HB @ B[c0:c1].t()                        # (y_dim, c1-c0)
            if C0_rows is not None:
                HC_3dvar_b = HC_3dvar_b + C0_rows[:, c0:c1]
            if b_taper_view is not None and not b_taper_view.is_none:
                HC_3dvar_b = _mul(HC_3dvar_b, b_taper_view.cols(c0, c1))
            HC_b = _mul(S.transpose(-1, -2) @ X_ct[..., c0:c1], 1. / (N_ensem - 1))
            if taper_view is not None and not taper_view.is_none:
                HC_b = _mul(HC_b, taper_view.cols(c0, c1))
            blocks.append(alpha * HC_3dvar_b + (1 - alpha) * HC_b)
        HC = blocks[0] if len(blocks) == 1 else torch.cat(blocks, dim=-1)
        HCH_T = HC.index_select(-1, obs_indices)                  # (y_dim, y_dim)
        del blocks
    else:
        H = obs_func.H

        # 3DVar HCH^T
        HB = H @ B # shape: (y_dim, x_dim)
        HC_3dvar = HB @ B.t() # (y_dim, x_dim )
        HCH_T_3dvar = HB @ HB.transpose(-1,-2) # shape: (y_dim, y_dim)
        if C0 is not None:
            HC0 = H @ C0
            HC_3dvar = HC_3dvar + HC0
            HCH_T_3dvar = HCH_T_3dvar + HC0 @ H.transpose(-1, -2)
        if taper is None:
            # EnKF HCH^T
            N_ensem = X.shape[1]
            X_ct = X - X_m # (bs, N_ensem, x_dim)
            HX_ct =  H @ X_ct.transpose(-1,-2) # (bs, y_dim, N_ensem)

            HCH_T_enkf = 1/(N_ensem-1)*HX_ct @ HX_ct.transpose(-1,-2)
            HC_enkf = 1/(N_ensem-1)*HX_ct @ X_ct
        else:

            N_ensem = X.shape[1]
            X_ct = X - X_m # (bs, N_ensem, x_dim)
            C_enkf =  1/(N_ensem-1)*X_ct.transpose(-1,-2) @ X_ct # (bs, x_dim, x_dim)
            C_enkf = taper * C_enkf
            HC_enkf = H @ C_enkf # (bs, y_dim, x_dim)
            HCH_T_enkf = HC_enkf @ H.transpose(-1, -2)


        HC = alpha*HC_3dvar + (1-alpha)*HC_enkf
        HCH_T = alpha*HCH_T_3dvar + (1-alpha)*HCH_T_enkf


    HCH_T = (HCH_T + HCH_T.transpose(-1,-2))/2


    HCH_TR_chol = _cholesky_explained(_add_ridge(HCH_T + noise_R, psd_ridge),
                                      "computing the ens3DVar gain",
                                      (taper_view, b_taper_view))
    K = torch.cholesky_solve(HC, HCH_TR_chol) # (*bs, y_dim, x_dim)

    return HCH_TR_chol, K

def ens3DVar(ode_func, obs_func, t_obs, y_obs, N_ensem, init_m, init_C_param, model_Q_param, noise_R_param, alpha, device,
                    init_X=None, ode_method='rk4', ode_options=None, adjoint=True, adjoint_method='rk4', adjoint_options=None, save_filter_step={'mean'},
                    t0=0., compute_likelihood=True, linear_obs=True, time_varying_obs=False,
                    save_first=False, tqdm=None, K_learned = None, var_inflation = None, localization_radius = None, B = None,  taper = None, C0=None, example = "L96",
                    obs_indices=None, analysis_chunk=None, taper_rows=None, cache_taper_rows=True,
                    localization_mode="none", psd_ridge=0.0, L0=None, **ode_kwargs):

    """
    3DVar.

    Key args:
        ode_func: vector field f(t, x) (torch.nn.Module).
        obs_func: observation model h(x) = Hx; a list per step if time_varying_obs.
        t_obs: (n_obs,) increasing observation times (t0 not included).
        y_obs: (n_obs, *bs, y_dim) observations.
        N_ensem: number of particles.
        init_m: (x_dim,) initial mean; init_C_param: initial covariance.
        model_Q_param, noise_R_param: model / observation error covariances.

    Optional args:
        init_X: (*bs, N_ensem, x_dim) initial ensemble.
        ode_method, ode_options, adjoint, adjoint_method, adjoint_options: torchdiffeq settings.
        save_filter_step: subset of {'mean', 'particles'} to save.
        t0: initial time.
        var_inflation, localization_radius: see paper.
        compute_likelihood: accumulate the data log-likelihood.
        linear_obs: obs_func is nn_templates.Linear (y = Hx + noise).
        time_varying_obs: obs_func / noise_R_param are lists indexed by step.
        save_first: also save the initial ensemble.
        tqdm: pass tqdm for a progress bar.
        obs_indices, analysis_chunk, taper_rows, cache_taper_rows: see EnKF.
        localization_mode: localization of the B term ("none" default, "support",
                    "taper"); the ensemble term is always localized by `taper`.

    Returns:
        X (tensor): Tensor of shape (*bs, N_ensem, x_dim). Final ensemble.
        res (dict):
            If save_filter_step contains 'mean', then res['mean'] will be tensor of shape (n_obs, *bs, N_ensem, x_dim)
            If save_filter_step contains 'particles', then res['particles'] will be tensor of shape (n_obs, *bs, N_ensem, x_dim)
        log_likelihood (tensor): Log likelihood estimate # (*bs)
    """

    ode_integrator = odeint_adjoint if adjoint else odeint

    x_dim = init_m.shape[0]
    y_dim = y_obs.shape[-1]
    n_obs = y_obs.shape[0]
    bs = y_obs.shape[1:-1]

    if ode_options is None:
        if n_obs > 0:
            step_size = (t_obs[1:] - t_obs[:-1]).min()  # minimum obs interval; better to pass step_size explicitly
            ode_options = dict(step_size=step_size)

    log_likelihood = torch.zeros(bs, device=device) if compute_likelihood else None  # (*bs),  tensor(0.) if no batch dimension


    if init_X is not None:
        X = init_X.detach()
    else:
        X = init_C_param(init_m.expand(*bs, N_ensem, x_dim))
        if example == "GLV":
            X = torch.abs(X)

    res = {}
    if 'particles' in save_filter_step:
        res['particles'] = torch.empty(n_obs + 1, *bs, N_ensem, x_dim, dtype=init_m.dtype, device=device)
        res['particles'][0] = X
    if 'mean' in save_filter_step:
        X_m = X.mean(dim=-2)
        res['mean'] = torch.empty(n_obs + 1, *bs, x_dim, dtype=init_m.dtype, device=device)
        res['mean'][0] = X_m.detach()



    step_size = ode_options['step_size']

    t_cur = t0

    # selection-H setup (no-op unless obs_indices is given)
    fast = linear_obs and (obs_indices is not None)

    # (ensemble-term view, B-term view)
    def _mk_views(idx):
        ens_v = (_TaperRows(idx, taper=taper, taper_rows=taper_rows,
                            cache=cache_taper_rows)
                 if (fast and taper is not None and idx is not None) else None)
        b_v = _b_taper_view(taper, taper_rows, idx if fast else None,
                            localization_radius, localization_mode,
                            cache_taper_rows, who="ens3DVar")
        return ens_v, b_v

    obs_sched = _ObsSchedule(obs_indices, device, n_obs, time_varying_obs, _mk_views)
    obs_indices, (taper_view, b_taper_view) = obs_sched.at(0)

    pbar = tqdm(range(n_obs), desc="Running EnKF", leave=False) if tqdm is not None else range(n_obs)
    for j in pbar:

        ################ Forecast step ##################
        n_intermediate_j = round(((t_obs[j] - t_cur) / step_size).item())
        if adjoint:
            X = ode_integrator(ode_func, X, torch.linspace(t_cur, t_obs[j], n_intermediate_j + 1, device=device), method=ode_method, adjoint_method=adjoint_method, adjoint_options=adjoint_options, **ode_kwargs)[-1]
        else:
            X = ode_integrator(ode_func, X, torch.linspace(t_cur, t_obs[j], n_intermediate_j + 1, device=device), method=ode_method,  **ode_kwargs)[-1]
        t_cur = t_obs[j]

        if example == "L96":
            X = torch.clip(X, min=-20, max=20) # stabilizes assimilation with sparse observations

        if model_Q_param is not None:
            X = model_Q_param(X)
            if example == "GLV":
                X = torch.abs(X)


        X_m = X.mean(dim=-2).unsqueeze(-2)  # (*bs, 1, x_dim)
        if var_inflation is not None:
            X = var_inflation * (X - X_m) + X_m

        ################ Analysis step ##################
        obs_func_j = obs_func[j] if time_varying_obs else obs_func
        noise_R_param_j = noise_R_param[j] if time_varying_obs else noise_R_param
        obs_indices, (taper_view, b_taper_view) = obs_sched.at(j)
        y_obs_j = y_obs[j].unsqueeze(-2)  # (*bs, 1, y_dim)
        obs_perturb = noise_R_param_j(y_obs_j.expand(*bs, N_ensem, y_dim))
        if example == "GLV":
            obs_perturb = torch.abs(obs_perturb)

        if linear_obs:
            if fast:
                HX = X.index_select(-1, obs_indices) # (*bs, 1, y_dim)
            else:
                H = obs_func_j.H  # (y_dim, x_dim)
                HX = X @ H.transpose(-1, -2) # (*bs, 1, y_dim)

            HCH_TR_chol, K =  ens_HCH_TR_chol(obs_func_j, X, X_m, B, noise_R_param_j, alpha, bs, taper, j=j,
                                              obs_indices=obs_indices if fast else None,
                                              taper_view=taper_view, analysis_chunk=analysis_chunk,
                                              b_taper_view=b_taper_view, psd_ridge=psd_ridge,
                                              C0=C0, L0=L0)

            update = (obs_perturb - HX) @ K # (*bs, N_ensem, x_dim)

            X = X + update # (*bs, N_ensem, x_dim)

            if compute_likelihood:

                if fast:
                    HX_m = X_m.index_select(-1, obs_indices)
                else:
                    HX_m = X_m @ H.transpose(-1,-2)
                d = torch.distributions.MultivariateNormal(HX_m.squeeze(-2), scale_tril=HCH_TR_chol) # (*bs, y_dim) and (*bs, y_dim, y_dim)

                log_likelihood += d.log_prob(y_obs_j.squeeze(-2)) # (*bs)


        else:
            sys.exit("Not implemented: nonlinear observations")

        if 'particles' in save_filter_step:
            res['particles'][j+1] = X
        if 'mean' in save_filter_step:
            X_m = X.mean(dim=-2)
            res['mean'][j+1] = X_m.detach()


    if not save_first:
        for key in res.keys():
            res[key] = res[key][1:]

    return X, res, log_likelihood

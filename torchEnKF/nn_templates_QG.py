"""Observation and dynamics models for the two-layer QG experiments.

Selection: observation operator that selects state components by index.
QGUNet: residual U-Net one-step propagator, x_t = x_{t-1} + f(x_{t-1}).
QGUNetVectorField: QGUNet as a vector field f(t, u) for the filters.
QGTwoLayerLearnable: Phillips two-layer QG with learnable coefficients.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings


class Selection(nn.Module):
    """Observation model y = Hx where H selects fixed state components.

    Equivalent to a 0/1 matrix H, but stores only the indices.

    Args:
        x_dim: state dimension.
        y_dim: number of observations; must equal ``len(indices)``.
        indices: observed flat state indices, shape (y_dim,).
        dtype: dtype of ``.H`` if materialised (dense; warns once).
    """

    _warned = False

    def __init__(self, x_dim, y_dim, indices, dtype=None):
        super().__init__()
        idx = torch.as_tensor(indices).long().reshape(-1)
        if idx.numel() != y_dim:
            raise ValueError(f"indices has {idx.numel()} entries but y_dim is {y_dim}")
        if int(idx.min()) < 0 or int(idx.max()) >= x_dim:
            raise ValueError(
                f"indices out of range [0, {x_dim}): got "
                f"[{int(idx.min())}, {int(idx.max())}]")
        # a buffer, not a Parameter: the operator is fixed, and .to(device) still moves it
        self.register_buffer("indices", idx)
        self.x_dim = x_dim
        self.y_dim = y_dim
        self.dtype = torch.get_default_dtype() if dtype is None else dtype

    def forward(self, u):
        # input: (*bs, x_dim), output: (*bs, y_dim)
        return u.index_select(-1, self.indices)

    @property
    def H(self):
        if not Selection._warned:
            warnings.warn(
                f"nn_templates_QG.Selection.H materialises a dense "
                f"({self.y_dim}, {self.x_dim}) matrix "
                f"({self.y_dim * self.x_dim * 4 / 1e9:.2f} GB in fp32) on every "
                f"access. Pass obs_indices=obs_func.indices to da_methods_QG to "
                f"take the selection path instead.",
                RuntimeWarning, stacklevel=2)
            Selection._warned = True
        H = torch.zeros(self.y_dim, self.x_dim, device=self.indices.device,
                        dtype=self.dtype)
        H[torch.arange(self.y_dim, device=self.indices.device), self.indices] = 1.0
        return H

    def extra_repr(self):
        return f"x_dim={self.x_dim}, y_dim={self.y_dim}"


def grid_subsample_indices(n_layers, Ny, Nx, every):
    """Flat state indices of every ``every``-th grid point in y and x, all layers.

    The state layout is ``(n_layers, Ny, Nx).reshape(-1)``, matching
    ``load_initial_condition`` in the QG driver. Returns a 1-D LongTensor,
    sorted ascending.
    """
    iy = torch.arange(0, Ny, every)
    ix = torch.arange(0, Nx, every)
    base = (iy[:, None] * Nx + ix[None, :]).reshape(-1)          # (Ny'*Nx',)
    layer_off = torch.arange(n_layers) * (Ny * Nx)
    return (layer_off[:, None] + base[None, :]).reshape(-1).long()


# --------------------------------------------------------------------------- #
#  Dynamics surrogate: residual U-Net one-step propagator                      #
# --------------------------------------------------------------------------- #

def _groups(channels, requested):
    """Largest divisor of ``channels`` not exceeding ``requested`` (>= 1)."""
    return max(math.gcd(channels, requested), 1)


class _PeriodicConv(nn.Module):
    """3x3 conv with circular padding in x and ``y_pad_mode`` padding in y."""

    def __init__(self, c_in, c_out, y_pad_mode="circular", kernel_size=3):
        super().__init__()
        self.p = kernel_size // 2
        self.y_pad_mode = y_pad_mode
        self.conv = nn.Conv2d(c_in, c_out, kernel_size, padding=0)

    def forward(self, z):
        p = self.p
        if p:
            z = F.pad(z, (p, p, 0, 0), mode="circular")          # x: always periodic
            z = F.pad(z, (0, 0, p, p), mode=self.y_pad_mode)     # y
        return self.conv(z)


class _ConvBlock(nn.Module):
    """(conv -> GroupNorm -> activation) x 2, the standard U-Net level."""

    def __init__(self, c_in, c_out, y_pad_mode, norm_groups, act):
        super().__init__()
        self.conv1 = _PeriodicConv(c_in, c_out, y_pad_mode)
        self.norm1 = nn.GroupNorm(_groups(c_out, norm_groups), c_out)
        self.conv2 = _PeriodicConv(c_out, c_out, y_pad_mode)
        self.norm2 = nn.GroupNorm(_groups(c_out, norm_groups), c_out)
        self.act = act

    def forward(self, z):
        z = self.act(self.norm1(self.conv1(z)))
        return self.act(self.norm2(self.conv2(z)))


class QGUNet(nn.Module):
    r"""Residual U-Net surrogate for one step of the two-layer QG dynamics.

    .. math:: \hat x_t = x_{t-1} + s \odot g\!\left(\frac{x_{t-1}-\mu}{\sigma}\right),

    with normalisation buffers ``state_mean``/``state_std`` (mu, sigma) and
    ``delta_scale`` (s), each (n_layers, Ny, 1). The 1x1 output head is
    zero-initialised, so the untrained model is the identity (persistence).
    Accepts flat ``(*bs, n_layers*Ny*Nx)`` or field ``(*bs, n_layers, Ny, Nx)``
    input and returns the same layout.

    Args:
        Ny, Nx: grid size; both divisible by ``2 ** depth``.
        n_layers: QG layers (input/output channels).
        width, max_width: level i has ``min(width * 2**i, max_width)`` channels.
        depth: number of 2x downsamplings.
        norm_groups: requested GroupNorm groups.
        activation: ``"silu"``, ``"gelu"`` or ``"tanh"``.
        coord_channel: append a static y coordinate in [-1, 1] as input.
        y_padding: ``"circular"`` or ``"replicate"``.
    """

    _ACTS = {"silu": nn.SiLU, "gelu": nn.GELU, "tanh": nn.Tanh}

    def __init__(self, Ny, Nx, n_layers=2, width=32, depth=3, max_width=256,
                 norm_groups=8, activation="silu", coord_channel=True,
                 y_padding="circular"):
        super().__init__()
        stride = 2 ** depth
        if Ny % stride or Nx % stride:
            raise ValueError(
                f"depth={depth} needs Ny and Nx divisible by {stride}; got "
                f"Ny={Ny}, Nx={Nx}. Reduce depth or pick a coarsening that "
                f"leaves both divisible.")
        if y_padding not in ("circular", "replicate"):
            raise ValueError(f"y_padding must be 'circular' or 'replicate', "
                             f"got {y_padding!r}")
        if activation not in self._ACTS:
            raise ValueError(f"activation must be one of "
                             f"{sorted(self._ACTS)}, got {activation!r}")

        self.Ny, self.Nx = Ny, Nx
        self.n_layers = n_layers
        self.x_dim = n_layers * Ny * Nx
        self.depth = depth
        self.width = width
        self.coord_channel = coord_channel
        self.y_padding = y_padding
        self.activation = activation
        act = self._ACTS[activation]()

        chans = [min(width * 2 ** i, max_width) for i in range(depth + 1)]
        c_in = n_layers + (1 if coord_channel else 0)

        # encoder: one block per level, avg-pool between levels
        self.enc = nn.ModuleList()
        prev = c_in
        for i in range(depth):
            self.enc.append(_ConvBlock(prev, chans[i], y_padding, norm_groups, act))
            prev = chans[i]
        self.bottleneck = _ConvBlock(prev, chans[depth], y_padding, norm_groups, act)

        # decoder: nearest-neighbour upsample, concat the skip, then a block
        self.dec = nn.ModuleList()
        prev = chans[depth]
        for i in reversed(range(depth)):
            self.dec.append(_ConvBlock(prev + chans[i], chans[i], y_padding,
                                       norm_groups, act))
            prev = chans[i]

        self.head = nn.Conv2d(prev, n_layers, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)                # -> identity map at init

        self.register_buffer("state_mean", torch.zeros(n_layers, Ny, 1))
        self.register_buffer("state_std", torch.ones(n_layers, Ny, 1))
        self.register_buffer("delta_scale", torch.ones(n_layers, Ny, 1))
        if coord_channel:
            y = torch.linspace(-1.0, 1.0, Ny).reshape(1, 1, Ny, 1)
            self.register_buffer("y_coord", y.expand(1, 1, Ny, Nx).contiguous())

    # -- normalisation ------------------------------------------------------- #

    def _as_rows(self, v, name):
        """Broadcast a scalar / per-layer / per-row spec to (n_layers, Ny, 1)."""
        t = torch.as_tensor(v, dtype=self.state_mean.dtype,
                            device=self.state_mean.device)
        L, Ny = self.n_layers, self.Ny
        if t.ndim == 0:
            t = t.reshape(1, 1, 1)
        elif t.shape == (L,):
            t = t.reshape(L, 1, 1)
        elif t.shape == (Ny,):
            t = t.reshape(1, Ny, 1)
        elif t.shape == (L, Ny):
            t = t.reshape(L, Ny, 1)
        elif t.shape != (L, Ny, 1):
            raise ValueError(
                f"{name} must be a scalar or have shape ({L},), ({Ny},), "
                f"({L},{Ny}) or ({L},{Ny},1); got {tuple(t.shape)}")
        return t.expand(L, Ny, 1).contiguous()

    def set_normalization(self, mean=None, std=None, delta_scale=None):
        """Set the buffers (scalar, (L,), (Ny,) or (L, Ny)); None leaves one unchanged."""
        if mean is not None:
            self.state_mean = self._as_rows(mean, "mean")
        if std is not None:
            s = self._as_rows(std, "std")
            if bool((s <= 0).any()):
                raise ValueError("std must be positive everywhere")
            self.state_std = s
        if delta_scale is not None:
            d = self._as_rows(delta_scale, "delta_scale")
            if bool((d <= 0).any()):
                raise ValueError("delta_scale must be positive everywhere")
            self.delta_scale = d
        return self

    @torch.no_grad()
    def fit_normalization(self, x, x_next=None, eps=1e-8):
        """Fit the buffers per layer and y row from training states ``x``.

        If ``x_next`` is given, ``delta_scale`` is the std of ``x_next - x``.
        """
        q, _ = self._to_field(x)
        q = q.reshape(-1, self.n_layers, self.Ny, self.Nx)
        self.set_normalization(
            mean=q.mean(dim=(0, 3)),
            std=q.std(dim=(0, 3)).clamp_min(eps))
        if x_next is not None:
            qn, _ = self._to_field(x_next)
            d = qn.reshape(-1, self.n_layers, self.Ny, self.Nx) - q
            self.set_normalization(delta_scale=d.std(dim=(0, 3)).clamp_min(eps))
        return self

    # -- shape plumbing ------------------------------------------------------ #

    def _to_field(self, x):
        """Return ``((B, L, Ny, Nx) view, restore_fn)`` for flat or field input."""
        shape = (self.n_layers, self.Ny, self.Nx)
        if x.ndim >= 3 and tuple(x.shape[-3:]) == shape:
            bs = x.shape[:-3]
        elif x.shape[-1] == self.x_dim:
            bs = x.shape[:-1]
        else:
            raise ValueError(
                f"expected (*bs, {self.x_dim}) or (*bs, {shape[0]}, {shape[1]}, "
                f"{shape[2]}), got {tuple(x.shape)}")
        was_field = len(bs) == x.ndim - 3
        q = x.reshape(-1, *shape)
        out_shape = (*bs, *shape) if was_field else (*bs, self.x_dim)
        return q, (lambda z: z.reshape(out_shape))

    # -- forward ------------------------------------------------------------- #

    def increment(self, x):
        """The learned increment ``f(x)``, same layout as ``x``."""
        q, restore = self._to_field(x)
        z = (q - self.state_mean) / self.state_std
        if self.coord_channel:
            z = torch.cat([z, self.y_coord.expand(z.shape[0], -1, -1, -1)], dim=1)

        skips = []
        for block in self.enc:
            z = block(z)
            skips.append(z)
            z = F.avg_pool2d(z, 2)
        z = self.bottleneck(z)
        for block, skip in zip(self.dec, reversed(skips)):
            z = F.interpolate(z, scale_factor=2, mode="nearest")
            z = block(torch.cat([z, skip], dim=1))

        return restore(self.delta_scale * self.head(z))

    def forward(self, x):
        # x_hat_t = x_{t-1} + f(x_{t-1}); input and output layouts match
        return x + self.increment(x)

    def rollout(self, x, n_steps, return_all=True):
        """Apply the map ``n_steps`` times; returns ``(n_steps, *x.shape)`` or the last state."""
        if n_steps < 1:
            raise ValueError(f"n_steps must be >= 1, got {n_steps}")
        traj = []
        for _ in range(n_steps):
            x = self.forward(x)
            if return_all:
                traj.append(x)
        return torch.stack(traj, dim=0) if return_all else x

    def extra_repr(self):
        return (f"Ny={self.Ny}, Nx={self.Nx}, n_layers={self.n_layers}, "
                f"x_dim={self.x_dim}, width={self.width}, depth={self.depth}, "
                f"coord_channel={self.coord_channel}, "
                f"y_padding={self.y_padding}, activation={self.activation}")


# --------------------------------------------------------------------------- #
#  Adapter: discrete propagator -> torchdiffeq vector field                    #
# --------------------------------------------------------------------------- #

class QGUNetVectorField(nn.Module):
    r"""Wraps :class:`QGUNet` as a vector field ``f(t, u) = increment(u) / dt``.

    One Euler step over exactly ``dt`` gives ``u + increment(u) = QGUNet(u)``, so
    with ``ode_method="euler"`` and ``step_size = dt`` the filter forecast is the
    U-Net map (see :func:`require_onestep_grid`). RK4 or sub-stepping integrates
    a different (neural-ODE) model.

    Args:
        net: residual propagator exposing ``increment(x)``.
        dt: step the increment represents (observation spacing).
    """

    def __init__(self, net, dt):
        super().__init__()
        dt = float(dt)
        if not dt > 0:
            raise ValueError(f"dt must be positive, got {dt}")
        if not hasattr(net, "increment"):
            raise TypeError(
                f"{type(net).__name__} has no .increment(x); "
                "QGUNetVectorField wraps a residual discrete propagator "
                "x -> x + increment(x)")
        self.net = net
        self.dt = dt

    @property
    def x_dim(self):
        return self.net.x_dim

    def forward(self, t, u):
        # t is ignored: the map is autonomous. Signature is what torchdiffeq needs.
        return self.net.increment(u) / self.dt

    def one_step(self, x):
        """The underlying discrete map, ``x + increment(x)``, bypassing odeint."""
        return self.net(x)

    def extra_repr(self):
        return f"dt={self.dt}"


def require_onestep_grid(t_obs_step, ode_step, ode_method, rtol=1e-9):
    """Raise unless the filter forecast is a single Euler step per observation window."""
    if ode_method != "euler":
        raise ValueError(
            f"ode_method must be 'euler' for the one-step reading of a "
            f"QGUNetVectorField, got {ode_method!r}. 'rk4' evaluates the net four "
            f"times per window and gives a different propagator.")
    n_sub = t_obs_step / ode_step
    if abs(n_sub - 1.0) > rtol:
        raise ValueError(
            f"the one-step reading needs ode_step == t_obs_step, so that each "
            f"observation window is a single Euler step; got t_obs_step="
            f"{t_obs_step} and ode_step={ode_step} ({n_sub:.6g} sub-steps). "
            f"Set them equal, or switch to the neural-ODE reading deliberately.")
    return True


# =========================================================================== #
#  Physics-structured two-layer QG with learnable, constrained parameters      #
# =========================================================================== #


def softplus_inv(y):
    r"""Stable inverse of softplus: ``log(e^y - 1) = y + log(-expm1(-y))``, y > 0."""
    return y + torch.log(-torch.expm1(-y))


class ConstrainedParameter(nn.Module):
    r"""One physical coefficient, stored as an unconstrained latent ``z``, exposed as ``g(z)``.

    Transforms: ``identity`` (z), ``softplus`` (log(1 + e^z), positive),
    ``exp`` (e^z, positive; steps are relative, suited to small scale
    parameters such as nu), ``interval`` (lo + (hi - lo) sigmoid(z)).

    Args:
        value: initial value in physical space.
        transform: one of the above.
        learnable: if True the latent is an nn.Parameter, else a buffer.
        bounds: ``(lo, hi)`` for ``interval``.
    """

    def __init__(self, value, transform="softplus", learnable=True,
                 bounds=None, device=None, dtype=None):
        super().__init__()
        dtype = torch.get_default_dtype() if dtype is None else dtype
        v = torch.as_tensor(value, device=device, dtype=dtype)

        self.transform = str(transform)
        self.learnable = bool(learnable)
        if self.transform not in ("identity", "softplus", "exp", "interval"):
            raise ValueError(
                f"unknown transform {self.transform!r}; expected one of "
                "'identity', 'softplus', 'exp', 'interval'")

        if self.transform == "interval":
            if bounds is None:
                raise ValueError("transform='interval' requires bounds=(lo, hi)")
            lo, hi = float(bounds[0]), float(bounds[1])
            if not hi > lo:
                raise ValueError(f"bounds must satisfy hi > lo, got ({lo}, {hi})")
            self.bounds = (lo, hi)
        else:
            self.bounds = None

        z = self._inverse(v)
        if not torch.isfinite(z).all():
            raise ValueError(
                f"initial value {value!r} is not representable under "
                f"transform={self.transform!r}: the latent came out non-finite")

        if self.learnable:
            self.latent = nn.Parameter(z)
        else:
            self.register_buffer("latent", z)

    # -- the map and its inverse -------------------------------------------- #

    def _inverse(self, v):
        """Physical value -> latent. Validates the support."""
        if self.transform == "identity":
            return v.clone()
        if self.transform in ("softplus", "exp"):
            if bool((v <= 0).any()):
                raise ValueError(
                    f"transform={self.transform!r} constrains this parameter to "
                    f"be strictly positive, but the initial value contains "
                    f"non-positive entries: {v}")
            return softplus_inv(v) if self.transform == "softplus" else torch.log(v)
        lo, hi = self.bounds
        if bool(((v <= lo) | (v >= hi)).any()):
            raise ValueError(
                f"transform='interval' constrains this parameter to the open "
                f"interval ({lo}, {hi}), but the initial value is {v}")
        u = (v - lo) / (hi - lo)
        return torch.log(u) - torch.log1p(-u)

    def forward(self):
        """Latent -> physical value. Differentiable w.r.t. ``latent``."""
        z = self.latent
        if self.transform == "identity":
            return z
        if self.transform == "softplus":
            return F.softplus(z)
        if self.transform == "exp":
            return torch.exp(z)
        lo, hi = self.bounds
        return lo + (hi - lo) * torch.sigmoid(z)

    @property
    def value(self):
        """The physical value, as a tensor still attached to the graph."""
        return self()

    def set_(self, value):
        """Reset the latent so that ``self()`` returns ``value``. In-place."""
        with torch.no_grad():
            v = torch.as_tensor(value, device=self.latent.device,
                                dtype=self.latent.dtype)
            self.latent.copy_(self._inverse(v))
        return self

    def extra_repr(self):
        b = "" if self.bounds is None else f", bounds={self.bounds}"
        try:
            v = float(self().reshape(-1)[0])
            shown = f"{v:.6g}" if self().numel() == 1 else f"{v:.6g}, ..."
        except Exception:                       # never let a repr raise
            shown = "?"
        return (f"value={shown}, transform={self.transform!r}"
                f", learnable={self.learnable}{b}")


class QGTwoLayerLearnable(nn.Module):
    r"""Phillips two-layer QG as a torchdiffeq vector field with learnable coefficients.

    Doubly periodic with uniform vertical shear; the state is the PV anomaly
    ``q.reshape(*batch, 2 * Ny * Nx)``:

    .. math::
        \partial_t q_i + U_i \partial_x q_i + J(\psi_i, q_i)
        + Q_{iy}\partial_x \psi_i
        = -\delta_{i2}\tau_f \nabla^2 \psi_2 - \nu(k^8 + l^8) q_i

    with :math:`q_{1,2} = \nabla^2\psi_{1,2} \mp k_d^2(\psi_1 - \psi_2)`,
    :math:`U_{1,2} = \pm U/2`, :math:`Q_{1y,2y} = \beta \pm k_d^2 U`.

    Each coefficient (``beta, nu, tau_f, kd, jac_scale, U``) is a
    :class:`ConstrainedParameter`: softplus for ``beta, tau_f, kd``, exp for
    ``nu``, unconstrained ``U`` and ``jac_scale``.
    ``forcing="medida"`` is an alternative forcing not used in the paper.

    Args:
        Ny, Nx: grid size. Lx, Ly: domain extent.
        learn: coefficients to learn: ``()``, ``"all"`` or an iterable of names.
        transforms: per-name override of the default map, e.g.
            ``{"tau_f": ("interval", 0.0, 1.0)}``.
        nyquist_mask: zero the unpaired Nyquist row/column of the RHS.
    """

    _SHARED = ("beta", "nu", "tau_f", "kd", "jac_scale")
    _PHILLIPS_ONLY = ("U",)
    _MEDIDA_ONLY = ("tau_d", "tau_s", "sigma", "topo")

    _DEFAULT_TRANSFORMS = {
        "beta": "softplus", "nu": "exp", "tau_f": "softplus",
        "kd": "softplus", "jac_scale": "identity", "U": "identity",
        "tau_d": "softplus", "tau_s": "softplus", "sigma": "softplus",
        "topo": "identity",
    }

    _TOPO_CASES = {"A": [0.0] * 4, "B": [20.0] * 4, "C": [20.0, 10.0, 15.0, 5.0]}

    def __init__(self, Ny, Nx, Lx=46.0, Ly=68.0, forcing="phillips",
                 beta=0.196, nu=4e-6, tau_f=0.2, kd=1.0, jac_scale=1.0,
                 U=1.0, tau_d=0.01, tau_s=1.0, sigma=3.5, topo=None,
                 topo_case="A", learn=(), transforms=None,
                 nyquist_mask=None, device="cpu", dtype=torch.float32):
        super().__init__()

        forcing = str(forcing).lower()
        if forcing not in ("phillips", "medida"):
            raise ValueError(
                f"forcing must be 'phillips' or 'medida', got {forcing!r}")
        self.forcing = forcing
        self.Ny, self.Nx = int(Ny), int(Nx)
        self.Lx, self.Ly = float(Lx), float(Ly)
        self.x_dim = 2 * self.Ny * self.Nx
        self.dtype = dtype
        self.cdtype = torch.complex64 if dtype == torch.float32 else torch.complex128
        self.nyquist_mask = (forcing == "phillips") if nyquist_mask is None \
            else bool(nyquist_mask)

        # ---- which coefficients this forcing has --------------------------- #
        names = list(self._SHARED)
        names += list(self._PHILLIPS_ONLY if forcing == "phillips"
                      else self._MEDIDA_ONLY)
        self.param_names = tuple(names)

        if topo is None:
            if topo_case not in self._TOPO_CASES:
                raise ValueError(
                    f"unknown topo_case {topo_case!r}; expected one of "
                    f"{sorted(self._TOPO_CASES)}")
            topo = self._TOPO_CASES[topo_case]
        given = {"beta": beta, "nu": nu, "tau_f": tau_f, "kd": kd,
                 "jac_scale": jac_scale, "U": U, "tau_d": tau_d,
                 "tau_s": tau_s, "sigma": sigma, "topo": list(topo)}

        # ---- which are learnable ------------------------------------------- #
        if learn == "all":
            learn_set = set(self.param_names)
        elif learn is None:
            learn_set = set()
        else:
            learn_set = set(learn)
        unknown = learn_set - set(self.param_names)
        if unknown:
            raise ValueError(
                f"cannot learn {sorted(unknown)} with forcing={forcing!r}; "
                f"available: {list(self.param_names)}")
        self.learned = tuple(n for n in self.param_names if n in learn_set)

        # ---- build them ----------------------------------------------------- #
        tf = dict(self._DEFAULT_TRANSFORMS)
        for k, v in (transforms or {}).items():
            if k not in self.param_names:
                raise ValueError(
                    f"transform given for {k!r}, which is not a parameter of "
                    f"forcing={forcing!r}: {list(self.param_names)}")
            tf[k] = v

        params = {}
        for name in self.param_names:
            spec, bounds = tf[name], None
            if not isinstance(spec, str):            # ("interval", lo, hi)
                spec, bounds = spec[0], (spec[1], spec[2])
            params[name] = ConstrainedParameter(
                given[name], transform=spec, learnable=(name in learn_set),
                bounds=bounds, device=device, dtype=dtype)
        self.params = nn.ModuleDict(params)

        # ---- grid and spectral operators ------------------------------------ #
        def reg(nm, t):
            self.register_buffer(nm, t.to(device=device, dtype=dtype))

        yg = torch.linspace(-self.Ly / 2, self.Ly / 2, self.Ny + 1,
                            dtype=torch.float64)[:-1]
        xg = torch.linspace(-self.Lx / 2, self.Lx / 2, self.Nx + 1,
                            dtype=torch.float64)[:-1]
        reg("yg", yg)
        reg("xg", xg)

        kx = 2 * math.pi * torch.fft.rfftfreq(self.Nx, d=self.Lx / self.Nx,
                                              dtype=torch.float64)
        ky = 2 * math.pi * torch.fft.fftfreq(self.Ny, d=self.Ly / self.Ny,
                                             dtype=torch.float64)
        KY, KX = torch.meshgrid(ky, kx, indexing="ij")
        K2 = KX ** 2 + KY ** 2
        reg("K2", K2)
        reg("Lapl", -K2)
        # the generators damp with k^8 + l^8, not (k^2+l^2)^4; kept as they are
        reg("Grad8", KX ** 8 + KY ** 8)
        self.register_buffer("iKX", (1j * KX).to(device=device, dtype=self.cdtype))
        self.register_buffer("iKY", (1j * KY).to(device=device, dtype=self.cdtype))

        inv_bt = torch.zeros_like(K2)
        inv_bt[K2 > 0] = -1.0 / (2.0 * K2[K2 > 0])
        reg("inv_bt", inv_bt)
        # inv_bc depends on the learnable kd, so only the mean-mode mask is fixed
        mean_mask = torch.ones_like(K2)
        mean_mask[0, 0] = 0.0
        reg("mean_mask", mean_mask)

        # unpaired Nyquist row/column, zeroed rather than half-counted
        nyq = torch.ones_like(K2)
        nyq[:, -1] = 0.0
        nyq[self.Ny // 2, :] = 0.0
        reg("nyq", nyq)

        self.My, self.Mx = 3 * self.Ny // 2, 3 * self.Nx // 2

        # ---- medida forcing (not used in the paper) -------------------------- #
        if forcing == "medida":
            reg("beta_y_unit", yg[:, None])

            ly = torch.fft.fftfreq(self.Ny, self.Ly / float(self.Ny) / 2.0 / math.pi,
                                   dtype=torch.float64)
            inv_ily = torch.zeros(self.Ny, dtype=torch.complex128)
            nz = ly != 0
            inv_ily[nz] = 1.0 / (1j * ly[nz].to(torch.complex128))
            self.register_buffer("inv_ily", inv_ily.to(device=device,
                                                       dtype=self.cdtype))

            width = self.Ly * 0.1
            d_wall = self.Ly / 2 - yg.abs()
            sponge = torch.where(
                d_wall < width,
                0.5 * (1.0 - torch.cos(math.pi * (width - d_wall) / width)),
                torch.zeros_like(d_wall))
            reg("sponge", sponge[:, None])

            xx, yy = torch.meshgrid(xg, yg, indexing="xy")
            bumps = torch.stack([
                torch.exp(-(xx - xc) ** 2 / 50.0 - (yy - yc) ** 2 / 50.0)
                for xc, yc in zip([0, -10, 0, 0], [0, -5, 20, -20])])
            reg("topo_basis", bumps)

    # -- coefficients, always current --------------------------------------- #

    def _p(self, name):
        return self.params[name]()

    @property
    def beta(self):
        return self._p("beta")

    @property
    def nu(self):
        return self._p("nu")

    @property
    def tau_f(self):
        return self._p("tau_f")

    @property
    def kd(self):
        return self._p("kd")

    @property
    def jac_scale(self):
        return self._p("jac_scale")

    @property
    def U(self):
        return self._p("U")

    @property
    def tau_d(self):
        return self._p("tau_d")

    @property
    def tau_s(self):
        return self._p("tau_s")

    @property
    def sigma(self):
        return self._p("sigma")

    @property
    def topo(self):
        return self._p("topo")

    @property
    def Q1y(self):
        r""":math:`\beta + k_d^2 U`, the upper-layer background PV gradient."""
        return self.beta + self.kd ** 2 * self.U

    @property
    def Q2y(self):
        r""":math:`\beta - k_d^2 U`, the lower-layer background PV gradient."""
        return self.beta - self.kd ** 2 * self.U

    def is_unstable(self):
        """Whether the shear is supercritical, i.e. ``Q1y`` and ``Q2y`` differ in sign."""
        return bool(self.Q1y * self.Q2y < 0)

    def physical_parameters(self):
        """Current coefficients as plain Python values, for logging."""
        out = {}
        for n in self.param_names:
            v = self._p(n).detach()
            out[n] = v.tolist() if v.numel() > 1 else float(v)
        return out

    def update_derived(self):
        """No-op; coefficients are read from their latents in :meth:`forward`."""
        return self

    def max_stable_dt(self, safety=0.9):
        """Explicit-RK4 step limit of the hyperviscous term.

        Returns ``safety * 2.78 / (nu * max(k^8 + l^8))``; advective CFL not included.
        """
        lam = float(self.nu.detach()) * float(self.Grad8.max())
        return float("inf") if lam == 0.0 else safety * 2.78 / lam

    # -- spectral helpers ----------------------------------------------------- #

    def _pad(self, fh):
        """Zero-pad a ``(..., Ny, Nx//2+1)`` half-spectrum onto the 3/2 grid."""
        h = self.Ny // 2
        out = fh.new_zeros(*fh.shape[:-2], self.My, self.Mx // 2 + 1)
        out[..., :h, : self.Nx // 2 + 1] = fh[..., :h, :]
        out[..., self.My - (self.Ny - h):, : self.Nx // 2 + 1] = fh[..., h:, :]
        return out

    def _trunc(self, fh):
        """Inverse of :meth:`_pad`."""
        h = self.Ny // 2
        out = fh.new_zeros(*fh.shape[:-2], self.Ny, self.Nx // 2 + 1)
        out[..., :h, :] = fh[..., :h, : self.Nx // 2 + 1]
        out[..., h:, :] = fh[..., self.My - (self.Ny - h):, : self.Nx // 2 + 1]
        return out

    def _nl(self, ah, bh):
        """Dealiased product of two fields given by their half-spectra."""
        a = torch.fft.irfft2(self._pad(ah), s=(self.My, self.Mx), norm="forward")
        b = torch.fft.irfft2(self._pad(bh), s=(self.My, self.Mx), norm="forward")
        return self._trunc(torch.fft.rfft2(a * b, norm="forward"))

    def _jac(self, psih, qh):
        r""":math:`J(\psi, q) = \psi_x q_y - \psi_y q_x`, dealiased."""
        return (self._nl(self.iKX * psih, self.iKY * qh)
                - self._nl(self.iKY * psih, self.iKX * qh))

    def invert(self, v1h, v2h):
        r"""PV -> streamfunction, diagonal in the barotropic/baroclinic modes.

        .. math::
            \hat\psi_{bt} = \frac{-(\hat v_1 + \hat v_2)}{2K^2}, \qquad
            \hat\psi_{bc} = \frac{-(\hat v_1 - \hat v_2)}{2(K^2 + 2k_d^2)}
        """
        inv_bc = -self.mean_mask / (2.0 * (self.K2 + 2.0 * self.kd ** 2))
        psi_bt = self.inv_bt * (v1h + v2h)
        psi_bc = inv_bc * (v1h - v2h)
        return psi_bt + psi_bc, psi_bt - psi_bc

    def _psi_R(self):
        """Jet streamfunction for the medida forcing."""
        sigma = self.sigma
        u_eq = (1.0 / torch.cosh(self.yg / sigma) ** 2
                - 1.0 / torch.cosh(self.yg[-1] / sigma) ** 2)
        psi_hat = torch.fft.fft(u_eq.to(self.cdtype)) * self.inv_ily
        return torch.real(torch.fft.ifft(psi_hat))[:, None]

    # -- vector field ---------------------------------------------------------- #

    def forward(self, t, x):
        """``dq/dt`` for a state ``x`` of shape ``(*batch, x_dim)``. ``t`` is ignored."""
        bs = x.shape[:-1]
        q = x.reshape(*bs, 2, self.Ny, self.Nx)
        q1, q2 = q[..., 0, :, :], q[..., 1, :, :]

        if self.forcing == "phillips":
            dq1h, dq2h = self._rhs_phillips(q1, q2)
        else:
            dq1h, dq2h = self._rhs_medida(q1, q2)

        if self.nyquist_mask:
            dq1h, dq2h = dq1h * self.nyq, dq2h * self.nyq

        dq1 = torch.fft.irfft2(dq1h, s=(self.Ny, self.Nx), norm="forward")
        dq2 = torch.fft.irfft2(dq2h, s=(self.Ny, self.Nx), norm="forward")
        return torch.stack((dq1, dq2), dim=-3).reshape(*bs, self.x_dim)

    def _rhs_phillips(self, q1, q2):
        """Uniform shear, doubly periodic. State is the PV anomaly."""
        q1h = torch.fft.rfft2(q1, norm="forward")
        q2h = torch.fft.rfft2(q2, norm="forward")
        psi1h, psi2h = self.invert(q1h, q2h)

        jac1 = self._jac(psi1h, q1h)
        jac2 = self._jac(psi2h, q2h)

        # mean-flow advection  -U_i dq_i/dx,  U_1 = +U/2, U_2 = -U/2
        half_U = self.U / 2.0
        adv1 = half_U * self.iKX * q1h
        adv2 = -half_U * self.iKX * q2h

        # background PV gradient  -Q_iy dpsi_i/dx
        pv1 = self.Q1y * self.iKX * psi1h
        pv2 = self.Q2y * self.iKX * psi2h

        # bottom Ekman drag, layer 2 only: -tau_f lap(psi_2) = +tau_f K^2 psi_2
        fric2 = self.tau_f * self.K2 * psi2h

        # hyperviscosity (part of the RHS; no integrating factor)
        hyp1 = self.nu * self.Grad8 * q1h
        hyp2 = self.nu * self.Grad8 * q2h

        js = self.jac_scale
        return (-js * jac1 - adv1 - pv1 - hyp1,
                -js * jac2 - adv2 - pv2 + fric2 - hyp2)

    def _rhs_medida(self, q1, q2):
        """Alternative medida forcing (not used in the paper)."""
        beta_y = self.beta * self.beta_y_unit
        R = (self.topo.reshape(-1, 1, 1) * self.topo_basis).sum(0)
        Rh = torch.fft.rfft2(R, norm="forward")
        kd2 = self.kd ** 2

        v1h = torch.fft.rfft2(q1 - beta_y, norm="forward")
        v2h = torch.fft.rfft2(q2 - beta_y - R, norm="forward")
        psi1h, psi2h = self.invert(v1h, v2h)
        psi1 = torch.fft.irfft2(psi1h, s=(self.Ny, self.Nx), norm="forward")
        psi2 = torch.fft.irfft2(psi2h, s=(self.Ny, self.Nx), norm="forward")

        vor1h = self.Lapl * psi1h - kd2 * (psi1h - psi2h)
        vor2h = self.Lapl * psi2h + kd2 * (psi1h - psi2h) + Rh
        jac1 = self._jac(psi1h, vor1h)
        jac2 = self._jac(psi2h, vor2h)

        betav1 = self.beta * self.iKX * psi1h
        betav2 = self.beta * self.iKX * psi2h

        forc1 = (psi1 - psi2 - self._psi_R()) * self.tau_d
        forc2 = -forc1
        sp = self.tau_s * self.sponge
        forc1 = forc1 - sp * (q1 - q1.mean(dim=-1, keepdim=True))
        forc2 = forc2 - sp * (q2 - q2.mean(dim=-1, keepdim=True))
        f1h = torch.fft.rfft2(forc1, norm="forward")
        f2h = torch.fft.rfft2(forc2, norm="forward")

        fric2h = -self.Lapl * psi2h * self.tau_f

        q1h = torch.fft.rfft2(q1, norm="forward")
        q2h = torch.fft.rfft2(q2, norm="forward")

        js = self.jac_scale
        return (-js * jac1 - betav1 + f1h - self.nu * self.Grad8 * q1h,
                -js * jac2 - betav2 + f2h + fric2h - self.nu * self.Grad8 * q2h)

    def extra_repr(self):
        learned = ", ".join(self.learned) if self.learned else "none"
        return (f"forcing={self.forcing!r}, Ny={self.Ny}, Nx={self.Nx}, "
                f"x_dim={self.x_dim}, learning=[{learned}]")

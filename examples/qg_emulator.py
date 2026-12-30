"""Residual U-Net emulator for two-layer QG, learned through the filter likelihood.

Builds a QGUNet wrapped as EmulatorForecastModel, which exposes the forecast-model
interface of the QG driver (no physical parameters, ``max_stable_dt() = inf``).
The zero-initialized head makes the untrained model the identity (persistence).
``--forecast_mode onestep`` (default) takes one Euler step per observation window,
reproducing ``QGUNet.forward`` exactly; ``ode`` RK4-integrates ``increment/dt``.
Normalisation buffers are fitted from the training span only.
"""
import math

import torch

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from torchEnKF import nn_templates_QG


# Learning-rate grid for the U-Net weights (separate from --lr_params).
LR_EMULATOR_GRID = [1e-3, 1e-4, 1e-5, 1e-6]


# ---- persistence-equivalent initializations ------------------------------- #
# With a zero-initialized head every body draw predicts exactly persistence, so
# tags r1..r10 give different weights with identical initial forecasts. Each tag
# maps to a fixed seed; the draw uses the CPU RNG before .to(device).
INIT_SEED_BASE = 20260912
INIT_TAGS = [f"r{i}" for i in range(1, 11)]


def init_seed(tag):
    """Seed for a named draw."""
    if tag not in INIT_TAGS:
        raise ValueError(f"unknown emulator init {tag!r}; expected one of "
                         f"{' '.join(INIT_TAGS)}")
    return INIT_SEED_BASE + INIT_TAGS.index(tag) + 1


def init_suffix(args):
    """Results-path suffix identifying the weight draw.

    '' (ambient RNG), '_emuinit<tag>', '_emuseed<n>' or '_emuinitfile'.
    """
    if getattr(args, "emulator_init_from", None):
        return "_emuinitfile"
    if getattr(args, "emulator_seed", None) is not None:
        return f"_emuseed{int(args.emulator_seed)}"
    tag = getattr(args, "emulator_init", None)
    return "" if tag is None else f"_emuinit{tag}"


def add_arguments(parser):
    """Add the emulator flags to the driver's parser (inert under --model coefficients)."""
    g = parser.add_argument_group(
        "emulator (--model emulator only)",
        "Learn a full U-Net surrogate for the QG propagator instead of the six "
        "physical coefficients. Ignored entirely when --model is 'coefficients'.")
    g.add_argument("--model", default="coefficients",
                   choices=["coefficients", "emulator"],
                   help="forecast model: 'coefficients' (QGTwoLayerLearnable) "
                        "or 'emulator' (residual U-Net)")
    g.add_argument("--forecast_mode", default="onestep",
                   choices=["onestep", "ode"],
                   help="'onestep': one Euler step per window (exact U-Net "
                        "map, adjoint off); 'ode': RK4 of increment/dt at --ode_step")
    g.add_argument("--lr_emulator", type=float, default=1e-4,
                   help=f"Adam learning rate for the U-Net weights. "
                        f"Grid: {LR_EMULATOR_GRID}")
    g.add_argument("--emulator_width", type=int, default=32,
                   help="channels at the finest level; level i has "
                        "width * 2**i, capped by --emulator_max_width")
    g.add_argument("--emulator_depth", type=int, default=3,
                   help="number of 2x downsamplings; Ny and Nx must be "
                        "divisible by 2**depth")
    g.add_argument("--emulator_init", default=None, choices=INIT_TAGS,
                   help="named persistence-equivalent weight draw "
                        "(default: ambient RNG)")
    g.add_argument("--emulator_seed", type=int, default=None,
                   help="explicit seed for the weight draw, overriding "
                        "--emulator_init")
    g.add_argument("--emulator_init_from", default=None,
                   help="path to an emulator_init.pt to load the initial "
                        "weights from")
    g.add_argument("--emulator_max_width", type=int, default=256)
    g.add_argument("--emulator_norm_groups", type=int, default=8)
    g.add_argument("--emulator_activation", default="silu",
                   choices=["silu", "gelu", "tanh"],
                   help="smooth activations give smoother gradients "
                        "through the filter")
    g.add_argument("--emulator_y_padding", default="circular",
                   choices=["circular", "replicate"],
                   help="'circular' matches the doubly periodic solver")
    g.add_argument("--no_emulator_coord_channel", action="store_true",
                   help="drop the static y-coordinate input channel")
    g.add_argument("--no_emulator_fit_norm", action="store_true",
                   help="skip fitting the normalisation buffers from the "
                        "training span")
    g.add_argument("--emulator_norm_samples", type=int, default=200,
                   help="training-span snapshots used to fit the "
                        "normalisation buffers")
    return parser


def emulator_fingerprint(args):
    """Emulator settings a ``--resume`` must agree with."""
    fp = dict(
        model="emulator",
        forecast_mode=args.forecast_mode,
        lr_emulator=args.lr_emulator,
        emulator_width=args.emulator_width,
        emulator_depth=args.emulator_depth,
        emulator_max_width=args.emulator_max_width,
        emulator_norm_groups=args.emulator_norm_groups,
        emulator_activation=args.emulator_activation,
        emulator_y_padding=args.emulator_y_padding,
        emulator_coord_channel=not args.no_emulator_coord_channel,
        emulator_fit_norm=not args.no_emulator_fit_norm,
        emulator_norm_samples=args.emulator_norm_samples,
    )
    # Init keys are added only when a specific draw was requested.
    if (args.emulator_init is not None or args.emulator_seed is not None
            or args.emulator_init_from):
        fp["emulator_init"] = args.emulator_init
        fp["emulator_init_seed"] = resolve_init(args)[0]
        fp["emulator_init_from"] = args.emulator_init_from
    return fp


def resolve_init(args):
    """Return ``(seed or None, source string)``; None means the ambient RNG."""
    if args.emulator_init_from:
        return None, f"file {args.emulator_init_from}"
    if args.emulator_seed is not None:
        return int(args.emulator_seed), f"seed {args.emulator_seed} (explicit)"
    if args.emulator_init is not None:
        s = init_seed(args.emulator_init)
        return s, f"{args.emulator_init} -> seed {s}"
    return None, "ambient RNG (--seed), as before"


class EmulatorForecastModel(nn_templates_QG.QGUNetVectorField):
    """QGUNetVectorField exposing the coefficient-model interface of the driver.

    Args:
        net: the QGUNet to wrap.
        dt: step the increment represents (the observation spacing for onestep).
    """

    # No physical coefficients.
    param_names = ()

    def physical_parameters(self):
        return {}

    def max_stable_dt(self):
        """No hyperviscosity, hence no step limit."""
        return math.inf

    def n_weights(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build(args, *, Ny, Nx, n_layers, t_obs_step, device, dtype, x_train=None,
          x_train_next=None, save_init_to=None, log=print):
    """Construct and report the emulator; returns an EmulatorForecastModel.

    x_train, x_train_next: training-span states and successors used to fit the
    normalisation. save_init_to: directory for emulator_init.pt (initial weights).
    """
    seed, source = resolve_init(args)

    def _make():
        return nn_templates_QG.QGUNet(
            Ny=Ny, Nx=Nx, n_layers=n_layers,
            width=args.emulator_width, depth=args.emulator_depth,
            max_width=args.emulator_max_width,
            norm_groups=args.emulator_norm_groups,
            activation=args.emulator_activation,
            coord_channel=not args.no_emulator_coord_channel,
            y_padding=args.emulator_y_padding,
        )

    if seed is None:
        # Ambient RNG.
        net = _make()
    else:
        # Seed the draw, then restore the global RNG so only the weights differ.
        rng = torch.get_rng_state()
        torch.manual_seed(seed)
        net = _make()
        torch.set_rng_state(rng)

    # Drawn on the CPU RNG, so the weights do not depend on the device.
    net = net.to(device=device, dtype=dtype)

    if args.emulator_init_from:
        sd = torch.load(args.emulator_init_from, map_location=device,
                        weights_only=False)
        sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
        missing, unexpected = net.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise ValueError(
                f"--emulator_init_from {args.emulator_init_from} does not match "
                f"this architecture: missing {list(missing)[:4]}, unexpected "
                f"{list(unexpected)[:4]}. The saved init was written for "
                f"different --emulator_width/--emulator_depth flags.")

    fitted = False
    if not args.no_emulator_fit_norm:
        if x_train is None:
            raise ValueError("fitting normalisation needs x_train; pass "
                             "--no_emulator_fit_norm to skip it")
        n = min(args.emulator_norm_samples, x_train.shape[0])
        net.fit_normalization(x_train[:n], x_next=(None if x_train_next is None
                                                   else x_train_next[:n]))
        fitted = True

    # dt is the step the increment represents (the observation window).
    dt = t_obs_step if args.forecast_mode == "onestep" else t_obs_step
    model = EmulatorForecastModel(net, dt=dt)

    # Check that the untrained emulator is exactly persistence.
    if x_train is not None:
        with torch.no_grad():
            probe = x_train[:2].to(device=device, dtype=dtype)
            if not torch.equal(net(probe), probe):
                raise RuntimeError(
                    "the untrained emulator is NOT the identity map, so this "
                    "draw does not start at persistence. QGUNet's output head "
                    "must be zero-initialised for the named-init replicates to "
                    "share one starting forecast.")

    n_w = model.n_weights()
    log(f"\nforecast model EMULATOR: QGUNet {n_layers}x{Ny}x{Nx}, width "
        f"{args.emulator_width}, depth {args.emulator_depth}, "
        f"{args.emulator_activation}, "
        f"{'circular' if args.emulator_y_padding == 'circular' else 'replicate'} "
        f"y-padding, coord channel "
        f"{'ON' if not args.no_emulator_coord_channel else 'OFF'}")
    log(f"              {n_w:,} trainable weights, against 6 coefficients in "
        f"--model coefficients")
    log(f"              zero-initialised head, so the UNTRAINED map is exactly "
        f"the identity -- forecast_rmse starts at the persistence RMSE and that "
        f"is the number to beat")
    log(f"weight draw    {source}")
    if seed is not None:
        log(f"              verified: this draw predicts persistence EXACTLY, "
            f"same as every other tag. Only the body differs, so a set of tags "
            f"measures optimization-path spread, not starting-skill spread.")
    if fitted:
        log(f"normalisation fitted from {n} TRAINING-span snapshots "
            f"(never val/test); buffers ride in the checkpoint")
    else:
        log("normalisation NOT fitted (--no_emulator_fit_norm): identity "
            "transform, which in practice does not train")

    # Save the initial weights (reload with --emulator_init_from).
    if save_init_to:
        os.makedirs(save_init_to, exist_ok=True)
        path = os.path.join(save_init_to, "emulator_init.pt")
        torch.save(dict(state_dict={k: v.detach().cpu()
                                    for k, v in net.state_dict().items()},
                        seed=seed, source=source,
                        emulator_init=args.emulator_init,
                        width=args.emulator_width, depth=args.emulator_depth,
                        max_width=args.emulator_max_width,
                        norm_groups=args.emulator_norm_groups,
                        activation=args.emulator_activation,
                        y_padding=args.emulator_y_padding,
                        coord_channel=not args.no_emulator_coord_channel,
                        n_layers=n_layers, Ny=Ny, Nx=Nx),
                   path)
        log(f"              init saved to {path} "
            f"(reload with --emulator_init_from)")
    return model


def forecast_settings(args, t_obs_step, log=print):
    """Return ``(ode_method, ode_step, ode_options, use_adjoint)`` for the emulator."""
    if args.forecast_mode == "onestep":
        # One Euler step per window reproduces QGUNet.forward exactly.
        nn_templates_QG.require_onestep_grid(
            t_obs_step=t_obs_step, ode_step=t_obs_step, ode_method="euler")
        log(f"forecast mode ONESTEP: one Euler step of {t_obs_step:g} per "
            f"window == QGUNet.forward exactly (same graph, same gradients)")
        log(f"              adjoint FORCED OFF: with a single step there is "
            f"nothing for the backward ODE to buy and direct backprop is exact")
        return "euler", t_obs_step, dict(step_size=t_obs_step), False

    n_sub = t_obs_step / args.ode_step
    log(f"forecast mode ODE: RK4 of increment/dt at --ode_step "
        f"{args.ode_step:g}, {n_sub:.0f} sub-steps per window")
    log(f"              NOTE this is NOT the map QGUNet.forward defines -- four "
        f"net evaluations per interval, mixed. A different model.")
    return "rk4", args.ode_step, dict(step_size=args.ode_step), not args.no_adjoint

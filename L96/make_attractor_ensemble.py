import os
import sys
sys.path.append(os.getcwd()) # Fix Python path

from torchEnKF import nn_templates

import random
import argparse
import numpy as np
import torch
from torchdiffeq import odeint

# Push an ensemble drawn from the AD-EnKF initial distribution, N(0, 25 I), through the true
# L96 model until it is on the attractor, then record n_samples states at t_obs_step spacing.

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--x_dim", type = int, default = 40)
    parser.add_argument("--N_ensem", type = int, default = 100)
    parser.add_argument("--t_obs_step", type = float, default = 0.05)
    parser.add_argument("--t_spinup", type = float, default = 120., help = "time units integrated before sampling")
    parser.add_argument("--n_samples", type = int, default = 1000)
    parser.add_argument("--seed", type = int, default = 43)
    parser.add_argument("--out", type = str, default = "data/L96/l96_attractor_dx40_N100.pt")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    ######### Define reference model #########
    x_dim = args.x_dim
    true_coeff = torch.tensor([8., 0., 0., -1, 0., 0., 0., 0., 0., 0., 0., -1., 0., 0., 0., 0., 1., 0.], device=device)
    true_ode_func = nn_templates.Lorenz96_dict_param(true_coeff, device, x_dim).to(device)
    ode_options = dict(step_size=args.t_obs_step)

    ######### Initial ensemble: same as the AD-EnKF init (init_m = 0, init_C = 25 I) #########
    init_m = torch.zeros(x_dim)
    X0 = torch.distributions.MultivariateNormal(init_m, covariance_matrix=25 * torch.eye(x_dim)).sample((args.N_ensem,)).to(device)

    with torch.no_grad():
        ######### Spin-up onto the attractor #########
        X_spun = odeint(true_ode_func, X0, torch.tensor([0., args.t_spinup], device=device), method='rk4', options=ode_options)[1]

        ######### Sample on the attractor #########
        t_samples = args.t_spinup + args.t_obs_step * torch.arange(1, args.n_samples + 1, device=device)
        t_all = torch.cat((torch.tensor([args.t_spinup], device=device), t_samples))
        X = odeint(true_ode_func, X_spun, t_all, method='rk4', options=ode_options)[1:]  # Shape: (n_samples, N_ensem, x_dim)

    X = X.cpu()
    print(f"samples: {tuple(X.shape)}  mean {X.mean():.3f}  std {X.std():.3f}  min {X.min():.2f}  max {X.max():.2f}")
    print(f"per-member time-mean energy (should cluster): {(0.5 * (X**2).sum(-1)).mean(0)[:8].numpy().round(1)}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"X": X,  # (n_samples, N_ensem, x_dim)
                "X0": X0.cpu(),
                "t": t_samples.cpu(),
                "true_coeff": true_coeff.cpu(),
                "args": vars(args)}, args.out)
    print(f"saved to {args.out}")

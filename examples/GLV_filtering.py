import numpy as np
from tqdm import tqdm
import os
import sys
sys.path.append(os.getcwd()) # Fix Python path

from torchEnKF import da_methods_hybrid as da_methods
from torchEnKF import nn_templates, noise, misc
from examples import generate_data_ht as generate_data
from examples import utils

import random
import torch

from torchdiffeq import odeint
import argparse
import pickle

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print(f"device: {device}")

def observe_fraction_deterministic(arr, fraction):
    """ ChatGPT generated
    Observes a fixed fraction of elements deterministically from the array.
    E.g., if fraction=0.6, observes 2 out of every 3 elements in a regular pattern.

    Parameters:
        arr (np.ndarray): Input array (1D or 2D).
        fraction (float): Fraction of elements to observe (0 < fraction <= 1).

    Returns:
        observed (np.ndarray): Boolean mask of observed elements (same shape as arr).
    """
    assert 0 < fraction <= 1, "Fraction must be in (0, 1]"

    arr = np.asarray(arr)
    flat_len = arr.size

    # Determine the group size and number of observed per group
    for group_size in range(1, 1000):  # try increasing group sizes until we match the fraction well
        obs_per_group = int(round(group_size * fraction))
        if np.isclose(obs_per_group / group_size, fraction, atol=1e-2):
            break
    else:
        raise ValueError("Could not find a suitable group size for fraction.")

    # Create repeated pattern of 1s (observe) and 0s (mask)
    pattern = np.array([1] * obs_per_group + [0] * (group_size - obs_per_group))
    repeated = np.tile(pattern, (flat_len + group_size - 1) // group_size)[:flat_len]

    # Reshape to original shape
    return repeated.reshape(arr.shape).astype(bool)

seed = 40
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--x_dim", type = int, default = 300)
    parser.add_argument("--time_varying_H", type = bool, default = False)
    parser.add_argument("--dydx", type = float, help = "Proportion of observed states", default = 1)
    parser.add_argument("--t_obs_step", type = float, default = 0.05)
    parser.add_argument("--n_obs", type = int, default = 500)
    parser.add_argument("--tapering", type = float, default = None, help ="tapering radius for EnKF")
    parser.add_argument("--coef_noise_param", type = float, default = 0.1, help = "Choices are [0.7, 0.8, 0.9, 1.0, 1.1]")
    parser.add_argument("--sim_num", type = int, help = "id of simulation number to run, choices: [0,1,2,3,4]", default = 0)
    parser.add_argument("--cov_inflation", type = float, default = None, help = "Covariance inflation for EnKF")
    parser.add_argument("--p", type = int, default = None, help = "initilaize B as a (d_x, p) size matrix")
    parser.add_argument("--alpha", type = float, default = None)
    parser.add_argument("--method", type = str, help = " '3DVar' or 'EnKF' ")

    parser.add_argument("--time_varying_H_enkf", type = bool, default = False)
    parser.add_argument("--dydx_enkf", default = 1.0, type = float)
    parser.add_argument("--N_ensem_filter", type = int,default = 50, help = "ensemble size for the test filter")
    parser.add_argument("--use_true_model", type = bool, default = False)
    parser.add_argument("--cov_infl_filter", type = float, default = 0)
    parser.add_argument("--use_init_model", type = bool, default = False)
    parser.add_argument("--taper_filter", type = float, default = None)
    
    args = parser.parse_args()
    
    if args.p is None and (args.method == "3DVar" and not(args.learn_K)) or args.method == "Ens3DVar":
        args.p = args.x_dim

    ######### Define reference model #########
    x_dim = args.x_dim

    true_coeff = 0.1
    # initialize A matrix
    A_true = nn_templates.construct_A_init(N = x_dim,s = true_coeff, device = device)
    # initialize equilibrium points
    xstar_latent_true = torch.load(f"initial_coefs/GLV/xstar_latent_true_dx{x_dim}.pt").to(device)  
    true_ode_func = nn_templates.GLV(A = A_true, xstar_latent = xstar_latent_true, N = x_dim, device = device)


    t_obs_step = args.t_obs_step
    dt_solver = 0.05

    with torch.no_grad():
        x0 = torch.ones(x_dim).to(device) 

    ######### Generate data from the reference model #########
    t0 = 0.
    n_obs = args.n_obs
    t_obs = t_obs_step * torch.arange(1, n_obs+1).to(device)
    model_Q_true = None  # No noise in dynamics

    r = 0.05
    if args.time_varying_H_enkf:
        # time varying H  
        y_dim = int(args.dydx_enkf*x_dim)      
        indices = []
        for t in range(n_obs):
            indices_t = np.random.choice(range(x_dim), size=y_dim, replace=False)  # randomly sample indices to observe
            indices_t.sort() # sort the indices
            indices.append(indices_t)

        H_true = [torch.eye(x_dim)[indices[t]] for t in range(n_obs)]
        true_obs_func = [nn_templates.Linear(x_dim, y_dim, H=H_true[t]).to(device) for t in range(n_obs)]
        noise_R_true = [noise.AddGaussian(y_dim, torch.tensor(r), param_type='scalar').to(device) for t in range(n_obs)]# Gaussian observation noise with std 1
    else:
        indices = np.arange(x_dim)[observe_fraction_deterministic(np.arange(x_dim),args.dydx_enkf )] 
        y_dim = len(indices)
        H_true = torch.eye(x_dim)[indices]
        true_obs_func = nn_templates.Linear(x_dim, y_dim, H=H_true).to(device)  # Observe every coordinates
        noise_R_true = noise.AddGaussian(y_dim, torch.tensor(r), param_type='scalar').to(device)  # Gaussian observation noise with std 1
    with torch.no_grad():
        x_truth, y_obs = generate_data.generate(true_ode_func, true_obs_func, t_obs, x0, model_Q_true, noise_R_true, device=device,
                                                ode_method='rk4', ode_options=dict(step_size=dt_solver), tqdm=tqdm, time_varying_obs=args.time_varying_H_enkf)

    y_obs = torch.abs(y_obs)


    N_ensem =  args.N_ensem_filter 
    init_m = torch.ones(x_dim, device=device)

    if args.use_true_model:
        learned_ode_func = true_ode_func 
    elif args.use_init_model:
        xstar_latent_init = torch.load(f"initial_coefs/GLV/xstar_latent_dx{x_dim}_coef{args.sim_num}.pt")
        A_param_init = torch.load(f"initial_coefs/GLV/A_params_cn{args.coef_noise_param}sim{args.sim_num}.pt")
        ##################################################################################
        learned_ode_func = nn_templates.GLV_new(A_param_init, xstar_latent = xstar_latent_init, N = x_dim, device = device)
        print("r error: ", torch.abs(learned_ode_func.r - true_ode_func.r).mean().item())
    else:
        dydx = 0.5
        
        if args.method == "EnKF":
            with open(f"results3/hyperparams/GLV/enkf_dydx_sim0.pkl", "rb") as f: # 'wb' for write binary
                params_Q = pickle.load(f)
            folder = f"results3/GLV_dydx/GLV_EnKF_pNone_infl1.1_lrinfl{params_Q[dydx][2]}_N300_alphaNone_lralphaNone_dx300_varyHTrue_dydx0.5_L20_epochs40_learnKFalse_taperNone_lrtaperNone_clipgradFalse_lrcorr{params_Q[dydx][0]}_lrKNone_lrBNone_lrQ{params_Q[dydx][1]}_cn0.1_sim0"
            trained_model_weights = torch.load(f"{folder}/learned_model.pt")
            learned_ode_func = nn_templates.GLV_new(trained_model_weights['A_learnable'], xstar_latent = trained_model_weights['x_star_latent'], N = x_dim, device = device)
            Q_learned = torch.load(folder + '/Q.pt').to(device)
            learned_model_Q = noise.AddGaussian(args.x_dim, misc.softplus(Q_learned), 'diag').to(device)
        else:
            with open(f"results3/hyperparams/GLV/ens3dvar_dydx_sim2.pkl", "rb") as f: # 'wb' for write binary
                params_ens = pickle.load(f)
            folder = f"results3/GLV_dydx/GLV_Ens3DVar_p300_infl1.05_lrinflNone_N300_alpha0.5_lralpha{params_ens[dydx][3]}_dx300_varyHTrue_dydx{dydx}_L20_epochs40_learnKFalse_taperNone_lrtaperNone_clipgradFalse_lrcorr{params_ens[dydx][0]}_lrKNone_lrB{params_ens[dydx][1]}_lrQ{params_ens[dydx][2]}_cn0.1_sim2"
            trained_model_weights = torch.load(f"{folder}/learned_model.pt")
            learned_ode_func = nn_templates.GLV_new(trained_model_weights['A_learnable'], xstar_latent = trained_model_weights['x_star_latent'], N = x_dim, device = device)
            learned_ode_func.load_state_dict(torch.load(folder + "/learned_model.pt"))
            C = torch.load(folder +'/C.pt').to(device) + torch.eye(x_dim).to(device)*1e-5
            B_weight = torch.linalg.cholesky(C)
            B = torch.nn.Linear(x_dim, x_dim, bias=False).to(device) # initialize B
            with torch.no_grad():
                B.weight.copy_(B_weight.to(device)) # set B = I
            Q_learned = torch.load(folder + '/Q.pt').to(device)
            learned_model_Q = noise.AddGaussian(args.x_dim, misc.softplus(Q_learned), 'diag').to(device)
            
        


    init_C_param = noise.AddGaussian(x_dim, 1 * torch.eye(x_dim), 'full').to(device)
    learned_model_Q = None
    
    if not(args.taper_filter is None):
        localization_radius = args.taper_filter
        taper = da_methods.construct_Gaspari_Cohn(localization_radius, x_dim, device)
    else:
        taper = None
    
    if args.method == "EnKF":
        X, res, log_likelihood = da_methods.EnKF(learned_ode_func, true_obs_func, t_obs, y_obs, N_ensem, init_m, init_C_param, learned_model_Q,
                                                 noise_R_true,device, save_filter_step={'mean'}, ode_options=dict(step_size=dt_solver), 
                                                 adjoint_options=dict(step_size=dt_solver), localization_radius=args.taper_filter, 
                                                 tqdm=tqdm, time_varying_obs= args.time_varying_H_enkf, var_inflation = args.cov_infl_filter, 
                                                 taper = taper, example = "GLV")
    else: # Ens3DVar
        X, res, log_likelihood = da_methods.ens3DVar(learned_ode_func, true_obs_func,
                            t_obs, y_obs, N_ensem, init_m, init_C_param, learned_model_Q, noise_R_true, args.alpha, device,
                            save_filter_step={'mean'},ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), 
                            tqdm=None, time_varying_obs= args.time_varying_H_enkf, var_inflation = args.cov_infl_filter, B = B.weight,  
                            taper = taper, example = "GLV")
        
    
    print(f"log-likelihood estimate: {log_likelihood}")
    burn_in = n_obs // 5
    print(f"Filter accuracy (RMSE): {torch.sqrt(utils.mse_loss(res['mean'][burn_in:], x_truth[burn_in:]))}")
    
    filter_rmse = torch.sqrt(utils.mse_loss(res['mean'][burn_in:], x_truth[burn_in:]))
    res_folder = f"results3/GLV_alpha_infl/{args.method}"
    os.makedirs(res_folder, exist_ok = True)

    torch.save(filter_rmse.detach().cpu(),res_folder + f"/filter_rmse_taper{args.tapering}infl{args.cov_infl_filter}_xdim{args.x_dim}_alpha{args.alpha}.pt")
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

from l96_correction_demo_hybrid import observe_fraction_deterministic
import argparse

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# device="cpu"
print(f"device: {device}")


seed = 40
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--x_dim", type = int, default = 40)
    parser.add_argument("--time_varying_H", type = bool, default = False)
    parser.add_argument("--dydx", type = float, help = "Proportion of observed states", default = 1)
    parser.add_argument("--t_obs_step", type = float, default = 0.05)
    parser.add_argument("--n_obs", type = int, default = 1500)
    parser.add_argument("--tapering", type = float, default = None, help ="tapering radius for EnKF")
    parser.add_argument("--coef_noise_param", type = float, default = 1.0, help = "Choices are [0.7, 0.8, 0.9, 1.0, 1.1]")
    parser.add_argument("--sim_num", type = int, help = "id of simulation number to run, choices: [0,1,2,3,4]", default = 0)
    parser.add_argument("--folder_name", help = "name of folder for experiments")
    parser.add_argument("--cov_inflation", type = float, default = None, help = "Covariance inflation for EnKF")
    parser.add_argument("--cov_mixing", type = float, default = None)

    parser.add_argument("--method", type = str, help = " 'Ens3DVar' or 'EnKF' ")
    parser.add_argument("--filter_w_truth", type = bool, default = False)
    parser.add_argument("--time_varying_H_enkf", type = bool, default = False)
    parser.add_argument("--dydx_enkf", default = 1.0, type = float)
    args = parser.parse_args()

    ######### Define reference model #########
    x_dim = args.x_dim
    # load in true dynamics
    true_F = 8.
    true_coeff = torch.tensor([8., 0., 0., -1, 0., 0., 0., 0., 0., 0., 0., -1., 0., 0., 0., 0., 1., 0.], device=device)
    true_ode_func = nn_templates.Lorenz96_dict_param(true_coeff, device, x_dim).to(device)


    t_obs_step = args.t_obs_step

    ######### Warmup: Draw an initial point x0 from the L96 limit cycle. Can be ignored for problems with a smaller scale. #########
    with torch.no_grad():
        x0_warmup = torch.distributions.MultivariateNormal(torch.zeros(x_dim), covariance_matrix=50 * torch.eye(x_dim)).sample().to(device)
        t_warmup = torch.tensor([0., 120.]).to(device)
        x0 = odeint(true_ode_func, x0_warmup, t_warmup, method='rk4', options=dict(step_size=t_obs_step))[1]  # Shape (x_dim,)


    ######### Generate data from the reference model #########
    t0 = 0.
    n_obs = args.n_obs
    t_obs = t_obs_step * torch.arange(1, n_obs+1).to(device)
    model_Q_true = None  # No noise in dynamics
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
        noise_R_true = [noise.AddGaussian(y_dim, torch.tensor(1.), param_type='scalar').to(device) for t in range(n_obs)]# Gaussian observation noise with std 1
    else:
        indices = np.arange(x_dim)[observe_fraction_deterministic(np.arange(x_dim),args.dydx_enkf )] 
        y_dim = len(indices)
        H_true = torch.eye(x_dim)[indices]
        true_obs_func = nn_templates.Linear(x_dim, y_dim, H=H_true).to(device)  # Observe every coordinates
        noise_R_true = noise.AddGaussian(y_dim, torch.tensor(1.), param_type='scalar').to(device)  # Gaussian observation noise with std 1
    with torch.no_grad():
        x_truth, y_obs = generate_data.generate(true_ode_func, true_obs_func, t_obs, x0, model_Q_true, noise_R_true, device=device,
                                                ode_method='rk4', ode_options=dict(step_size=t_obs_step), tqdm=tqdm, time_varying_obs=args.time_varying_H_enkf)


    ########## Run EnKF with the reference model, compute log-likelihood and gradient #########
    N_ensem =  25
    init_m = torch.zeros(x_dim, device=device)

    # load in the learned model
    if args.filter_w_truth:
        learned_ode_func = true_ode_func
        learned_model_Q = None
    else:

        init_coeff = torch.load(f"initial_coefs/coef_{args.coef_noise_param}_sim{args.sim_num}.pt").to(device)
        learned_ode_func = nn_templates.Lorenz96_correction(init_coeff, x_dim).to(device)
        if args.method == "EnKF":
            params_newQ ={0.1: [0.01, 0.1, 0.001], 0.2: [0.01, 0.1, 0.01], 0.3: [0.01, 0.1, 0.01], 0.4: [0.001, 0.1, 0.01], 0.5: [0.01, 0.1, 0.01], 0.6: [0.001, 0.1, 0.01], 0.7: [0.01, 0.1, 0.01], 0.8: [0.01, 0.1, 0.01], 0.9: [0.01, 0.1, 0.01]}
            dydx = 0.6
            
            folder = f"results3/dydx/L96_EnKF_pNone_infl1.1_lrinfl{params_newQ[dydx][2]}_N25_alphaNone_lralphaNone_dx200_varyHFalse_dydx{dydx}_L20_epochs40_learnKFalse_taper5.0_lrtaperNone_clipgradFalse_lrcorr{params_newQ[dydx][0]}_lrKNone_lrBNone_lrQ{params_newQ[dydx][1]}_cn1.0_sim0"


            
            # load coefficients
            learned_ode_func.load_state_dict(torch.load(folder + "/learned_model.pt"))
    
            # load Q model 
            Q_learned = torch.load(folder + '/Q.pt').to(device)
    
            learned_model_Q = noise.AddGaussian(args.x_dim, misc.softplus(Q_learned), 'diag').to(device)
        else: # Ens3DVar
            folder = "results3/dydx/L96_Ens3DVar_p200_infl1.05_lrinflNone_N25_alpha0.5_lralpha0.01_dx200_varyHFalse_dydx0.6_L20_epochs40_learnKFalse_taper5.0_lrtaperNone_clipgradFalse_lrcorr0.01_lrKNone_lrB0.01_lrQ0.1_cn1.0_sim0"
            learned_ode_func.load_state_dict(torch.load(folder + "/learned_model.pt"))
            C = torch.load(folder +'/C.pt').to(device)
            B_weight = torch.linalg.cholesky(C)
            B = torch.nn.Linear(x_dim, x_dim, bias=False).to(device) # initialize B
            with torch.no_grad():
                B.weight.copy_(B_weight.to(device)) # set B = I
            Q_learned = torch.load(folder + '/Q.pt').to(device)#*torch.eye(args.x_dim).to(device)
    
            learned_model_Q = noise.AddGaussian(args.x_dim, misc.softplus(Q_learned), 'diag').to(device)
            
        
    localization_radius = args.tapering
    softplus = torch.nn.Softplus(beta = 1)
    locr_latent = torch.nn.Parameter(torch.tensor(localization_radius).to(device),requires_grad = False)
    taper = da_methods.construct_Gaspari_Cohn(softplus(locr_latent), x_dim, device)

    init_C_param = noise.AddGaussian(x_dim, 25 * torch.eye(x_dim), 'full').to(device)
    
    print(y_obs.shape)
    if args.method == "EnKF":
        X, res, log_likelihood = da_methods.EnKF(learned_ode_func, true_obs_func, t_obs, y_obs, N_ensem, init_m, init_C_param, learned_model_Q, 
                                                 noise_R_true,device, save_filter_step={'mean'}, ode_options=dict(step_size=t_obs_step), 
                                                 adjoint_options=dict(step_size=t_obs_step), taper = taper, 
                                                 tqdm=tqdm, time_varying_obs= args.time_varying_H_enkf, var_inflation = args.cov_inflation, example = "L96")
    else: # Ens3DVar
        X, res, log_likelihood = da_methods.ens3DVar(learned_ode_func, true_obs_func, t_obs, y_obs, N_ensem, init_m, init_C_param,
                                                               learned_model_Q, noise_R_true, args.cov_mixing, device,
                                                               save_filter_step={'mean'}, ode_options=dict(step_size=t_obs_step),
                                                               adjoint_options=dict(step_size=t_obs_step), tqdm=tqdm, 
                                                               time_varying_obs = args.time_varying_H_enkf,  
                                                               var_inflation = 1.05, B = B.weight, taper = taper, example = "L96")
    
    print(f"log-likelihood estimate: {log_likelihood}")
    res_folder = f"results3/l96_taper_infl/{args.method}"
    os.makedirs(res_folder, exist_ok = True)

    burn_in = n_obs // 5
    print(f"Filter accuracy (RMSE): {torch.sqrt(utils.mse_loss(res['mean'][burn_in:], x_truth[burn_in:]))}")
    filter_rmse = torch.sqrt(utils.mse_loss(res['mean'][burn_in:], x_truth[burn_in:]))

    
    if args.filter_w_truth:
        torch.save(1/args.n_obs*log_likelihood.detach().cpu(),res_folder + f"/ll_taper{args.tapering}infl{args.cov_inflation}filterwtruth{args.filter_w_truth}_xdim{args.x_dim}_alpha{args.cov_mixing}.pt")
        torch.save(filter_rmse.detach().cpu(),res_folder + f"/filter_rmse_taper{args.tapering}infl{args.cov_inflation}filterwtruth{args.filter_w_truth}_xdim{args.x_dim}_alpha{args.cov_mixing}.pt")
    else:
        torch.save(1/args.n_obs*log_likelihood.detach().cpu(),res_folder + f"/{args.method}_ll_taper{args.tapering}infl{args.cov_inflation}filterwtruth{args.filter_w_truth}_alpha{args.cov_mixing}.pt")
        torch.save(filter_rmse.detach().cpu(),res_folder + f"/{args.method}_filter_rmse_taper{args.tapering}infl{args.cov_inflation}filterwtruth{args.filter_w_truth}_alpha{args.cov_mixing}.pt")
    
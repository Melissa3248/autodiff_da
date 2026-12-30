import numpy as np
import pickle
import torch 
import os
import sys
sys.path.append(os.getcwd()) # Fix Python path

import random
import utils
import argparse
from tqdm import tqdm
from examples import generate_data_ht as generate_data
from torchEnKF import nn_templates, noise, misc
from torchEnKF import da_methods_LL as da_methods
import warnings
from torchEnKF.nn_templates import construct_AB
import os

torch.set_printoptions(precision=6)
# To ignore all warnings
warnings.filterwarnings("ignore")


def inv_softplus(x):
    return (torch.exp(x) - 1).log()

if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")


    seed = 43
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    parser = argparse.ArgumentParser()

    parser.add_argument("--x_dim", type = int, default = 6)
    parser.add_argument("--t_obs_step", type = float, default = 10.)
    parser.add_argument("--n_obs", type = int, default =1500)
    parser.add_argument("--cov_inflation", type = float)
    parser.add_argument("--alpha", type = float)
    parser.add_argument("--method", type = str)

    args = parser.parse_args()

    sim = 0
    x_dim = args.x_dim
    t0 = 0.
    t_obs_step = args.t_obs_step
    n_obs = args.n_obs 
    t_obs = t_obs_step * torch.arange(1, n_obs+1).to(device)
    model_Q_true = None  # No noise in dynamics
    r = 0.1


    indices = range(3)
    y_dim = len(indices)
    H_true = torch.eye(x_dim)[indices].to(device)
    true_obs_func = nn_templates.Linear(x_dim, y_dim, H=H_true).to(device)  # Observe every coordinates
    noise_R_true = noise.AddGaussian(y_dim, torch.tensor(r), param_type='scalar').to(device)  # Gaussian perturbation with std 1
    init_C_param = noise.AddGaussian(x_dim, torch.tensor([0.1,0.1,0.1, 0.01, 0.01, 0.01]).to(device)* torch.eye(x_dim).to(device), 'full').to(device)
    

    true_omega = 0.00113  
    true_omega_latent = inv_softplus(torch.tensor(true_omega))
    true_ode_func = nn_templates.CH_equations(omega_latent=true_omega_latent, device = device)
    dt_solver = t_obs_step
    
    x0 = torch.tensor([
        1.0,     # x = 100 m radial offset
        0.5,       # y = 0 m
        1.0,       # z = 0 m
        -2.5 * 0.0011 * 0.5,       # xdot = -0.165 m/s
        -0.5 * 0.0011 * 0.5,  # ydot ≈ -0.165 m/s
        -2.5 * 0.0011 * 0.5        # zdot = -0.165 m/s
        ]).to(device)
    with torch.no_grad():
        noise_scale = torch.tensor([0.1,0.1,0.1, 0.01, 0.01, 0.01]).to(device)
        test_size = 1
        x0_test = x0 + torch.randn((test_size,x_dim)).to(device)* noise_scale

    init_m = x0_test.squeeze()


    with torch.no_grad():
        x_truth_test, y_obs_test = generate_data.generate(true_ode_func, true_obs_func, t_obs, 
                                                          x0.unsqueeze(0), model_Q_true, noise_R_true, device=device,
                                                          ode_method='rk4', ode_options=dict(step_size=dt_solver), 
                                                          tqdm=tqdm, time_varying_obs=False) # Shape: (n_obs, test_size, y_dim)
    

    with open("results3/hyperparams/CW/enkf_cns_sim0.pkl", 'rb') as file:
        params_Q = pickle.load(file)
    with open("results3/hyperparams/CW/ens3dvar_cns_sim0.pkl", 'rb') as file:
        params_ens = pickle.load(file)

    cns = [0.01]
    
    for cn in cns:
        #pass
        #################################
        # EnKF
        #################################
        if args.method == "EnKF":
            folder = f'results3/CW_cn/CW_EnKF_pNone_infl1.1_lrinfl{params_Q[cn][2]}_N25_alphaNone_lralphaNone_dx6_varyHFalse_dydx1_L20_epochs40_learnKFalse_taperNone_lrtaperNone_clipgradFalse_lrcorr{params_Q[cn][0]}_lrKNone_lrBNone_lrQ{params_Q[cn][1]}_cn{cn}_'+ f'sim{sim}_dtstep10.0_r0.1'
            print("EnKF")
            enkf_omega = torch.load(folder + '/omega.pt').to(device)
            enkf_omega_latent = inv_softplus(torch.tensor(enkf_omega))
            learned_ode_func = nn_templates.CH_equations(omega_latent=enkf_omega_latent, device = device)
            learned_ode_func.omega.retain_grad()

            Q_learned = torch.load(folder + '/Q.pt').to(device)
    
            learned_model_Q = noise.AddGaussian(args.x_dim, misc.softplus(Q_learned), 'diag').to(device)
            N_ensem = 25
            
            _, res, log_likelihood = da_methods.EnKF(learned_ode_func, true_obs_func, t_obs, y_obs_test,
                                                    N_ensem, init_m, init_C_param, learned_model_Q, noise_R_true, device, init_X= x0_test,
                                                    save_filter_step={'mean'}, ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), localization_radius=None, tqdm=None, 
                                                    time_varying_obs = False, var_inflation = args.cov_inflation, taper = None, example = "CW")
        else:
            #################################
            # Ens3DVar
            #################################
            folder = f'results3/CW_cn/CW_Ens3DVar_p6_infl1.05_lrinflNone_N25_alpha0.5_lralpha{params_ens[cn][3]}_dx6_varyHFalse_dydx1_L20_epochs40_learnKFalse_taperNone_lrtaperNone_clipgradFalse_lrcorr{params_ens[cn][0]}_lrKNone_lrB{params_ens[cn][1]}_lrQ{params_ens[cn][2]}_cn{cn}_' + f'sim{sim}_dtstep10.0_r0.1'
            print("Ens3DVar")
            ens3dvar_omega = torch.load(folder + '/omega.pt').to(device)
            ens3dvar_omega_latent = inv_softplus(torch.tensor(ens3dvar_omega))
            learned_ode_func = nn_templates.CH_equations(omega_latent=ens3dvar_omega_latent, device = device)
            learned_ode_func.omega.retain_grad()
            N_ensem = 25
            C = torch.load(folder +'/C.pt').to(device)
            B_weight = torch.linalg.cholesky(C)
            B = torch.nn.Linear(x_dim, x_dim, bias=False).to(device) # initialize B
            with torch.no_grad():
                B.weight.copy_(B_weight.to(device)) # set B = I
            Q_learned = torch.load(folder + '/Q.pt').to(device)
    
            learned_model_Q = noise.AddGaussian(args.x_dim, misc.softplus(Q_learned), 'diag').to(device)

            _, res, log_likelihood = da_methods.ens3DVar(learned_ode_func, true_obs_func, t_obs, y_obs_test, N_ensem, init_m, init_C_param, learned_model_Q, noise_R_true, args.alpha, device,init_X= x0_test,
                                                    save_filter_step={'mean'}, ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), tqdm=None, time_varying_obs = False,  var_inflation = 1.05,
                                                    B = B.weight, taper = None, example = "CW")

    res_folder = f"results3/CW_alpha_infl/{args.method}"
    os.makedirs(res_folder, exist_ok = True)

    burn_in = n_obs // 5
    print(f"Filter accuracy (RMSE): {torch.sqrt(utils.mse_loss(res['mean'][burn_in:], x_truth_test[burn_in:]))}")
    filter_rmse = torch.sqrt(utils.mse_loss(res['mean'][burn_in:], x_truth_test[burn_in:]))
    torch.save(filter_rmse.detach().cpu(),res_folder + f"/{args.method}_infl{args.cov_inflation}_alpha{args.alpha}.pt")

    
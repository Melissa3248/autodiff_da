from tqdm import tqdm
import os
import sys
sys.path.append(os.getcwd()) # Fix Python path

from torchEnKF import da_methods_hybrid as da_methods
from torchEnKF import nn_templates, noise
from examples import generate_data_ht as generate_data
from examples import utils

import random
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchdiffeq import odeint
import time
import argparse
import sys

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

if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # device="cpu"
    print(f"device: {device}")


    seed = 43
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    parser = argparse.ArgumentParser()
    parser.add_argument("--N_ensem", type = int, default = 50)
    parser.add_argument("--x_dim", type = int, default = 40)
    parser.add_argument("--time_varying_H", type = bool, default = False)
    parser.add_argument("--dydx", type = float, help = "Proportion of observed states", default = 1)
    parser.add_argument("--L", type = int, default = 20)
    parser.add_argument("--epochs", type = int, default = 40)
    parser.add_argument("--t_obs_step", type = float, default = 0.05)
    parser.add_argument("--n_obs", type = int, default = 800)
    parser.add_argument("--learn_K", type = bool, default = False) ######################################### cannot set --learn_K False for some reason, reads in as True
    parser.add_argument("--tapering", type = float, default = None, help ="tapering radius for EnKF")
    parser.add_argument("--lr_taper", type = float, default = None, help = "lr to learn tapering radius")
    parser.add_argument("--lr_corr", type = float, default = 1e-2)
    parser.add_argument("--lr_B", type = float, default = None) # 1e-2
    parser.add_argument("--lr_K", type = float, default = None) # 1e-2
    parser.add_argument("--lr_Q", type = float, default = None) # 1e-1
    parser.add_argument("--clip_grad", type = bool, default = False)
    parser.add_argument("--coef_noise_param", type = float, default = 0.1, help = "Choices are [0.7, 0.8, 0.9, 1.0, 1.1]")
    parser.add_argument("--sim_num", type = int, help = "id of simulation number to run, choices: [0,1,2,3,4]", default = 0)
    parser.add_argument("--folder_name", help = "name of folder for experiments")
    parser.add_argument("--cov_inflation", type = float, default = None, help = "Covariance inflation for EnKF")
    parser.add_argument("--lr_covinfl", type = float, default = None)
    parser.add_argument("--p", type = int, default = None, help = "initilaize B as a (d_x, p) size matrix")
    parser.add_argument("--save_res", type = bool, default = False)
    parser.add_argument("--alpha", type = float, default = None)
    parser.add_argument("--lr_alpha", type = float, default = None)

    parser.add_argument("--method", type = str, help = " '3DVar', 'EnKF', or 'Ens3DVar' ")
    args = parser.parse_args()


    if args.method == "3DVar" and args.N_ensem > 1 :
        sys.exit("N_ensem can only be 1 if selecting 3DVar")
    if args.dydx > 1 or args.dydx < 0:
        sys.exit("Ratio must be between [0,1]")
    if args.learn_K and args.method == "EnKF":
        sys.exit("Can only learn the Kalman gain with 3DVar")
    #if args.learn_K and args.time_varying_H:
    #    sys.exit("Can only learn a static Kalman gain -- no time varying observations")
    if args.method == "EnKF" and args.cov_inflation == None:
        args.cov_inflation = 1.0
    if not(args.p is None) and (not(args.method == "3DVar") or args.learn_K):
        sys.exit("Can only specify the number of learned columns of B if method = '3DVar' and learn_K = False")

    # if running 3DVar learn C and p is not specified, initialize as a square matrix
    if args.p is None and (args.method == "3DVar" and not(args.learn_K)) or args.method == "Ens3DVar":
        args.p = args.x_dim

    # define save folder, and make the folder if it doesn't exist
    folder = f"results3/{args.folder_name}/GLV_{args.method}_p{args.p}_infl{args.cov_inflation}_lrinfl{args.lr_covinfl}_N{args.N_ensem}_alpha{args.alpha}_lralpha{args.lr_alpha}_dx{args.x_dim}_varyH{args.time_varying_H}_dydx{args.dydx}_L{args.L}_epochs{args.epochs}_learnK{args.learn_K}_taper{args.tapering}_lrtaper{args.lr_taper}_clipgrad{args.clip_grad}_lrcorr{args.lr_corr}_lrK{args.lr_K}_lrB{args.lr_B}_lrQ{args.lr_Q}_cn{args.coef_noise_param}_T{args.n_obs}_sim{args.sim_num}"
    os.makedirs(folder, exist_ok=True)

    ######### Define reference model #########
    x_dim = args.x_dim 
    true_coeff = 0.1
    
    # initialize A matrix
    A_true = nn_templates.construct_A_init(N = x_dim,s = true_coeff, device = device)

    # initialize equilibrium points
    xstar_latent_true = torch.load(f"initial_coefs/GLV_new/xstar_latent_true_dx{x_dim}.pt").to(device)

    
    true_ode_func = nn_templates.GLV(A = A_true, xstar_latent = xstar_latent_true, N = x_dim, device = device)
    t_obs_step = args.t_obs_step
    dt_solver = 0.05

    train_size = 8
    val_size = 4
    test_size = 4

    with torch.no_grad():        
        x0_train = torch.abs(torch.ones((train_size,x_dim)) + 0.05*torch.randn((train_size, x_dim))).to(device)
        x0_val = torch.abs(torch.ones((val_size,x_dim)) + 0.05*torch.randn((val_size, x_dim))).to(device)
        x0_test = torch.abs(torch.ones((test_size,x_dim)) + 0.05*torch.randn((test_size, x_dim))).to(device)
            

    ######### For computing forecast RMSE only: Draw P=500 points from the L96 limit cycle to computer forecast RMSE. ########
    with torch.no_grad():

        x0_warmup = torch.abs(torch.ones((500, x_dim)) + 0.05*torch.randn(500, x_dim)).to(device)#
        t_warmup = torch.cat((torch.tensor([0.]), torch.arange(80.,280.,20.))).to(device)
        x0_fc = odeint(true_ode_func, x0_warmup, t_warmup, method='rk4', options=dict(step_size=dt_solver))[1:].reshape(-1, x_dim) # Shape: (P, x_dim)
        torch.save(x0_fc.detach(), f"initial_coefs/GLV_new/x0_fc_dx{x_dim}.pt")

    
    t0 = 0.
  
    n_obs = args.n_obs
    t_obs = t_obs_step * torch.arange(1, n_obs+1).to(device)
    model_Q_true = None  # No noise in dynamics
    static_subseq_len = 1 
    r = 0.05
    if args.time_varying_H:
        print("time_varying_H")
        # time varying H  
        y_dim = int(args.dydx*x_dim)      
        indices = []
        for t in range(int(n_obs/static_subseq_len)):
            indices_t = np.random.choice(range(x_dim), size=y_dim, replace=False)  # randomly sample indices to observe
            indices_t.sort() # sort the indices
            for l in range(static_subseq_len):
                indices.append(indices_t)
        H_true = [torch.eye(x_dim)[indices[t]] for t in range(n_obs)]

        true_obs_func = [nn_templates.Linear(x_dim, y_dim, H=H_true[t]).to(device) for t in range(n_obs)]
        noise_R_true = [noise.AddGaussian(y_dim, torch.tensor(r), param_type='scalar').to(device) for t in range(n_obs)]  # Gaussian perturbation with std 1
    else:
        indices = np.arange(x_dim)[observe_fraction_deterministic(np.arange(x_dim),args.dydx )] 
        y_dim = len(indices)
        H_true = torch.eye(x_dim)[indices]
        true_obs_func = nn_templates.Linear(x_dim, y_dim, H=H_true).to(device)  # Observe every coordinates
        noise_R_true = noise.AddGaussian(y_dim, torch.tensor(r), param_type='scalar').to(device)  # Gaussian perturbation with std 1

    
    with torch.no_grad():
        x_truth_train, y_obs_train = generate_data.generate(true_ode_func, true_obs_func, t_obs, x0_train, model_Q_true, noise_R_true, device=device,
                                                ode_method='rk4', ode_options=dict(step_size=dt_solver), tqdm=tqdm, time_varying_obs= args.time_varying_H)  # Shape: (n_obs, train_size, y_dim)
        x_truth_val, y_obs_val = generate_data.generate(true_ode_func, true_obs_func, t_obs, x0_val, model_Q_true, noise_R_true, device=device,

                                                ode_method='rk4', ode_options=dict(step_size=dt_solver),tqdm=tqdm, time_varying_obs=args.time_varying_H)
        x_truth_test, y_obs_test = generate_data.generate(true_ode_func, true_obs_func, t_obs, x0_test, model_Q_true, noise_R_true, device=device,
                                                ode_method='rk4', ode_options=dict(step_size=dt_solver),tqdm=tqdm, time_varying_obs=args.time_varying_H)  # Shape: (n_obs, test_size, y_dim)

    # make sure the observations are non-negative
    y_obs_train = torch.abs(y_obs_train)
    y_obs_val = torch.abs(y_obs_val)
    y_obs_test = torch.abs(y_obs_test)


    ######## Define initial model #############
    xstar_latent_init = torch.load(f"initial_coefs/GLV_new/xstar_latent_dx{x_dim}_coef{args.coef_noise_param}_sim{args.sim_num}.pt")
    A_param_init = torch.load(f"initial_coefs/GLV_new/A_params_cn{args.coef_noise_param}sim{args.sim_num}.pt")

    ##################################################################################
    learned_ode_func = nn_templates.GLV_new(A_param_init, xstar_latent = xstar_latent_init, N = x_dim, device = device)

    ######### training #########
    print("N_ensem", args.N_ensem)
    N_ensem = args.N_ensem
    init_m = torch.ones(x_dim, device=device)
    B_scaling = 0.1 # 1 
    if args.method == "EnKF" or (args.method == "3DVar" and args.learn_K):
        
        B = None # both EnKF and 3DVar (K) have B = None
        if args.method == "3DVar" and args.learn_K:
            K =  torch.nn.Linear(y_dim, x_dim, bias=False).to(device) # initialize K
            with torch.no_grad():
                if args.time_varying_H:
                    K.weight.copy_(B_scaling * H_true[0].t()) # set K = H_t
                else:
                    K.weight.copy_(B_scaling * H_true.t())
            init_C_param = noise.AddGaussian(x_dim, B_scaling * torch.eye(x_dim), 'full').to(device)
        else:
            K = None # for EnKF, K = None
            init_C_param = noise.AddGaussian(x_dim, 1 * torch.eye(x_dim), 'full').to(device) # initial ensemble noise
    elif args.method == "Ens3DVar":
        B = torch.nn.Linear(args.p, x_dim, bias=False).to(device) # initialize B
        K = None
        with torch.no_grad():
            B.weight.copy_(B_scaling*torch.eye(x_dim).to(device)) # set B = I
            init_C_param = noise.AddGaussian(x_dim, (B.weight @ B.weight.t()), "full").to(device)
            
    else: # 3dvar (C)
        B = torch.nn.Linear(args.p, x_dim, bias=False).to(device) # initialize B
        if args.p  == args.x_dim:
            with torch.no_grad():
                B.weight.copy_(B_scaling* torch.eye(x_dim).to(device)) # set B = I
                init_C_param = noise.AddGaussian(x_dim, (B.weight @ B.weight.t()), "full").to(device)
                #init_C_param = noise.AddGaussian(x_dim,  1 * torch.eye(x_dim), "full").to(device)
        else:
            with torch.no_grad():
                init_C_param = noise.AddGaussian(x_dim, B_scaling * torch.eye(x_dim), 'full').to(device)
                
        K = None # set K = None

    if not(args.tapering is None):
        localization_radius = args.tapering
        taper = da_methods.construct_Gaspari_Cohn(localization_radius, x_dim, device)
    else:
        taper = None
    if args.method == "EnKF":

        # initialize the learnable covariance inflation factor
        cov_infl_latent = torch.logit(torch.tensor([args.cov_inflation-1]))

        cov_infl = nn_templates.cov_inflation(cov_infl_latent, device = device) #torch.nn.Parameter(torch.tensor(args.cov_inflation), requires_grad = True).to(device)

        # initialize the learnable forecast error covariance
        init_Q = 0.1 * torch.ones(x_dim)
        learned_model_Q = noise.AddGaussian(x_dim, init_Q, 'diag').to(device)

        #import pdb; pdb.set_trace()
        
        optimizer = torch.optim.Adam([{'params':learned_ode_func.parameters(), 'lr':args.lr_corr},
                                    {'params':learned_model_Q.parameters(), 'lr':args.lr_Q},
                                     {'params':cov_infl.parameters(), 'lr':args.lr_covinfl}])
    elif args.learn_K:
        optimizer = torch.optim.Adam([{'params':learned_ode_func.parameters(), 'lr':args.lr_corr},
                              {'params':K.parameters(), 'lr':args.lr_K}])
    elif args.method == "Ens3DVar":
        # transform alpha into the latent learnable representation via the inverse of the sigmoid function (logit)
        alpha_latent = torch.nn.Parameter(torch.logit(torch.tensor(args.alpha)).to(device),requires_grad = True)
        init_Q = 0.1 * torch.ones(x_dim)
        learned_model_Q = noise.AddGaussian(x_dim, init_Q, 'diag').to(device)
        optimizer = torch.optim.Adam([{'params':learned_ode_func.parameters(), 'lr':args.lr_corr},
                                    {'params':learned_model_Q.parameters(), 'lr':args.lr_Q},
                                     {'params':B.parameters(), 'lr':args.lr_B},
                                     {'params':alpha_latent, 'lr':args.lr_alpha}])
        
    else: 
        optimizer = torch.optim.Adam([{'params':learned_ode_func.parameters(), 'lr':args.lr_corr},
                              {'params':B.parameters(), 'lr':args.lr_B}])

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience = 5) 
    L = args.L # subsequence length in AD-EnKF-T
    
    monitor = []

    init_memory = torch.cuda.max_memory_allocated() / 1024**2

    if args.method == "3DVar":
        if args.learn_K: # 3DVar learn K
            C = None
        elif args.p < x_dim: # 3DVar learn C, C = C0 + BB^T, B low rank
            print("initializing C0")
            C0 = torch.eye(x_dim).to(device)
        else:  # 3DVar learn C, C = BB^T, B is full rank
            C0 = None
    else: # EnKF
        C0 = None
    for epoch in tqdm(range(args.epochs), desc="Training", leave=False):

        s_time = time.time()
        train_log_likelihood = torch.zeros(train_size, device=device)
        train_state_est_loss = torch.tensor(0., device=device)
        t_start = t0
        X = torch.abs(init_C_param(init_m.expand(train_size, N_ensem, x_dim)))
        
        memory = []
        b_times = []

        # Training phase
        for start in range(0, n_obs, L):
            begin_time = time.time()
            optimizer.zero_grad()
            end = min(start + L, n_obs)

            
            if args.method == "EnKF":
                
                if not(args.lr_taper is None):
                    taper = da_methods.construct_Gaspari_Cohn(softplus(locr_latent), x_dim, device)
                    
                X, res, log_likelihood = da_methods.EnKF(learned_ode_func,true_obs_func[start:end] if args.time_varying_H else true_obs_func,
                                                    t_obs[start:end], y_obs_train[start:end], N_ensem, init_m, init_C_param, learned_model_Q,
                                                    noise_R_true[start:end] if args.time_varying_H else noise_R_true, device,
                                                    save_filter_step={'mean'}, t0=t_start, init_X=X, ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), localization_radius=args.tapering, 
                                                    tqdm=None, time_varying_obs= args.time_varying_H, var_inflation = cov_infl(), taper = taper, example = "GLV")
            elif args.learn_K:
                X, res, log_likelihood = da_methods._3DVar(learned_ode_func, true_obs_func,
                                    t_obs[start:end], y_obs_train[start:end], N_ensem, init_m, init_C_param, noise_R_true,device,
                                    save_filter_step={'mean'}, t0=t_start, init_X=X, ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), 
                                    tqdm=None, time_varying_obs= args.time_varying_H, K_learned = K,  taper = taper, example = "GLV")
            elif args.method == "Ens3DVar":
                alpha = torch.sigmoid(alpha_latent)
                X, res, log_likelihood = da_methods.ens3DVar(learned_ode_func, true_obs_func[start:end] if args.time_varying_H else true_obs_func,
                                    t_obs[start:end], y_obs_train[start:end], N_ensem, init_m, init_C_param, learned_model_Q, noise_R_true, alpha, device,
                                    save_filter_step={'mean'}, t0=t_start, init_X=X, ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), 
                                    tqdm=None, time_varying_obs= args.time_varying_H, var_inflation = args.cov_inflation, B = B.weight,  taper = taper, example = "GLV")

            else:
                X, res, log_likelihood = da_methods._3DVar(learned_ode_func,true_obs_func[start:end] if args.time_varying_H else true_obs_func, 
                                                    t_obs[start:end], y_obs_train[start:end], N_ensem, init_m, init_C_param, 
                                                    noise_R_true[start:end] if args.time_varying_H else noise_R_true,device,
                                                    save_filter_step={'mean'}, t0=t_start, init_X=X, ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), 
                                                    tqdm=None, time_varying_obs= args.time_varying_H, B = B.weight, localization_radius = args.tapering,  taper = taper, C0=C0, example = "GLV")

            t_start = t_obs[end - 1]

            if torch.isnan(X).any():
                import sys; sys.exit("nans in X, filter divergence")

            (-log_likelihood).mean().backward()

            # Gradient Clipping
            if args.clip_grad:
                torch.nn.utils.clip_grad_norm_(learned_ode_func.parameters(), max_norm=1.0)
                if args.method == "EnKF":
                    torch.nn.utils.clip_grad_norm_(learned_model_Q.parameters(), max_norm=1.0)
                elif args.learn_K:
                    torch.nn.utils.clip_grad_norm_(K.parameters(), max_norm=1.0)
                elif args.method == "Ens3DVar":
                    torch.nn.utils.clip_grad_norm_(B.parameters(), max_norm=1.0)
                    torch.nn.utils.clip_grad_norm_(learned_model_Q.parameters(), max_norm=1.0)
                else:
                    torch.nn.utils.clip_grad_norm_(B.parameters(), max_norm=1.0)


            train_log_likelihood += log_likelihood.detach().clone()
            train_state_est_loss += utils.mse_loss(res['mean'], x_truth_train[start:end]) * (end-start)
            
            optimizer.step()
            
            # update A and r within the GLV model using the new parameter s
            learned_ode_func.update_A_and_r() 


            if epoch == 1 and start == 0:
                print(torch.cuda.memory_allocated() / 1024**2 - init_memory)
                np.save(f"{folder}/memory.npy", np.array([torch.cuda.memory_allocated() / 1024**2, torch.cuda.memory_allocated() / 1024**2- init_memory]))
        
        e_time = time.time()

        # Testing
        with torch.no_grad():
            filter_rmse = torch.sqrt(train_state_est_loss / n_obs)
            eval_time = time.time()
            if args.method == "EnKF":
                _, test_res, test_log_likelihood = da_methods.EnKF(learned_ode_func, true_obs_func, t_obs, y_obs_test,
                                                        N_ensem, init_m, init_C_param, learned_model_Q, noise_R_true, device,
                                                        save_filter_step={'mean'}, ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), localization_radius=args.tapering, tqdm=None, 
                                                        time_varying_obs = args.time_varying_H, var_inflation = cov_infl(), taper = taper, example = "GLV")
                _, val_res, val_log_likelihood = da_methods.EnKF(learned_ode_func, true_obs_func, t_obs, y_obs_val, 
                                                        N_ensem, init_m, init_C_param, learned_model_Q, noise_R_true, device,
                                                        save_filter_step={'mean'}, ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), localization_radius=args.tapering, tqdm=None, 

                                                        time_varying_obs = args.time_varying_H, var_inflation = cov_infl(), taper = taper, example = "GLV")
            elif args.learn_K:
                _, test_res, test_log_likelihood = da_methods._3DVar(learned_ode_func, true_obs_func, t_obs, y_obs_test, N_ensem, init_m, init_C_param, noise_R_true, device,
                                                        save_filter_step={'mean'}, ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), tqdm=None, time_varying_obs = args.time_varying_H,  
                                                        K_learned = K, taper = taper, example = "GLV")
                _, val_res, val_log_likelihood = da_methods._3DVar(learned_ode_func, true_obs_func, t_obs, y_obs_val, N_ensem, init_m, init_C_param, noise_R_true, device,

                                                        save_filter_step={'mean'}, ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), tqdm=None, time_varying_obs = args.time_varying_H,  

                                                        K_learned = K, taper = taper, example = "GLV")
            elif args.method == "Ens3DVar":

                alpha = torch.sigmoid(alpha_latent)
                _, test_res, test_log_likelihood = da_methods.ens3DVar(learned_ode_func, true_obs_func, t_obs, y_obs_test, N_ensem, init_m, init_C_param, learned_model_Q, noise_R_true, alpha, device, 
                                                        save_filter_step={'mean'}, ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), tqdm=None, time_varying_obs = args.time_varying_H,  var_inflation = args.cov_inflation,
                                                        B = B.weight, taper = taper, example = "GLV")
                _, val_res, val_log_likelihood = da_methods.ens3DVar(learned_ode_func, true_obs_func, t_obs, y_obs_val, N_ensem, init_m, init_C_param, learned_model_Q, noise_R_true, alpha, device,

                                                        save_filter_step={'mean'}, ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), tqdm=None, time_varying_obs = args.time_varying_H,  var_inflation = args.cov_inflation,

                                                        B = B.weight, taper = taper, example = "GLV")
            else:
                _, test_res, test_log_likelihood = da_methods._3DVar(learned_ode_func, true_obs_func, t_obs, y_obs_test, N_ensem, init_m, init_C_param, noise_R_true, device,
                                                        save_filter_step={'mean'}, ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), tqdm=None, time_varying_obs = args.time_varying_H,  
                                                        B = B.weight, localization_radius = args.tapering, taper = taper, C0=C0, example = "GLV")
                _, val_res, val_log_likelihood = da_methods._3DVar(learned_ode_func, true_obs_func, t_obs, y_obs_val, N_ensem, init_m, init_C_param, noise_R_true, device,

                                                        save_filter_step={'mean'}, ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), tqdm=None, time_varying_obs = args.time_varying_H,  

                                                        B = B.weight, localization_radius = args.tapering, taper = taper, C0=C0, example = "GLV")

            test_rmse = torch.sqrt(utils.mse_loss(test_res['mean'], x_truth_test))
            print(f"Epoch: {epoch}, eval time {time.time() - eval_time}")
            print("matrix A diff: ", torch.abs(learned_ode_func.A - true_ode_func.A).mean())
            print("vector r diff:", torch.abs(learned_ode_func.r - true_ode_func.r).mean())
            print("vector xstar diff", torch.abs(learned_ode_func.construct_xstar() - true_ode_func.construct_xstar()).mean())
            if args.method == "Ens3DVar":
                print("alpha: ", torch.sigmoid(alpha_latent))


            true_fc, _ = generate_data.generate(true_ode_func, None, torch.tensor([dt_solver], device=device), x0_fc, None, None, device, ode_options=dict(step_size=dt_solver), time_varying_obs= args.time_varying_H)
            fc, _ = generate_data.generate(learned_ode_func, None, torch.tensor([dt_solver], device=device), x0_fc, None, None, device, ode_options=dict(step_size=dt_solver), time_varying_obs= args.time_varying_H)
            forecast_rmse = torch.sqrt(utils.mse_loss(true_fc, fc))
            val_rmse = torch.sqrt(utils.mse_loss(val_res['mean'], x_truth_val))

            
            curr_output = [forecast_rmse.item(), filter_rmse.item(), test_log_likelihood.mean().item(), val_log_likelihood.mean().item(), e_time - s_time, test_rmse.item(), train_log_likelihood.mean().item(), val_rmse.item(), torch.abs(learned_ode_func.A - true_ode_func.A).mean().detach().cpu().item(), torch.abs(learned_ode_func.r - true_ode_func.r).mean().detach().cpu().item(), torch.abs(learned_ode_func.construct_xstar() - true_ode_func.construct_xstar()).mean().detach().cpu().item()]
            if args.method == "Ens3DVar":
                curr_output.append(torch.sigmoid(alpha_latent).detach().cpu())


            if args.method == "EnKF":

                curr_output.append(cov_infl().detach().cpu().item())

                
            monitor.append(curr_output)
            # save intermediate results
            monitor_inter = np.asarray(monitor)
            np.save(f"{folder}/monitor.npy", monitor_inter)
        
        scheduler.step(val_log_likelihood.mean())
        # Printing
        if epoch % 1 == 0:
            tqdm.write(f"Epoch {epoch}, Training log-likelihood: {train_log_likelihood.mean().item()}")
            tqdm.write(f"Epoch {epoch}, Test log-likelihood: {test_log_likelihood.mean().item()}")
            tqdm.write(f"Epoch {epoch}, Val log-likelihood: {val_log_likelihood.mean().item()}")
            tqdm.write(f"Time for epoch: {e_time - s_time}")
            tqdm.write(f"Training Filter RMSE: {filter_rmse.item()}")
            tqdm.write(f"Testing Filter RMSE: {test_rmse.item()}")
            tqdm.write(f"Forecast RMSE: {forecast_rmse.item()}")
        if args.method =='EnKF':
            print("cov inflation", cov_infl())

        torch.save(learned_ode_func.r, f"{folder}/r.pt")
        torch.save(learned_ode_func.x_star_latent, f"{folder}/x_star_latent.pt")
        

    # save training metrics
    monitor = np.asarray(monitor)
    np.save(f"{folder}/monitor.npy", monitor)
    

    if args.save_res:
        # save the results on the test set
        test_res['truth'] = x_truth_test
        test_res['y_obs'] = y_obs_test
        test_res['H_t'] = torch.stack(H_true)
        torch.save(test_res, f"{folder}/test_res.pt")
    
        # save learned model
        torch.save(learned_ode_func.state_dict(), f"{folder}/learned_model.pt")
    
        
        # save learned K or B
        if args.method == "3DVar":
            if args.learn_K:
                torch.save(K.weight.detach().cpu(), f"{folder}/K.pt")
            else:
                # learn B instead
                torch.save((B.weight @ B.weight.t()).detach().cpu(), f"{folder}/C.pt")
        elif args.method in  ["EnKF", "Ens3DVar"]:
            # save the learned Q
            torch.save(learned_model_Q.q.detach().cpu(), f"{folder}/Q.pt")
            if args.method == "Ens3DVar":
                torch.save((B.weight @ B.weight.t()).detach().cpu(), f"{folder}/C.pt")

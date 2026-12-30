from tqdm import tqdm
import os
import sys
sys.path.append(os.getcwd()) # Fix Python path

from torchEnKF import da_methods_hybrid as da_methods
from torchEnKF import nn_templates, noise
from examples import generate_data_ht as generate_data
from examples import utils

import numpy as np
import random
import torch

import matplotlib.pyplot as plt
from torchdiffeq import odeint
import time
import argparse
import sys

torch.set_printoptions(precision=6)

def inv_softplus(x):
    return (torch.exp(x) - 1).log()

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
    parser.add_argument("--x_dim", type = int, default = 6)
    parser.add_argument("--time_varying_H", type = bool, default = False)
    parser.add_argument("--dydx", type = float, help = "Proportion of observed states", default = 1)
    parser.add_argument("--L", type = int, default = 20)
    parser.add_argument("--epochs", type = int, default = 40)
    parser.add_argument("--t_obs_step", type = float, default = 10.)
    parser.add_argument("--n_obs", type = int, default = 1500)
    parser.add_argument("--learn_K", type = bool, default = False) ################################ cannot set --learn_K False for some reason, reads in as True
    parser.add_argument("--r", type = float, default = 0.1)
    parser.add_argument("--tapering", type = float, default = None, help ="tapering radius for EnKF")
    parser.add_argument("--lr_taper", type = float, default = None, help = "lr to learn tapering radius")
    parser.add_argument("--lr_corr", type = float, default = 1e-2)
    parser.add_argument("--lr_B", type = float, default = None) # 1e-2
    parser.add_argument("--lr_K", type = float, default = None) # 1e-2
    parser.add_argument("--lr_Q", type = float, default = None) # 1e-1
    parser.add_argument("--clip_grad", type = bool, default = False)
    parser.add_argument("--coef_noise_param", type = float, default = 0.01, help = "Choices are []")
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

    #################################################################################

    if args.method == "3DVar" and args.N_ensem > 1 :
        sys.exit("N_ensem can only be 1 if selecting 3DVar")
    if args.dydx > 1 or args.dydx < 0:
        sys.exit("Ratio must be between [0,1]")
    if args.learn_K and args.method == "EnKF":
        sys.exit("Can only learn the Kalman gain with 3DVar")
    if args.learn_K and args.time_varying_H:
        sys.exit("Can only learn a static Kalman gain -- no time varying observations")
    if args.method == "EnKF" and args.cov_inflation == None:
        args.cov_inflation = 1.0
    if not(args.p is None) and (not(args.method == "3DVar") or args.learn_K):
        sys.exit("Can only specify the number of learned columns of B if method = '3DVar' and learn_K = False")
        
    # if running 3DVar learn C and p is not specified, initialize as a square matrix
    if args.p is None and (args.method == "3DVar" and not(args.learn_K)) or args.method == "Ens3DVar":
        print("visited")
        args.p = args.x_dim

    # define save folder, and make the folder if it doesn't exist
    folder = f"results3/{args.folder_name}/CW_{args.method}_p{args.p}_infl{args.cov_inflation}_lrinfl{args.lr_covinfl}_N{args.N_ensem}_alpha{args.alpha}_lralpha{args.lr_alpha}_dx{args.x_dim}_varyH{args.time_varying_H}_dydx{args.dydx}_L{args.L}_epochs{args.epochs}_learnK{args.learn_K}_taper{args.tapering}_lrtaper{args.lr_taper}_clipgrad{args.clip_grad}_lrcorr{args.lr_corr}_lrK{args.lr_K}_lrB{args.lr_B}_lrQ{args.lr_Q}_cn{args.coef_noise_param}_sim{args.sim_num}_dtstep{args.t_obs_step}_r{args.r}"
    os.makedirs(folder, exist_ok=True)

    dt_solver = args.t_obs_step

    ######### Define reference model #########
    x_dim = args.x_dim 
    true_omega = 0.00113  
    true_omega_latent = inv_softplus(torch.tensor(true_omega))
    softplus = torch.nn.Softplus(beta = 1)
    true_ode_func = nn_templates.CH_equations(omega_latent=true_omega_latent, device = device)

    t_obs_step = args.t_obs_step

    train_size = 8
    val_size = 4
    test_size = 4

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
        x0_train =  x0 + torch.randn((train_size,x_dim)).to(device)* noise_scale
        x0_val = x0 + torch.randn((val_size,x_dim)).to(device)* noise_scale
        x0_test = x0 + torch.randn((test_size,x_dim)).to(device)* noise_scale
            

    ######### For computing forecast RMSE only: Draw P=500 points to compute forecast RMSE. ########
    with torch.no_grad():

        x0_warmup = x0.unsqueeze(0).expand((500,x0.shape[0])) + noise_scale*torch.randn(500, x_dim).to(device)#
        t_warmup = torch.linspace(0.,50000.,500).to(device)
        x0_fc = odeint(true_ode_func, x0_warmup, t_warmup, method='rk4', options=dict(step_size=dt_solver))[1:].reshape(-1, x_dim) # Shape: (P, x_dim)


        # save x0_fc and x0_test, x0_val, x0_train
        os.makedirs("initial_coefs/CH/", exist_ok = True)
        torch.save(x0_fc.detach(), f"initial_coefs/CH/x0_fc_dx{x_dim}.pt")

    
    
    t0 = 0.
  
    n_obs = args.n_obs 
    t_obs = t_obs_step * torch.arange(1, n_obs+1).to(device)
    model_Q_true = None  # No noise in dynamics
    static_subseq_len = 1 
    r = args.r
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
        indices = range(3)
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



    ######## Define initial model #############
    omega_init = torch.load(f"initial_coefs/CH/initial_omega_cn{args.coef_noise_param}sim{args.sim_num}.pt")
    omega_init_latent = inv_softplus(torch.tensor(omega_init))
    print("omega, omega latent", omega_init, omega_init_latent)
    learned_ode_func = nn_templates.CH_equations(omega_latent=omega_init_latent, device = device)

    ######### training #########
    print("N_ensem", args.N_ensem)
    N_ensem = args.N_ensem
    init_m = torch.zeros(x_dim, device=device)
    B_scaling = 0.1 
    if args.method == "EnKF" or (args.method == "3DVar" and args.learn_K):
        
        B = None # both EnKF and 3DVar (K) have B = None
        if args.method == "3DVar" and args.learn_K:
            K =  torch.nn.Linear(y_dim, x_dim, bias=False).to(device) # initialize K
            with torch.no_grad():
                K.weight.copy_(B_scaling * H_true.t()) # set K = H_t

            init_C_param = noise.AddGaussian(x_dim, B_scaling * torch.eye(x_dim), 'full').to(device)
        else:
            K = None # for EnKF, K = None
            init_C_param = noise.AddGaussian(x_dim, 5. * torch.eye(x_dim), 'full').to(device) # initial ensemble noise
            
    elif args.method == "Ens3DVar":
        B = torch.nn.Linear(args.p, x_dim, bias=False).to(device) # initialize B
        K = None
        with torch.no_grad():
            B.weight.copy_(B_scaling*torch.eye(x_dim).to(device)) # set B = I
            init_C_param = noise.AddGaussian(x_dim, 5. * torch.eye(x_dim), "full").to(device)
            
    else: # 3dvar (C)
        B = torch.nn.Linear(args.p, x_dim, bias=False).to(device) # initialize B
        if args.p  == args.x_dim:
            with torch.no_grad():
                B.weight.copy_(B_scaling* torch.eye(x_dim).to(device)) # set B = I
                init_C_param = noise.AddGaussian(x_dim,  B_scaling * torch.eye(x_dim), "full").to(device)
        else:
            with torch.no_grad():
                init_C_param = noise.AddGaussian(x_dim, B_scaling * torch.eye(x_dim), 'full').to(device)
                
        K = None # set K = None
    
    if not(args.tapering is None):
        localization_radius = args.tapering
        locr_latent = torch.nn.Parameter(torch.tensor(localization_radius).to(device),requires_grad = True)
        
        if args.lr_taper == 0.:
            taper = da_methods.construct_Gaspari_Cohn(softplus(locr_latent), x_dim, device)
    
    else:
        print("not tapering")
        taper = None
    if args.method == "EnKF":

        # initialize the learnable covariance inflation factor
        cov_infl_latent = torch.logit(torch.tensor([args.cov_inflation-1]))
        cov_infl = nn_templates.cov_inflation(cov_infl_latent, device = device) 

        # initialize the learnable forecast error covariance
        init_Q = 0.1 * torch.ones(x_dim)
        learned_model_Q = noise.AddGaussian(x_dim, init_Q, 'diag').to(device)

        #import pdb; pdb.set_trace()
        if not(args.tapering is None):
            optimizer = torch.optim.Adam([{'params':learned_ode_func.parameters(), 'lr':args.lr_corr},
                                        {'params':learned_model_Q.parameters(), 'lr':args.lr_Q},
                                         {'params':cov_infl.parameters(), 'lr':args.lr_covinfl},
                                        {'params':locr_latent, 'lr':args.lr_taper}])
        else:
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
        X = init_C_param(init_m.expand(train_size, N_ensem, x_dim))
        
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
                                                    tqdm=None, time_varying_obs= args.time_varying_H, var_inflation = cov_infl(), taper = taper, example = "CW")
            elif args.learn_K:
                X, res, log_likelihood = da_methods._3DVar(learned_ode_func, true_obs_func,
                                    t_obs[start:end], y_obs_train[start:end], N_ensem, init_m, init_C_param, noise_R_true,device,
                                    save_filter_step={'mean'}, t0=t_start, init_X=X, ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), 
                                    tqdm=None, time_varying_obs= args.time_varying_H, K_learned = K,  taper = taper, example = "CW")
            elif args.method == "Ens3DVar":
                #print("evaluating train")
                alpha = torch.sigmoid(alpha_latent)
                X, res, log_likelihood = da_methods.ens3DVar(learned_ode_func, true_obs_func[start:end] if args.time_varying_H else true_obs_func,
                                    t_obs[start:end], y_obs_train[start:end], N_ensem, init_m, init_C_param, learned_model_Q, noise_R_true, alpha, device,
                                    save_filter_step={'mean'}, t0=t_start, init_X=X, ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), 
                                    tqdm=None, time_varying_obs= args.time_varying_H, var_inflation = args.cov_inflation, B = B.weight,  taper = taper, example = "CW")

            else:
                X, res, log_likelihood = da_methods._3DVar(learned_ode_func,true_obs_func[start:end] if args.time_varying_H else true_obs_func, 
                                                    t_obs[start:end], y_obs_train[start:end], N_ensem, init_m, init_C_param, 
                                                    noise_R_true[start:end] if args.time_varying_H else noise_R_true,device,
                                                    save_filter_step={'mean'}, t0=t_start, init_X=X, ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), 
                                                    tqdm=None, time_varying_obs= args.time_varying_H, B = B.weight, localization_radius = args.tapering,  taper = taper, C0=C0, example = "CW")
            
            if torch.isnan(X).any():
                import sys; sys.exit("Nans in X")

            t_start = t_obs[end - 1]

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
            
            # update A 
            learned_ode_func.update_AB() 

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
                                                        time_varying_obs = args.time_varying_H, var_inflation = cov_infl(), taper = taper, example = "CW")
                _, val_res, val_log_likelihood = da_methods.EnKF(learned_ode_func, true_obs_func, t_obs, y_obs_val, 
                                                        N_ensem, init_m, init_C_param, learned_model_Q, noise_R_true, device,
                                                        save_filter_step={'mean'}, ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), localization_radius=args.tapering, tqdm=None, 

                                                        time_varying_obs = args.time_varying_H, var_inflation = cov_infl(), taper = taper, example = "CW")
            elif args.learn_K:
                _, test_res, test_log_likelihood = da_methods._3DVar(learned_ode_func, true_obs_func, t_obs, y_obs_test, N_ensem, init_m, init_C_param, noise_R_true, device,
                                                        save_filter_step={'mean'}, ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), tqdm=None, time_varying_obs = args.time_varying_H,  
                                                        K_learned = K, taper = taper, example = "CW")
                _, val_res, val_log_likelihood = da_methods._3DVar(learned_ode_func, true_obs_func, t_obs, y_obs_val, N_ensem, init_m, init_C_param, noise_R_true, device,

                                                        save_filter_step={'mean'}, ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), tqdm=None, time_varying_obs = args.time_varying_H,  

                                                        K_learned = K, taper = taper, example = "CW")
            elif args.method == "Ens3DVar":
                
                alpha = torch.sigmoid(alpha_latent)
                _, test_res, test_log_likelihood = da_methods.ens3DVar(learned_ode_func, true_obs_func, t_obs, y_obs_test, N_ensem, init_m, init_C_param, learned_model_Q, noise_R_true, alpha, device, 
                                                        save_filter_step={'mean'}, ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), tqdm=None, time_varying_obs = args.time_varying_H,  var_inflation = args.cov_inflation,
                                                        B = B.weight, taper = taper, example = "CW")
                
                _, val_res, val_log_likelihood = da_methods.ens3DVar(learned_ode_func, true_obs_func, t_obs, y_obs_val, N_ensem, init_m, init_C_param, learned_model_Q, noise_R_true, alpha, device,

                                                        save_filter_step={'mean'}, ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), tqdm=None, time_varying_obs = args.time_varying_H,  var_inflation = args.cov_inflation,

                                                        B = B.weight, taper = taper, example = "CW")
            else:
                _, test_res, test_log_likelihood = da_methods._3DVar(learned_ode_func, true_obs_func, t_obs, y_obs_test, N_ensem, init_m, init_C_param, noise_R_true, device,
                                                        save_filter_step={'mean'}, ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), tqdm=None, time_varying_obs = args.time_varying_H,  
                                                        B = B.weight, localization_radius = args.tapering, taper = taper, C0=C0, example = "CW")
                _, val_res, val_log_likelihood = da_methods._3DVar(learned_ode_func, true_obs_func, t_obs, y_obs_val, N_ensem, init_m, init_C_param, noise_R_true, device,

                                                        save_filter_step={'mean'}, ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), tqdm=None, time_varying_obs = args.time_varying_H,  

                                                        B = B.weight, localization_radius = args.tapering, taper = taper, C0=C0, example = "CW", val = True)

            test_rmse = torch.sqrt(utils.mse_loss(test_res['mean'], x_truth_test))
            print(f"Epoch: {epoch}, eval time {time.time() - eval_time}")

            omega_diff = torch.abs(learned_ode_func.omega - true_ode_func.omega)
            print("omega diff:", omega_diff)
            if args.method == "Ens3DVar":
                print("alpha: ", torch.sigmoid(alpha_latent))

            true_fc, _ = generate_data.generate(true_ode_func, None, torch.tensor([dt_solver], device=device), x0_fc, None, None, device, ode_options=dict(step_size=dt_solver), time_varying_obs= args.time_varying_H)
            fc, _ = generate_data.generate(learned_ode_func, None, torch.tensor([dt_solver], device=device), x0_fc, None, None, device, ode_options=dict(step_size=dt_solver), time_varying_obs= args.time_varying_H)
            forecast_rmse = torch.sqrt(utils.mse_loss(true_fc, fc))
            val_rmse = torch.sqrt(utils.mse_loss(val_res['mean'], x_truth_val))


            
            curr_output = [forecast_rmse.item(), filter_rmse.item(), test_log_likelihood.mean().item(), val_log_likelihood.mean().item(), e_time - s_time, test_rmse.item(), train_log_likelihood.mean().item(), val_rmse.item(), omega_diff.detach().cpu().item()]
            if args.method == "Ens3DVar":
                curr_output.append(torch.sigmoid(alpha_latent).detach().cpu())

            if args.method == "EnKF":

                curr_output.append(cov_infl().detach().cpu().item())
                if not(args.tapering is None):
                    print("localization radius:", softplus(locr_latent).detach().cpu().item())
                    curr_output.append(locr_latent.detach().cpu().item())

                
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
        if args.method in ["EnKF"]:
            print("cov inflation", cov_infl())
        if args.method == "Ens3DVar":
            print("alpha", torch.sigmoid(alpha_latent).detach().cpu().item())

        print(learned_ode_func.omega)
        torch.save(learned_ode_func.omega, f"{folder}/omega.pt")
        torch.save(train_log_likelihood.detach(), f"{folder}/train_ll.pt")

        

    # save training metrics
    monitor = np.asarray(monitor)
    np.save(f"{folder}/monitor.npy", monitor)
    

    if args.save_res:
        # save the results on the test set
        test_res['truth'] = x_truth_test
        test_res['y_obs'] = y_obs_test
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
            
        
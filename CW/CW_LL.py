import os
import sys
module_path = os.path.abspath(os.path.join(os.getcwd(), '..'))

# Insert this path into the list of directories Python searches for modules
if module_path not in sys.path:
    sys.path.insert(0, module_path)

import pickle
import torch 
import numpy as np
import random
import argparse
from tqdm import tqdm
from examples import generate_data_ht as generate_data
from torchEnKF import nn_templates, noise, misc
from torchEnKF import da_methods_LL as da_methods
import warnings
from torchEnKF.nn_templates import construct_AB


torch.set_printoptions(precision=6)
# To ignore all warnings
warnings.filterwarnings("ignore")


def inv_softplus(x):
    return (torch.exp(x) - 1).log()

def P_kk1(A,P_k1_k1, P0,dt):
    expAdt = torch.matrix_exp(A * dt)
    return expAdt @ P_k1_k1 @ expAdt.t() #+ P0

def K_k(P_kk1, H,R):
    HP_kk1_H_R = H @ P_kk1 @ H.t() + R
    HP_kk1_H_R_chol = torch.linalg.cholesky(HP_kk1_H_R)
    return P_kk1 @ H.t() @ torch.cholesky_inverse(HP_kk1_H_R_chol), HP_kk1_H_R_chol, HP_kk1_H_R

def P_kk(K_k, H, P_kk1, R):
    I_KH = torch.eye(6).to(K_k.device) - K_k @ H
    return I_KH @ P_kk1 @ I_KH.t() + K_k @ R @ K_k.t()

def compute_ll(omega, x0,P0, n_obs, y_obs_train, R, H, dt, device = 'cpu'):

    # compute A based on omega
    A, _ = construct_AB(omega)
    A = A.to(device)

    # initialize tracking objects
    store_K = []
    P_k1_k1_t = P0
    x_t = x0
    ll = 0
    res = []

    # begin training
    for t in range(n_obs):
        # compute forecast covariance
        P_kk1_t = P_kk1(A,P_k1_k1_t, P0, dt)
        torch.save(P_kk1_t.detach().cpu(), f"../results3/CW_cov/true_C{t}.pt")
    
        # compute and store kalman gain
        K_k_t, HP_kk1_H_R_chol, HP_kk1_H_R = K_k(P_kk1_t, H,R)
        store_K.append(K_k_t)
    
        # compute x_t analysis
        y_t = y_obs_train[t]
        x_f_t = torch.matrix_exp(A*dt)@x_t
        
        torch.save(x_f_t.detach().cpu(), f"../results3/CW_cov/true_Xm{t}.pt")
        
        x_t = x_f_t + K_k_t@ (y_t - H@x_f_t)
        res.append(x_t)

        # compute the log-likelihood metric
        ll += (-1/2*((y_t - H@x_f_t) @ torch.cholesky_inverse(HP_kk1_H_R_chol) @ (y_t - H@x_f_t).t()).squeeze() - 1/2* torch.det(HP_kk1_H_R).log()).squeeze()/n_obs
        
        # compute analysis covariance
        P_kk_t = P_kk(K_k_t, H, P_kk1_t, R)
    
        # store the current analysis covariance for the next step (it becomes the initial covariance)
        P_k1_k1_t = P_kk_t

    return store_K, torch.stack(res), ll

if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # device="cpu"
    print(f"device: {device}")


    seed = 43
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    parser = argparse.ArgumentParser()

    parser.add_argument("--x_dim", type = int, default = 6)
    parser.add_argument("--t_obs_step", type = float, default = 10.)
    parser.add_argument("--n_obs", type = int, default =1500)
    parser.add_argument("--folder_name", help = "name of folder for experiments", default = "CW_LL")

    args = parser.parse_args()

    os.makedirs(f"results3/{args.folder_name}",exist_ok = True)


    sim = 0
    x_dim = args.x_dim
    t0 = 0.
    t_obs_step = args.t_obs_step
    n_obs = args.n_obs #1200
    t_obs = t_obs_step * torch.arange(1, n_obs+1).to(device)
    model_Q_true = None  # No noise in dynamics
    static_subseq_len = 1 #600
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
    
    
    with open("../results3/hyperparams/CW/3dvar_cns_sim0.pkl", 'rb') as file:
        params_B = pickle.load(file)
    with open("../results3/hyperparams/CW/3dvar_learnK_cns_sim0.pkl", 'rb') as file:
        params_K = pickle.load(file)
    with open("../results3/hyperparams/CW/enkf_cns_sim0.pkl", 'rb') as file:
        params_Q = pickle.load(file)
    with open("../results3/hyperparams/CW/ens3dvar_cns_sim0.pkl", 'rb') as file:
        params_ens = pickle.load(file)


    P0 =  torch.tensor([0.1,0.1,0.1, 0.01, 0.01, 0.01]).to(device)*torch.eye(x_dim).to(device)
    R = r*torch.eye(y_dim).to(device)#r*torch.eye(3).to(device)
    true_omega = torch.nn.Parameter(torch.tensor([0.00113]),requires_grad = True)  
    # compute true ll
    _,res,ll = compute_ll(true_omega, x0_test.squeeze(),P0, n_obs, y_obs_test.squeeze(), R, H_true, dt_solver, device = device)
    print("true LL", ll/n_obs)
    print("true loss",(res - x_truth_test.squeeze()).abs().mean())
    true_res = {'mean': res.detach().cpu(), "truth":x_truth_test.squeeze().detach().cpu(), "y_obs":y_obs_test.squeeze().detach().cpu()}
    torch.save(true_res ,f"../results3/{args.folder_name}/true_res.pt")
    print("Computing gradient...")
    ll.backward()
    print(f"Gradient: {true_omega.grad}")
    cns = [0.03]
    
    for cn in cns:
        pass
        #################################
        # EnKF
        #################################
        folder = f'../results3/CW_cn/CW_EnKF_pNone_infl1.1_lrinfl{params_Q[cn][2]}_N25_alphaNone_lralphaNone_dx6_varyHFalse_dydx1_L20_epochs40_learnKFalse_taperNone_lrtaperNone_clipgradFalse_lrcorr{params_Q[cn][0]}_lrKNone_lrBNone_lrQ{params_Q[cn][1]}_cn{cn}_'+ f'sim{sim}_dtstep10.0_r0.1'
        print("EnKF")
        enkf_omega = torch.load(folder + '/omega.pt',map_location=torch.device('cpu')).to(device)
        enkf_omega_latent = inv_softplus(torch.tensor(enkf_omega))
        learned_ode_func = nn_templates.CH_equations(omega_latent=enkf_omega_latent, device = device)
        learned_ode_func.omega.retain_grad()
        
        cov_inflation = np.load(folder + '/monitor.npy')[-10:,9].mean()
        print(cov_inflation)
        Q_learned = torch.load(folder + '/Q.pt',map_location=torch.device('cpu')).to(device)#*torch.eye(args.x_dim).to(device)

        learned_model_Q = noise.AddGaussian(args.x_dim, misc.softplus(Q_learned), 'diag').to(device)
        N_ensem = 25
        
        _, test_res, test_log_likelihood = da_methods.EnKF(learned_ode_func, true_obs_func, t_obs, y_obs_test,
                                                N_ensem, init_m, init_C_param, learned_model_Q, noise_R_true, device, init_X= x0_test,
                                                save_filter_step={'mean'}, ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), localization_radius=None, tqdm=None, 
                                                time_varying_obs = False, var_inflation = cov_inflation, taper = None, example = "CW")
        print("Computing gradient...")
        test_log_likelihood.backward()
        print(f"Gradient: {learned_ode_func.omega.grad}")
        
        print(cn, test_log_likelihood/n_obs)
        print((test_res['mean'] - x_truth_test).abs().mean())
        test_res['truth'] = x_truth_test
        test_res['y_obs'] = y_obs_test
        torch.save(test_res,f"../results3/{args.folder_name}/enkf_res_cn{cn}.pt")
        torch.save(test_log_likelihood,f"../results3/{args.folder_name}/enkf_ll_cn{cn}.pt")

        '''
        
        #################################
        # 3DVar (K)
        #################################
        
        folder = f'../results3/CW_cn/CW_3DVar_pNone_inflNone_lrinflNone_N1_alphaNone_lralphaNone_dx6_varyHFalse_dydx1_L20_epochs40_learnKTrue_taperNone_lrtaperNone_clipgradFalse_lrcorr{params_K[cn][0]}_lrK{params_K[cn][1]}_lrBNone_lrQNone_cn{cn}_' + f'sim{sim}_dtstep10.0_r0.1'
        print("3DVar K")
        tdvk_omega = torch.load(folder + '/omega.pt',map_location=torch.device('cpu')).to(device)
        tdvk_omega_latent = inv_softplus(torch.tensor(tdvk_omega))
        learned_ode_func = nn_templates.CH_equations(omega_latent=tdvk_omega_latent, device = device)
        learned_ode_func.omega.retain_grad()
        K_weight = torch.load(folder + '/K.pt',map_location=torch.device('cpu')).to(device)
        K =  torch.nn.Linear(y_dim, x_dim, bias=False).to(device) # initialize K
        with torch.no_grad():
            K.weight.copy_(K_weight) 
        N_ensem = 1
                                                    
        _, test_res, test_log_likelihood = da_methods._3DVar(learned_ode_func, true_obs_func, t_obs, y_obs_test, 
                                                             N_ensem, init_m, init_C_param, noise_R_true, device,init_X= x0_test,
                                                             save_filter_step={'mean'}, ode_options=dict(step_size=dt_solver), 
                                                             adjoint_options=dict(step_size=dt_solver), tqdm=None, time_varying_obs = False,
                                                             K_learned = K, taper = None, example = "CW")
        print(cn, test_log_likelihood)
        test_res['truth'] = x_truth_test
        test_res['y_obs'] = y_obs_test
        torch.save(test_res,f"../results3/{args.folder_name}/tdvk_res_cn{cn}.pt")
        print((test_res['mean'] - x_truth_test).abs().mean())
        
        print("Computing gradient...")
        test_log_likelihood.backward()
        print(f"Gradient: {learned_ode_func.omega.grad}")
        
        #################################
        # Ens3DVar
        #################################
        folder = f'../results3/CW_cn/CW_Ens3DVar_p6_infl1.05_lrinflNone_N25_alpha0.5_lralpha{params_ens[cn][3]}_dx6_varyHFalse_dydx1_L20_epochs40_learnKFalse_taperNone_lrtaperNone_clipgradFalse_lrcorr{params_ens[cn][0]}_lrKNone_lrB{params_ens[cn][1]}_lrQ{params_ens[cn][2]}_cn{cn}_' + f'sim{sim}_dtstep10.0_r0.1'
        print("Ens3DVar")
        ens3dvar_omega = torch.load(folder + '/omega.pt',map_location=torch.device('cpu')).to(device)
        ens3dvar_omega_latent = inv_softplus(torch.tensor(ens3dvar_omega))
        learned_ode_func = nn_templates.CH_equations(omega_latent=ens3dvar_omega_latent, device = device)
        learned_ode_func.omega.retain_grad()
        N_ensem = 25
        C = torch.load(folder +'/C.pt').to(device)
        B_weight = torch.linalg.cholesky(C)
        B = torch.nn.Linear(x_dim, x_dim, bias=False).to(device) # initialize B
        with torch.no_grad():
            B.weight.copy_(B_weight.to(device)) # set B = I
        Q_learned = torch.load(folder + '/Q.pt',map_location=torch.device('cpu')).to(device)#*torch.eye(args.x_dim).to(device)

        learned_model_Q = noise.AddGaussian(args.x_dim, misc.softplus(Q_learned), 'diag').to(device)
        alpha = np.load(folder + '/monitor.npy')[-10:,-1].mean()
        _, test_res, test_log_likelihood = da_methods.ens3DVar(learned_ode_func, true_obs_func, t_obs, y_obs_test, N_ensem, init_m, init_C_param, learned_model_Q, noise_R_true, alpha, device,init_X= x0_test,
                                                save_filter_step={'mean'}, ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), tqdm=None, time_varying_obs = False,  var_inflation = 1.05,
                                                B = B.weight, taper = None, example = "CW")
        print(cn, test_log_likelihood/n_obs)
        print((test_res['mean'] - x_truth_test).abs().mean())
        test_res['truth'] = x_truth_test
        test_res['y_obs'] = y_obs_test
        torch.save(test_res,f"../results3/{args.folder_name}/ens3dvar_res_cn{cn}.pt")
        torch.save(test_log_likelihood,f"../results3/{args.folder_name}/ens3dvar_ll_cn{cn}.pt")

        print("Computing gradient...")
        test_log_likelihood.backward()
        print(f"Gradient: {learned_ode_func.omega.grad}")
        
        #################################
        # 3DVar (C)
        #################################
        folder = f'../results3/CW_cn/CW_3DVar_p6_inflNone_lrinflNone_N1_alphaNone_lralphaNone_dx6_varyHFalse_dydx1_L20_epochs40_learnKFalse_taperNone_lrtaperNone_clipgradFalse_lrcorr{params_B[cn][0]}_lrKNone_lrB{params_B[cn][1]}_lrQNone_cn{cn}_' + f'sim{sim}_dtstep10.0_r0.1'
        print("3DVar")
        tdv_omega = torch.load(folder + '/omega.pt',map_location=torch.device('cpu')).to(device)
        tdv_omega_latent = inv_softplus(torch.tensor(tdv_omega))
        learned_ode_func = nn_templates.CH_equations(omega_latent=tdv_omega_latent, device = device)
        learned_ode_func.omega.retain_grad()
        C = torch.load(folder + '/C.pt',map_location=torch.device('cpu')).to(device)
        B_weight = torch.linalg.cholesky(C)
        B = torch.nn.Linear(x_dim, x_dim, bias=False).to(device) # initialize B
        with torch.no_grad():
            B.weight.copy_(B_weight.to(device)) # set B = I
        N_ensem = 1 
        
        _, test_res, test_log_likelihood = da_methods._3DVar(learned_ode_func, true_obs_func, t_obs, y_obs_test, N_ensem, init_m, init_C_param, noise_R_true, device,
                                                save_filter_step={'mean'}, ode_options=dict(step_size=dt_solver), adjoint_options=dict(step_size=dt_solver), tqdm=None, time_varying_obs = False,  init_X= x0_test,
                                                B = B.weight, localization_radius = None, taper = None, C0=None, example = "CW")
        print("Computing gradient...")
        test_log_likelihood.backward()
        print(f"Gradient: {learned_ode_func.omega.grad}")
        
        
        print(cn, test_log_likelihood/n_obs)
        print((test_res['mean'] - x_truth_test).abs().mean())
        test_res['truth'] = x_truth_test
        test_res['y_obs'] = y_obs_test
        torch.save(test_res,f"../results3/{args.folder_name}/tdv_res_cn{cn}.pt")
        torch.save(test_log_likelihood,f"../results3/{args.folder_name}/tdv_ll_cn{cn}.pt")
        '''

        
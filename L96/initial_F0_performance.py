import os
import sys
module_path = os.path.abspath(os.path.join(os.getcwd(), '..'))

# Insert this path into the list of directories Python searches for modules
if module_path not in sys.path:
    sys.path.insert(0, module_path)
    
import torch
from torchEnKF import nn_templates
from torchdiffeq import odeint
import numpy as np
import argparse
import random
from examples import generate_data_ht as generate_data
from examples import utils

if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")


    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    parser = argparse.ArgumentParser()
    parser.add_argument("--x_dim", type = int, default = 40)
    parser.add_argument("--t_obs_step", type = float, default = 0.05)
    parser.add_argument("--n_obs", type = int, default = 1200)
    parser.add_argument("--coef_noise_param", type = float, default = 1.0, help = "Choices are [0.7, 0.8, 0.9, 1.0, 1.1]")
    parser.add_argument("--sim_nums", type = int, help = "id of simulation number to run, choices: [0,1,2,3,4]", default = 0)
    parser.add_argument("--folder_name", help = "name of folder for experiments")

    args = parser.parse_args()

    ######### Define reference model #########
    x_dim = args.x_dim 
    true_F = 8.
    true_coeff = torch.tensor([8., 0., 0., -1, 0., 0., 0., 0., 0., 0., 0., -1., 0., 0., 0., 0., 1., 0.], device=device)
    true_ode_func = nn_templates.Lorenz96_dict_param(true_coeff, device, x_dim).to(device)
    t_obs_step = args.t_obs_step
    
    ######### Warmup: Draw x0 from the L96 limit cycle. Can be ignored for problems with a smaller scale. #########
    train_size = 8
    val_size = 4
    test_size = 4
    with torch.no_grad():
        x0_warmup = torch.distributions.MultivariateNormal(torch.zeros(x_dim), covariance_matrix=25 * torch.eye(x_dim)).sample().to(device)
        t_warmup = 60 * torch.arange(0., train_size + test_size + 1 + val_size).to(device)
        x0_train_and_test = odeint(true_ode_func, x0_warmup, t_warmup, method='rk4', options=dict(step_size=t_obs_step))[1:]
        x0_train = x0_train_and_test[:train_size] # Shape: (train_size, x_dim)
        x0_val = x0_train_and_test[train_size:train_size + val_size] # Shape: (val_size, x_dim)
        x0_test = x0_train_and_test[(train_size + val_size):]
    
    ######### For computing forecast RMSE only: Draw P=500 points from the L96 limit cycle to computer forecast RMSE. ########
    with torch.no_grad():
        x0_warmup = torch.distributions.MultivariateNormal(torch.zeros(x_dim), covariance_matrix=25 * torch.eye(x_dim)).sample((50,)).to(device)
        t_warmup = torch.cat((torch.tensor([0.]), torch.arange(80.,280.,20.))).to(device)
        x0_fc = odeint(true_ode_func, x0_warmup, t_warmup, method='rk4', options=dict(step_size=t_obs_step))[1:].reshape(-1, x_dim) # Shape: (P, x_dim)

    for sim_num in range(args.sim_nums):
        init_coeff = torch.load(f"../initial_coefs/coef_{args.coef_noise_param}_sim{sim_num}.pt").to(device)
        learned_ode_func = nn_templates.Lorenz96_correction(init_coeff, x_dim).to(device)
        
        with torch.no_grad():
            true_fc, _ = generate_data.generate(true_ode_func, None, torch.tensor([t_obs_step], device=device), x0_fc, None, None, device, ode_options=dict(step_size=t_obs_step))
            fc, _ = generate_data.generate(learned_ode_func, None, torch.tensor([t_obs_step], device=device), x0_fc, None, None, device, ode_options=dict(step_size=t_obs_step))
            forecast_rmse = torch.sqrt(utils.mse_loss(true_fc, fc))
    
            np.save(f"../results3/initial_models/testRMSE_cn{args.coef_noise_param}_sim{sim_num}_dx{args.x_dim}.npy", forecast_rmse.detach().cpu().numpy())
    

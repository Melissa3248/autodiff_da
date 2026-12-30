import torch
from torchEnKF import nn_templates
import matplotlib.pyplot as plt
from torchdiffeq import odeint 
import numpy as np
import os
os.makedirs("../initial_coefs")

device = 'cuda:0'
x_dim = 40
dt = 0.05
true_coeff = torch.tensor([8., 0., 0., -1, 0., 0., 0., 0., 0., 0., 0., -1., 0., 0., 0., 0., 1., 0.], device=device)

n_sims = 10
noise_scales = [0.5, 1.0, 1.5,2.0,3.0] 
coefs = []
for sim in range(n_sims):
    for noise in noise_scales:

        
        pert_0, pert_1, pert_2 = 1*noise, 0.1*noise, 0.01*noise
        pert_diag = torch.cat( (pert_0 * torch.ones(1), pert_1 * torch.ones(5), pert_2 * torch.ones(12)) ).to(device)
        pert_cov = torch.diag(pert_diag)
        pert = torch.distributions.MultivariateNormal(torch.zeros(18, device=device), covariance_matrix=pert_cov).sample()
        init_coeff = true_coeff + pert
        init_ode_func = nn_templates.Lorenz96_correction(init_coeff, x_dim).to(device)

        torch.save(init_coeff.detach().cpu(), f"../initial_coefs/coef_{noise}_sim{sim}.pt")
        learned_ode_func = nn_templates.Lorenz96_correction(init_coeff, x_dim).to(device)
        # save initial model coefficients
        torch.save(learned_ode_func.state_dict(), f"../initial_coefs/weights_{noise}_sim{sim}.pt")





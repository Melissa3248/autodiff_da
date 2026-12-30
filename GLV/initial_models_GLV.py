import os
import sys
module_path = os.path.abspath(os.path.join(os.getcwd(), '..'))

# Insert this path into the list of directories Python searches for modules
if module_path not in sys.path:
    sys.path.insert(0, module_path)
    
import torch
import numpy as np
from torchEnKF import nn_templates

torch.manual_seed(8675309)

def softplus_inv(t):
  return torch.log(-1. + torch.exp(t))

class GLV(torch.nn.Module):
    def __init__(self, param_list, xstar_latent, N=10, scale = 1.0, device = 'cpu'):
        super().__init__()
        self.N = N
        self.scale = scale
        self.device = device 
        self.A_learnable = nn.Parameter(param_list.to(device), requires_grad = True)
        A_matrix = UpperBlockMatrix(nblocks = 4, block_size = int(N/4),param_list = self.A_learnable)
        self.A = self.construct_A(A_matrix())
        self.x_star_latent = nn.Parameter(xstar_latent.to(dtype=self.A.dtype, device=self.device), requires_grad = True) 
        self.r = self.construct_r()
        
    def construct_A(self, A):

        A =torch.triu(A, diagonal=1)
        A = A - A.T

        return A
        
    def construct_r(self):
        """
        Choose r so that x* = -A^{-1} r is positive.
        We sample a positive target x* and back-solve r = -A x*.
        """
        x_star = torch.nn.functional.softplus(self.x_star_latent)
        r = -self.A @ x_star
        return r
        
    def update_A_and_r(self):#, A):
        A_matrix = UpperBlockMatrix(nblocks = 4, block_size = int(N/4),param_list = self.A_learnable)
        self.A = self.construct_A(A_matrix()).to(self.device)
        self.r = self.construct_r().to(self.device)

    def forward(self, t, x):
        return x * (self.r + x @ self.A.T)
        
def construct_A_init(N, s, damp=0.0, device = 'cpu'):
    """
    Create structure of the "true" interaction matrix A for the experiments
    """
    
    A = torch.zeros((N, N), dtype=torch.float32, device=device)
    block =torch.triu( s* torch.ones((int(N/4),int(N/4))).to(device), diagonal=1)
    
    # diagonals
    for i in np.arange(0,N,int(N/4)):
        A[i:i+int(N/4), i:i+int(N/4)] = block
        
        off_diag = [0.05,0.01, -0.04]
        for j in range(1,len(np.arange(0,N,int(N/4)))):
            print(i,j, off_diag[j-1])
            block_shape = A[i:i+int(N/4),i+int(N/4)*j:i+int(N/4)*(j+1)].shape 
            A[i:i+int(N/4),i+int(N/4)*j:i+int(N/4)*(j+1)] = off_diag[j-1]*torch.ones(block_shape) 
            
            
    if damp != 0.0:
        A.fill_diagonal_(-damp)
    A = A - A.T
    return A

if __name__ == "__main__":
    dxs = [20, 52, 80, 100, 200, 300, 400, 500]
    num_sims = 10
    device = 'cpu'

    # load list of true coefs 
    flat_list = torch.load("../initial_coefs/GLV/A_param_list.pt").to(device)
    
    # create randomly generated initial As (the imposed block structure makes these invariant to dx)
    os.makedirs("../initial_coefs/GLV_new/", exist_ok = True)

    cns = [0.05, 0.1, 0.2, 0.5]
    sims = range(10)
    for sim in sims:
        for cn in cns:
            perturb_list = flat_list + torch.randn(len(flat_list))*cn
            torch.save(perturb_list, f"../initial_coefs/GLV_new/A_params_cn{cn}sim{sim}.pt")
    
    # initialize equilibrium points
    for dx in dxs:
        # create the equilibrium for the true model
        torch.save(torch.randn(dx), f"../initial_coefs/GLV_new/xstar_latent_true_dx{dx}.pt")
    
    for dx in dxs:
        
        xstar_latent_true = torch.load(f"../initial_coefs/GLV_new/xstar_latent_true_dx{dx}.pt").to(device)      
        for sim in sims:
            for cn in cns:
                xstar_latent = xstar_latent_true + torch.randn(xstar_latent_true.shape)*cn
                
                x_star_true = torch.nn.functional.softplus(xstar_latent_true)
                x_star_noisy = torch.nn.functional.softplus(xstar_latent)
                torch.save(xstar_latent, f"../initial_coefs/GLV_new/xstar_latent_dx{dx}_coef{cn}_sim{sim}.pt")
    
                
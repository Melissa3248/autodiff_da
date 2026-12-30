import torch

seed = 43
torch.manual_seed(seed)

cns = [0.01, 0.03, 0.05]
sims = range(10)
true_omega = 0.00113 

for cn in cns:
    for sim in sims:
        init_omega = torch.abs(0.00113 + torch.randn(1)*cn)
        torch.save(init_omega, f"../initial_coefs/CH/initial_omega_cn{cn}sim{sim}.pt")
        
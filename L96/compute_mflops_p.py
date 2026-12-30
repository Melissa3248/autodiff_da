import os

ps = [50, 75, 100, 150, 175,200]
dydxs=  [0.3,0.5,0.8]
for p in ps:
    for dydx in dydxs:
        print(p, dydx)
        os.system("cd ..")
        os.system(f"python examples/l96_correction_demo_hybrid.py --N_ensem 1 --x_dim 200 --lr_corr 1e-2 --lr_B 1e-3 --folder_name 'flops' --p {p} --method '3DVar' --time_varying_H True --dydx {dydx}")
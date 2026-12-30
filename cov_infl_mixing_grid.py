import numpy as np
import os
import pickle
import argparse 

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--example", type = str, default = "L96")
    args = parser.parse_args()

    infls =np.arange(1.0,1.11, 0.01)
    alphas =np.arange(0.,1.01, 0.05)
    
    if args.example == "L96":

        temp_job_folder = "L96_temp_job"

        for alpha in alphas:
            os.system(f"python examples/L96_filtering.py --tapering 5.0 --cov_inflation 1.05 --cov_mixing {alpha} --x_dim 200 --method 'Ens3DVar'")

        for infl in infls:
            os.system(f"python examples/L96_filtering.py --tapering 5.0 --cov_inflation {infl} --x_dim 200 --method 'EnKF'")
    elif args.example == "GLV":
        
        for infl in infls:
            print(infl)
            os.system(f"python examples/GLV_filtering.py --method 'EnKF' --time_varying_H_enkf True --dydx_enkf 0.5 --N_ensem_filter 300 --x_dim 300 --cov_infl_filter {infl}")
        
        for alpha in alphas:
            print(alpha)
            os.system(f"python examples/GLV_filtering.py --method 'Ens3DVar' --time_varying_H_enkf True --dydx_enkf 0.5 --N_ensem_filter 300 --x_dim 300 --cov_infl_filter 1.05 --alpha {alpha}")
    
    else:
        
        for infl in infls:
            print(infl)
            os.system(f"python examples/CW_filtering.py --method 'EnKF' --cov_inflation {infl}")
        
        for alpha in alphas:
            print(alpha)
            os.system(f"python examples/CW_filtering.py --method 'Ens3DVar' --cov_inflation 1.05 --alpha {alpha}")
        
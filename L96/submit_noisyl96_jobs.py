import numpy as np
import os
import pickle
import argparse
import sys
module_path = os.path.abspath(os.path.join(os.getcwd(), '..'))

# Insert this path into the list of directories Python searches for modules
if module_path not in sys.path:
    sys.path.insert(0, module_path)

# names a folder to be added in the current working directory named 'temp_job'
temp_job_folder = 'temp_job'


# creates a folder in the current working directory named 'temp_job'
def mkdir_p(dir):
    if not os.path.exists(dir):
        os.makedirs(dir)
mkdir_p(temp_job_folder)

# given input parameters, writes a .sh file and submits a sbatch job
def run_job(temp_job_folder, job_name, method, sim_num, coef_noise_param, lr_corr, learn_K = None, lr_Q = None, lr_B = None, lr_K= None, lr_alpha = None, lr_infl=None, taper = False):
    mkdir_p(temp_job_folder + "/l96_noise")
    job_file = f'{temp_job_folder}/l96_noise/{job_name}_{sim_num}_{coef_noise_param}_learnK{learn_K}_lrcorr{lr_corr}_lrq{lr_Q}_lrb{lr_B}_lrk{lr_K}_lralpha{lr_alpha}_lrinfl{lr_infl}.sh'
    with open(job_file,'w') as fh:
        fh.writelines("#!/bin/bash\n")
        #fh.writelines("#SBATCH --gres=gpu:a40:1\n") # number of nodes to allocate for this job
        fh.writelines("#SBATCH -G 1\n")
        fh.writelines("#SBATCH --cpus-per-task=4\n")
        fh.writelines("#SBATCH --time=08:00:00\n") # max amount of time for the job
        fh.writelines("#SBATCH --partition=willett-gpu\n")
        fh.writelines("#SBATCH --job-name={}_{}_{}_{}\n".format(job_name, sim_num, coef_noise_param, learn_K))
        fh.writelines("#SBATCH --output={}\n".format(temp_job_folder+ "/l96_noise/{}_{}_{}_{}.out".format(method, sim_num, coef_noise_param, learn_K)))
        fh.writelines("export MKL_THREADING_LAYER=GNU\n")
        fh.writelines("cd .. \n")
        fh.writelines("python examples/l96_correction_demo_hybrid.py ") # python script
        fh.writelines("--method '{}' ".format(method))
        fh.writelines("--x_dim 200 ")
        fh.writelines("--epochs 40 ")
        fh.writelines("--save_res True ")
        fh.writelines("--folder_name 'l96_noise' ")
        fh.writelines(f"--lr_corr {lr_corr} ")
        fh.writelines(f"--sim_num {sim_num} ")
        fh.writelines(f"--coef_noise_param {coef_noise_param} ")
        if method == "EnKF":
            fh.writelines("--tapering 5 ")
            fh.writelines("--N_ensem 25 ")
            fh.writelines(f"--lr_Q {lr_Q} ")
            fh.writelines("--cov_inflation 1.1 ")
            fh.writelines(f"--lr_covinfl {lr_infl} ")
        if method == "3DVar":
            fh.writelines("--N_ensem 1 ")
            if learn_K:
                fh.writelines(f"--learn_K {learn_K} ")
                fh.writelines(f"--lr_K {lr_K} ")
            else:
                fh.writelines(f"--lr_B {lr_B} ")
                if taper: 
                    fh.writelines(f"--tapering 5 ")
        if method == "Ens3DVar":
            fh.writelines("--N_ensem 25 ")
            fh.writelines(f"--tapering 5 ")
            fh.writelines(f"--lr_B {lr_B} ")
            fh.writelines(f"--lr_Q {lr_Q} ")
            fh.writelines("--cov_inflation 1.05 ")
            fh.writelines("--alpha 0.5 ")
            fh.writelines(f"--lr_alpha {lr_alpha} ")
    #os.system('sbatch {}'.format(job_file)) 


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", type = bool, default = False)
    args = parser.parse_args()

    methods = ['EnKF','Ens3DVar', "3DVar"]
    coef_noise_params = [0.5, 1.0, 1.5, 2.0,  3.0] 
    dx = 200

    if args.tune:
        
        sim_nums = [0] 

        lr_corrs = [5e-2,5e-3, 1e-2, 1e-3, 1e-4] 
        lr_Ks = [5e-3,5e-2,5e-3,1e-2,1e-3,1e-4] 
        lr_Qs = [1e-1,1e-2,1e-3,1e-4] 
        lr_Bs = [5e-3,1e-2,1e-3,1e-4] 
        lr_alphas = [1e-2,1e-3]
        lr_covinfls = [1e-2,1e-3]
        count = 0
        for method in methods:
            for coef_noise_param in coef_noise_params:
                for sim_num in sim_nums:
        
                    job_name = method
                    if method == "EnKF":
                        for lr_corr in lr_corrs:
                            for lr_Q in lr_Qs:
                                for lr_infl in lr_covinfls:
                                    run_job(temp_job_folder, job_name, method,sim_num, coef_noise_param, lr_corr=lr_corr, lr_Q = lr_Q, lr_infl =lr_infl)
                                    count +=1 
                    elif method == "3DVar":
                        for lr_corr in lr_corrs:
                            for lr_K in lr_Ks:
                                run_job(temp_job_folder, job_name, method, sim_num, coef_noise_param, lr_corr=lr_corr , lr_K = lr_K, learn_K = True )
                            for lr_B in lr_Bs:
                                run_job(temp_job_folder, job_name, method, sim_num, coef_noise_param, lr_corr=lr_corr, lr_B = lr_B)
                    else: # Ens3DVar
                        for lr_corr in lr_corrs:
                            for lr_B in lr_Bs:
                                for lr_Q in lr_Qs:
                                    for lr_alpha in lr_alphas:
                                        run_job(temp_job_folder, job_name, method, sim_num, coef_noise_param, lr_corr=lr_corr, lr_B = lr_B, lr_Q = lr_Q, lr_alpha = lr_alpha)
        print(count)
    else:
        sim_nums = [1,2,3,4,5,6,7,8,9]
        
        with open("../results3/hyperparams/3dvar_noise_200.pkl", "rb") as f: # 'wb' for write binary
            params_B=pickle.load(f)
        with open("../results3/hyperparams/3dvark_noise_200.pkl", "rb") as f: # 'wb' for write binary
            params_K=pickle.load(f)

        params_ens = {0.5: [0.001, 0.01, 0.1, 0.01],
                         1.0: [0.01, 0.01, 0.1, 0.01],
                         1.5: [0.01, 0.01, 0.1, 0.01],
                         2.0: [0.01, 0.01, 0.1, 0.01],
                         3.0: [0.01, 0.01, 0.1, 0.01]}
        params_Q = {0.5: [0.001, 0.1, 0.01],
                 1.0: [0.001, 0.1, 0.01],
                 1.5: [0.01, 0.1, 0.01],
                 2.0: [0.01, 0.1, 0.01],
                 3.0: [0.01, 0.1, 0.01]}

        for method in methods:
            for coef_noise_param in coef_noise_params:
                for sim_num in sim_nums:
                    job_name = method
                    if method == "EnKF":
                        run_job(temp_job_folder, job_name, method,sim_num, coef_noise_param, lr_corr=params_Q[coef_noise_param][0], lr_Q = params_Q[coef_noise_param][1], lr_infl = params_Q[coef_noise_param][2])
                    elif method == "3DVar":
                        run_job(temp_job_folder, job_name, method, sim_num, coef_noise_param, lr_corr=params_K[coef_noise_param][0], lr_K = params_K[coef_noise_param][1], learn_K = True )
                        run_job(temp_job_folder, job_name, method, sim_num, coef_noise_param, lr_corr=params_B[coef_noise_param][0], lr_B = params_B[coef_noise_param][1])
                    else: # ens3dvar
                        run_job(temp_job_folder, job_name, method, sim_num, coef_noise_param, lr_corr=params_ens[coef_noise_param][0], lr_B = params_ens[coef_noise_param][1], lr_Q = params_ens[coef_noise_param][2], lr_alpha = params_ens[coef_noise_param][3])
                    

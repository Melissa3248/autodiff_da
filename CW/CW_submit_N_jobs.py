import numpy as np
import os
import pickle
import argparse 

# names a folder to be added in the current working directory named 'temp_job'
temp_job_folder = 'CW_temp_job'


# creates a folder in the current working directory named 'temp_job'
def mkdir_p(dir):
    if not os.path.exists(dir):
        os.makedirs(dir)
mkdir_p(temp_job_folder)

# given input parameters, writes a .sh file and submits a sbatch job
def run_job(temp_job_folder, job_name, method, r, 
            lr_corr, learn_K = None, lr_Q = None, lr_B = None, lr_K= None, lr_covinfl = None, lr_alpha = None,
            taper = None, sim_num = 0, N = None, alpha = 0.5, save_res = False, cov_inflation = 1.05):
    mkdir_p(f"{temp_job_folder}/CW_N")
    job_file = f'{temp_job_folder}/CW_N/{job_name}_{r}_N{N}_lrcorr{lr_corr}_lrq{lr_Q}_lrb{lr_B}_lrk{lr_K}_sim{sim_num}.sh'
    with open(job_file,'w') as fh:
        fh.writelines("#!/bin/bash\n")
        fh.writelines("#SBATCH -G 1\n")
        fh.writelines("#SBATCH --cpus-per-task=4\n")
        fh.writelines("#SBATCH --time=05:00:00\n") # max amount of time for the job
        fh.writelines("#SBATCH --partition=willett-gpu\n")
        fh.writelines("#SBATCH --job-name={}_{}_{}\n".format(sim_num, N,job_name))
        fh.writelines("#SBATCH --output={}\n".format(temp_job_folder+ "/CW_N/{}_{}_{}.out".format(method, N,sim_num)))
        fh.writelines("export MKL_THREADING_LAYER=GNU\n")
        fh.writelines("cd .. \n")
        fh.writelines("python examples/CW_param_estim.py ") # python script
        fh.writelines("--method '{}' ".format(method))
        fh.writelines("--coef_noise_param 0.05 ")
        fh.writelines("--epochs 40 ") 
        fh.writelines("--folder_name 'CW_N' ")
        fh.writelines(f"--r {r} ")
        fh.writelines(f"--sim_num {sim_num} ")
        fh.writelines(f"--lr_corr {lr_corr} ")
        if method == "EnKF":
            fh.writelines(f"--N_ensem {N} ")
            fh.writelines(f"--lr_Q {lr_Q} ")
            fh.writelines(f"--cov_inflation {cov_inflation} ")
            fh.writelines(f"--lr_covinfl {lr_covinfl} ")
            if N is not None:
                fh.writelines(f"--N_ensem {N} ")
        if method == "3DVar":
            fh.writelines("--N_ensem 1 ")
            if learn_K:
                fh.writelines(f"--learn_K {learn_K} ")
                fh.writelines(f"--lr_K {lr_K} ")
            else:
                fh.writelines(f"--lr_B {lr_B} ")

        if method == "Ens3DVar":
            if N is not None:
                fh.writelines(f"--N_ensem {N} ")

            fh.writelines(f"--lr_Q {lr_Q} ")
            fh.writelines(f"--cov_inflation {cov_inflation} ")
            
            fh.writelines(f"--lr_B {lr_B} ")
            fh.writelines(f"--alpha {alpha} ")
            fh.writelines(f"--lr_alpha {lr_alpha} ")
        if save_res:
            fh.writelines("--save_res True ")

    os.system('sbatch {}'.format(job_file)) 

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", type = bool)
    args = parser.parse_args()
    
    methods = ["EnKF", "Ens3DVar"]
    Ns = [5,10,35,50]
    r = 1.0

    if args.tune:
        
        sim_nums = [6,7,8,9]#[2,3,4,5]#[0,1]#,2,3,4,5,6,7,8,9] 
        
        lr_corrs = [5e-3, 1e-2, 1e-3, 1e-4] 
        lr_Bs = [1e-2, 5e-3,  1e-3, 1e-4]
        lr_Qs = [1e-1, 1e-2, 1e-3, 1e-4]
        lr_Ks = [1e-2, 5e-3,  1e-3, 1e-4]
        lr_alphas = [1e-2,1e-3]
        lr_covinfls = [1e-2,1e-3]
        count = 0
        for method in methods:
            for N in Ns:
                for i in sim_nums: 
                    job_name = method
                    for lr_corr in lr_corrs:
                        if method == "EnKF":
                            for lr_Q in lr_Qs:
                                for lr_covinfl in lr_covinfls:
                                    run_job(temp_job_folder, job_name, method, r,lr_corr=lr_corr, lr_Q = lr_Q, sim_num = i, lr_covinfl = lr_covinfl, save_res = True, cov_inflation = 1.1, N = N)
                                    count += 1
                        
                        
                        else: # Ens3DVar
                            for lr_B in lr_Bs:
                                for lr_Q in lr_Qs:
                                    for lr_alpha in lr_alphas:
                                        run_job(temp_job_folder, job_name, method, r, lr_corr = lr_corr, lr_B = lr_B, lr_Q = lr_Q, sim_num = i, lr_alpha =lr_alpha, N=N,save_res = True)
                                        count += 1
        print(count)

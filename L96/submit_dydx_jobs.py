import os
import pickle
import argparse

# names a folder to be added in the current working directory named 'temp_job'
temp_job_folder = 'temp_job'

# creates a folder in the current working directory named 'temp_job'
def mkdir_p(dir):
    if not os.path.exists(dir):
        os.makedirs(dir)
mkdir_p(temp_job_folder)

# given input parameters, writes a .sh file and submits a sbatch job
def run_job(temp_job_folder, job_name, method, dydx, lr_corr, learn_K = None, lr_Q = None, lr_B = None, lr_K= None, sim_num = 0, cov_inf = 1.1, lr_covinfl = None, taper = False, lr_taper = None,lr_alpha = None):
    mkdir_p(temp_job_folder + "/dydx")
    job_file = f'{temp_job_folder}/dydx/{job_name}_{dydx}_learnK{learn_K}_lrcorr{lr_corr}_lrq{lr_Q}_lrb{lr_B}_lrk{lr_K}_lralpha{lr_alpha}_lrinfl{lr_covinfl}_lrtaper{lr_taper}.sh'
    with open(job_file,'w') as fh:
        fh.writelines("#!/bin/bash\n")
        fh.writelines("#SBATCH -G 1\n")
        fh.writelines("#SBATCH --cpus-per-task=4\n")
        fh.writelines("#SBATCH --time=08:00:00\n") # max amount of time for the job
        fh.writelines("#SBATCH --partition=willett-gpu\n")
        fh.writelines("#SBATCH --job-name={}_{}_{}\n".format(job_name, dydx, learn_K))
        fh.writelines("#SBATCH --output={}\n".format(temp_job_folder+ "/dydx/{}_{}_{}.out".format(method, dydx, learn_K)))
        fh.writelines("cd .. \n")
        fh.writelines("python examples/l96_correction_demo_hybrid.py ") # python script
        fh.writelines("--method '{}' ".format(method))
        fh.writelines("--x_dim 200 ")
        fh.writelines("--epochs 40 ")
        fh.writelines(f"--lr_corr {lr_corr} ")
        fh.writelines(f"--dydx {dydx} ")
        fh.writelines("--folder_name 'dydx' ")
        fh.writelines(f"--sim_num {sim_num} ")
        fh.writelines("--save_res True ")
        if method == "EnKF":
            fh.writelines("--tapering 5 ")
            fh.writelines("--N_ensem 25 ")
            fh.writelines(f"--cov_inflation {cov_inf} ")
            fh.writelines(f"--lr_covinfl {lr_covinfl} ")
            fh.writelines(f"--lr_Q {lr_Q} ")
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
            fh.writelines("--tapering 5 ")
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

    methods = ['EnKF',"Ens3DVar", '3DVar']
    dydxs = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
    dx = 200
    if args.tune:
        
        sim_nums = [0] 
        
        lr_corrs = [ 1e-2,1e-3,1e-4]
        lr_Bs = [  1e-2, 1e-3, 1e-4]
        lr_Qs = [ 1e-1, 1e-2, 1e-3]
        lr_Ks = [  1e-2, 1e-3, 1e-4]

        lr_alphas = [1e-2,1e-3]
        lr_covinfls = [1e-2,1e-3]
        count = 0

        for method in methods:
            for sim in sim_nums:
                for dydx in dydxs:
                    job_name = method
        
                    if method == "EnKF":
                        cov_inf = 1.1
                        for lr_corr in lr_corrs:
                            for lr_Q in lr_Qs:
                                for lr_covinfl in lr_covinfls:
                                    run_job(temp_job_folder, job_name, method, dydx,lr_corr=lr_corr, lr_Q = lr_Q, sim_num = sim, cov_inf = cov_inf, lr_covinfl = lr_covinfl)
                                    count += 1
                    elif method == "3DVar":
                        for lr_corr in lr_corrs:
                            for lr_B in lr_Bs:
                                run_job(temp_job_folder, job_name, method, dydx,lr_corr=lr_corr, lr_B = lr_B , sim_num = sim)
                            for lr_K in lr_Ks:
                                run_job(temp_job_folder, job_name, method, dydx,lr_corr=lr_corr, lr_K = lr_K, learn_K = True, sim_num = sim) 
                    else: # Ens3DVar
                        for lr_corr in lr_corrs:
                            for lr_B in lr_Bs:
                                for lr_Q in lr_Qs:
                                    for lr_alpha in lr_alphas:
                                        run_job(temp_job_folder, job_name, method, dydx,lr_corr=lr_corr, lr_B = lr_B, lr_Q = lr_Q, lr_alpha = lr_alpha, sim_num = sim) 
        print(count)                
    else:
        sim_nums = [1,2,3,4,5,6,7,8,9]
        with open("../results3/hyperparams/3dvar_dydx_200.pkl", "rb") as f: 
            params_B=pickle.load(f)
        with open("../results3/hyperparams/3dvark_dydx_200.pkl", "rb") as f: 
            params_K=pickle.load(f)

        params_ens = {0.1: [0.01, 0.01, 0.1, 0.01],
                     0.2: [0.01, 0.001, 0.1, 0.01],
                     0.3: [0.01, 0.0001, 0.1, 0.01],
                     0.4: [0.01, 0.01, 0.1, 0.01],
                     0.5: [0.01, 0.01, 0.1, 0.01],
                     0.6: [0.01, 0.01, 0.1, 0.01],
                     0.7: [0.01, 0.01, 0.1, 0.01],
                     0.8: [0.01, 0.01, 0.1, 0.01],
                     0.9: [0.01, 0.01, 0.1, 0.01]}
        params_Q = {0.1: [0.01, 0.1, 0.001], 0.2: [0.01, 0.1, 0.001], 0.3: [0.01, 0.1, 0.01], 0.4: [0.01, 0.1, 0.01], 0.5: [0.01, 0.1, 0.01], 0.6: [0.01, 0.1, 0.01], 0.7: [0.01, 0.1, 0.01], 0.8: [0.01, 0.1, 0.01], 0.9: [0.01, 0.1, 0.01]}

        for method in methods:
            for sim in sim_nums:
                for dydx in dydxs:
                    job_name = method
        
                    if method == "EnKF":
                        cov_inf = 1.1
                        run_job(temp_job_folder, job_name, method, dydx,lr_corr=params_Q[dydx][0], lr_Q = params_Q[dydx][1], sim_num = sim, cov_inf = cov_inf, lr_covinfl = params_Q[dydx][2])
        
                    elif method == '3DVar':                        
                        # 3dvar learn C, no taper
                        run_job(temp_job_folder, job_name, method, dydx,lr_corr=params_B[dydx][0], lr_B = params_B[dydx][1] , sim_num = sim)
                        
                        # 3dvar learn k
                        run_job(temp_job_folder, job_name, method, dydx,lr_corr=params_K[dydx][0], lr_K = params_K[dydx][1], learn_K = True, sim_num = sim) 
                    else:
                        run_job(temp_job_folder, job_name, method, dydx,lr_corr=params_ens[dydx][0], lr_B = params_ens[dydx][1], lr_Q = params_ens[dydx][2], lr_alpha = params_ens[dydx][3], sim_num = sim) 
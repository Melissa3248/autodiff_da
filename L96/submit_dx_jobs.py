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
def run_job(temp_job_folder, job_name, method, dx, lr_corr, learn_K = None, lr_Q = None, lr_B = None, lr_K= None, taper = None, lr_taper = None, covinfl = None, lr_covinfl = None, sim_num = 0, N = None, lr_alpha = None):
    mkdir_p(f"{temp_job_folder}/dx")
    job_file = f'{temp_job_folder}/dx/{job_name}_{dx}_learnK{learn_K}_lrcorr{lr_corr}_lrq{lr_Q}_lrb{lr_B}_lrk{lr_K}_lralpha{lr_alpha}_lrtaper{lr_taper}_lrinfl{lr_covinfl}_sim{sim_num}.sh'
    with open(job_file,'w') as fh:
        fh.writelines("#!/bin/bash\n")
        fh.writelines("#SBATCH -G 1\n")
        fh.writelines("#SBATCH --cpus-per-task=4\n")
        fh.writelines("#SBATCH --time=08:00:00\n") # max amount of time for the job
        fh.writelines("#SBATCH --partition=willett-gpu\n")
        fh.writelines("#SBATCH --job-name={}_{}_{}\n".format(job_name, dx, learn_K))
        fh.writelines("#SBATCH --output={}\n".format(temp_job_folder+ "/dx/{}_{}_{}.out".format(method, dx, learn_K)))
        fh.writelines("cd .. \n")
        fh.writelines("python examples/l96_correction_demo_hybrid.py ") # python script
        fh.writelines("--method '{}' ".format(method))
        fh.writelines(f"--x_dim {dx} ")
        fh.writelines("--epochs 40 ") # change back to 30
        fh.writelines("--folder_name 'dx' ")#'dx' ")
        fh.writelines(f"--sim_num {sim_num} ")
        fh.writelines("--save_res True ")
        fh.writelines(f"--lr_corr {lr_corr} ")
        if method == "EnKF":
            fh.writelines("--tapering 5 ")
            if not(lr_taper is None):
                fh.writelines(f"--lr_taper {lr_taper} ")
            fh.writelines(f"--lr_Q {lr_Q} ")
            fh.writelines("--cov_inflation 1.1 ")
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
                if taper == True:
                    fh.writelines("--tapering 5 ")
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
    
    methods = ["3DVar" , "EnKF", "Ens3DVar"]
    dxs = [20, 40, 80, 100, 150, 175, 200]

    if args.tune:
        sim_nums = [0]
    
        lr_corrs = [ 1e-2, 1e-3, 1e-4]
        lr_Bs = [ 1e-2, 1e-3, 1e-4]
        lr_Ks = [ 1e-2, 1e-3, 1e-4]
        lr_Qs = [1e-1, 1e-2, 1e-3, 1e-4]

        lr_covinfls = [1e-2,1e-3]
        lr_alphas = [1e-2,1e-3]

        count = 0
        for method in methods:
            for dx in dxs:
                for i in sim_nums:
                    for lr_corr in lr_corrs:
                        job_name = method
                        if method == "EnKF":
                            for lr_Q in lr_Qs:
                                for lr_covinfl in lr_covinfls:
                                    run_job(temp_job_folder, job_name, method, dx,lr_corr=lr_corr, lr_Q = lr_Q, lr_covinfl = lr_covinfl, sim_num = i, N = 25)
                                    count += 1
                                
                        elif method == "3DVar":
                            # 3DVar learn K
                            for lr_K in lr_Ks:
                                run_job(temp_job_folder, job_name, method, dx,lr_corr=lr_corr, lr_K = lr_K, learn_K = True, sim_num = i )
                                
                            # 3DVar learn C
                            for lr_B in lr_Bs:
                                run_job(temp_job_folder, job_name, method, dx,lr_corr=lr_corr, lr_B = lr_B, sim_num=i)
                        else: # Ens 3DVar
                            for lr_B in lr_Bs:
                                for lr_Q in lr_Qs:
                                    for lr_alpha in lr_alphas:
                                        run_job(temp_job_folder, job_name, method, dx,lr_corr=lr_corr, lr_B = lr_B, lr_Q = lr_Q, lr_alpha = lr_alpha, sim_num=i,N=25)
        print(count)
    else:
        sim_nums = [1,2,3,4,5,6,7,8,9] 

        with open("../results3/hyperparams/3dvark_dx_new.pkl", "rb") as f:
            params_K= pickle.load(f)
        with open("../results3/hyperparams/3dvar_dx.pkl", "rb") as f:
            params_B= pickle.load(f)

        
        params_ens = {20: [0.01, 0.01, 0.1, 0.01],
 40: [0.01, 0.01, 0.1, 0.01],
 80: [0.01, 0.01, 0.1, 0.01],
 100: [0.01, 0.01, 0.1, 0.01],
 150: [0.01, 0.01, 0.1, 0.01],
 175: [0.01, 0.01, 0.1, 0.01],
 200: [0.01, 0.01, 0.1, 0.01]}

        params_Q = {20: [0.01, 0.1, 0.01],
 40: [0.001, 0.1, 0.01],
 80: [0.01, 0.1, 0.01],
 100: [0.01, 0.1, 0.01],
 150: [0.001, 0.1, 0.01],
 175: [0.01, 0.1, 0.01],
 200: [0.01, 0.1, 0.01]}
        
        for method in methods:
            for dx in dxs:
                for i in sim_nums:
                    job_name = method
                    if method == "EnKF":
                        lr_corr = params_Q[dx][0]
                        lr_Q = params_Q[dx][1]
                        lr_covinfl = params_Q[dx][2]

                        run_job(temp_job_folder, job_name, method, dx,lr_corr=lr_corr, lr_Q = lr_Q, lr_covinfl = lr_covinfl, sim_num = i, N = 25)

                
                    elif method == "3DVar":
                        # 3DVar learn K
                        run_job(temp_job_folder, job_name, method, dx,lr_corr=params_K[dx][0], lr_K = params_K[dx][1], learn_K = True, sim_num = i )
                            
                        # 3DVar learn C, no tapering
                        run_job(temp_job_folder, job_name, method, dx,lr_corr=params_B[dx][0], lr_B = params_B[dx][1], sim_num=i)
                    else: # Ens3DVar
                        run_job(temp_job_folder, job_name, method, dx,lr_corr=params_ens[dx][0], lr_B = params_ens[dx][1], lr_Q = params_ens[dx][2], lr_alpha = params_ens[dx][3], sim_num=i)
                        

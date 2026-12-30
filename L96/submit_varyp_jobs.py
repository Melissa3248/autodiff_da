import os
import pickle
import argparse

# names a folder to be added in the current working directory named 'temp_job'
temp_job_folder = 'temp_job/B_dxp'


# creates a folder in the current working directory named 'temp_job'
def mkdir_p(dir):
    if not os.path.exists(dir):
        os.makedirs(dir)
mkdir_p(temp_job_folder)

# given input parameters, writes a .sh file and submits a sbatch job
def run_job(temp_job_folder, job_name, method, dx, p, lr_corr, lr_B = None, dydx = 1,  taper = None, sim_num = 0):
    mkdir_p(f"{temp_job_folder}/dx")
    job_file = f'{temp_job_folder}/{job_name}_p{p}_{dx}_lrcorr{lr_corr}_lrb{lr_B}_sim{sim_num}.sh'
    with open(job_file,'w') as fh:
        fh.writelines("#!/bin/bash\n")
        fh.writelines("#SBATCH -G 1\n")
        fh.writelines("#SBATCH --time=06:00:00\n") # max amount of time for the job
        fh.writelines("#SBATCH --partition=willett-gpu\n")
        fh.writelines("#SBATCH --job-name={}_{}\n".format(job_name, p))
        fh.writelines("#SBATCH --output={}\n".format(temp_job_folder+ "/{}_{}.out".format(method, p)))
        fh.writelines("cd .. \n")
        fh.writelines("python examples/l96_correction_demo_ht.py ") # python script
        fh.writelines("--method '{}' ".format(method))
        fh.writelines(f"--x_dim {dx} ")
        fh.writelines("--epochs 50 ") # change back to 30
        fh.writelines("--folder_name 'B_dxp' ")
        fh.writelines("--time_varying_H True ")
        fh.writelines(f"--sim_num {sim_num} ")
        fh.writelines(f"--lr_corr {lr_corr} ")
        fh.writelines(f"--dydx {dydx} ")
        fh.writelines("--N_ensem 1 ")
        fh.writelines(f"--lr_B {lr_B} ")
        fh.writelines(f"--p {p} ")
        if taper == True:
            fh.writelines("--tapering 5 ")
    os.system('sbatch {}'.format(job_file)) 

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", type = bool, default = False)
    args = parser.parse_args()
    
    ps = [50,75, 100, 150, 175]
    dx = 200
    method = "3DVar"
    dydxs = [0.3, 0.5, 0.8]

    if args.tune:
        lr_corrs = [ 1e-2, 1e-3, 1e-4] 
        lr_Bs = [1e-1, 1e-2, 1e-3, 1e-4]
        for dydx in dydxs:
            for p in ps:
                for i in [0]:
                    job_name = method
                    for lr_corr in lr_corrs:
                        for lr_B in lr_Bs:
                            run_job(temp_job_folder, job_name, method, dx, p, lr_corr=lr_corr, lr_B = lr_B, dydx = dydx, sim_num=i)
    else:
        with open("../results3/hyperparams/3dvar_p0.8.pkl", "rb") as f: 
            params_08= pickle.load(f)
        with open("../results3/hyperparams/3dvar_p0.5.pkl", "rb") as f: 
            params_05= pickle.load(f)
        with open("../results3/hyperparams/3dvar_p0.3.pkl", "rb") as f: 
            params_03= pickle.load(f)

        for p in ps:
            for i in range(1,10):
                job_name = method
                run_job(temp_job_folder, job_name, method, dx, p, lr_corr=params_03[p][0], lr_B = params_03[p][1], dydx = 0.3, sim_num=i)
        
        for p in ps:
            for i in range(1,10):
                job_name = method
                run_job(temp_job_folder, job_name, method, dx, p, lr_corr=params_05[p][0], lr_B = params_05[p][1], dydx = 0.5, sim_num=i)
        
        for p in ps:
            for i in range(1,10):
                job_name = method
                run_job(temp_job_folder, job_name, method, dx, p, lr_corr=params_08[p][0], lr_B = params_08[p][1], dydx = 0.8, sim_num=i)

                
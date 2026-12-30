import pickle
import numpy as np 
import os
import argparse

def get_best_params(vals, lr_corrs, lr_das, folder, lr_das2 = [None], lr_covinfls = [None], lr_alphas = [None], tune = "val_LL", method = "3dvar learn K"):
    global count
    params = {}
    for v in vals:
        best_loss = -10**16
        for lr_corr in lr_corrs:
            for lr_da in lr_das:
                for lr_covinfl in lr_covinfls:
                    for lr_da2 in lr_das2:
                        for lr_alpha in lr_alphas:
                            try:

                                if "EnKF" in folder:
                                    folder_c = folder.format(lr_covinfl, lr_corr, lr_da, v)
                                elif method == "Ens3DVar":
                                    folder_c = folder.format(lr_alpha,lr_corr,lr_da, lr_da2, v)
                                else:
                                    folder_c = folder.format(lr_corr, lr_da, v)
        
                                if tune == "val_LL":
                                    data = np.load(f"{folder_c}/monitor.npy")[-10:,3].mean()
                                else: 
                                    # tune with training filter rmse
                                    data = -np.load(f"{folder_c}/monitor.npy")[-10:,1].mean()

                            except:

                                data = -50**16
        
                            if data > best_loss:
                                if method == "EnKF":
                                    params[v] = [lr_corr, lr_da, lr_covinfl]
                                elif method == "Ens3DVar":
                                    params[v] = [lr_corr, lr_da, lr_da2, lr_alpha]
                                else: # 3DVar methods
                                    params[v] = [lr_corr, lr_da]
                                best_loss = data
                        
    return params

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--tune_r", type = bool, default = False)
    parser.add_argument("--tune_cn", type = bool, default = False)
    parser.add_argument("--tune_N", type = bool, default = False)
    args = parser.parse_args()

    if args.tune_cn:
            
        for sim in range(10):
            cns =  [0.01, 0.03, 0.05]
            lr_corrs = [5e-3, 1e-2, 1e-3]
            lr_Bs = [1e-2, 5e-3,  1e-3]
            lr_Qs = [1e-1, 1e-2, 1e-3]
            lr_Ks = [1e-2, 5e-3,  1e-3]
            lr_alphas = [1e-2, 1e-3]
            lr_covinfls = [1e-2,1e-3]

            
            
            count = 0
            
            folder = '../results3/CW_cn/CW_3DVar_p6_inflNone_lrinflNone_N1_alphaNone_lralphaNone_dx6_varyHFalse_dydx1_L20_epochs40_learnKFalse_taperNone_lrtaperNone_clipgradFalse_lrcorr{}_lrKNone_lrB{}_lrQNone_cn{}_' + f'sim{sim}_dtstep10.0_r0.1'
            params_B = get_best_params(cns, lr_corrs, lr_Bs, folder, method = "3dvar learn C")
            os.makedirs("../results3/hyperparams/CW", exist_ok = True)
            with open(f"../results3/hyperparams/CW/3dvar_cns_sim{sim}.pkl", "wb") as f: # 'wb' for write binary
                pickle.dump(params_B, f)
            print(params_B)
            
            
            print("##########################################################")
            count = 0
            folder = '../results3/CW_cn/CW_3DVar_pNone_inflNone_lrinflNone_N1_alphaNone_lralphaNone_dx6_varyHFalse_dydx1_L20_epochs40_learnKTrue_taperNone_lrtaperNone_clipgradFalse_lrcorr{}_lrK{}_lrBNone_lrQNone_cn{}_' + f'sim{sim}_dtstep10.0_r0.1'
            params_K = get_best_params(cns, lr_corrs, lr_Ks, folder, method = "3dvar learn K")
            
            with open(f"../results3/hyperparams/CW/3dvar_learnK_cns_sim{sim}.pkl", "wb") as f: # 'wb' for write binary
                pickle.dump(params_K, f)
            print(params_K)
            print("count ", count)
            
        
            print("##########################################################")
            folder = '../results3/CW_cn/CW_EnKF_pNone_infl1.1_lrinfl{}_N25_alphaNone_lralphaNone_dx6_varyHFalse_dydx1_L20_epochs40_learnKFalse_taperNone_lrtaperNone_clipgradFalse_lrcorr{}_lrKNone_lrBNone_lrQ{}_cn{}_'+ f'sim{sim}_dtstep10.0_r0.1'
            params_Q = get_best_params(cns, lr_corrs, lr_Qs, folder, lr_covinfls = lr_covinfls, method = "EnKF")
            with open(f"../results3/hyperparams/CW/enkf_cns_sim{sim}.pkl", "wb") as f: # 'wb' for write binary
                pickle.dump(params_Q, f)
            print(params_Q)
        
            
            
            print("##########################################################")
                    
            folder = '../results3/CW_cn/CW_Ens3DVar_p6_infl1.05_lrinflNone_N25_alpha0.5_lralpha{}_dx6_varyHFalse_dydx1_L20_epochs40_learnKFalse_taperNone_lrtaperNone_clipgradFalse_lrcorr{}_lrKNone_lrB{}_lrQ{}_cn{}_'+f'sim{sim}_dtstep10.0_r0.1'
            params_ens = get_best_params(cns, lr_corrs, lr_Bs, folder, lr_das2 = lr_Qs,lr_covinfls = lr_covinfls, lr_alphas = lr_alphas, method = "Ens3DVar")
            with open(f"../results3/hyperparams/CW/ens3dvar_cns_sim{sim}_cn0.03.pkl", "wb") as f: # 'wb' for write binary
                pickle.dump(params_ens, f)
            print(params_ens)
            
    if args.tune_r:

        cn = 0.03
        for sim in range(10): 
            rs =  [0.01, 0.1, 0.3, 0.7, 1.0]
            lr_corrs = [5e-3, 1e-2, 1e-3]
            lr_Bs = [1e-2, 5e-3,  1e-3]
            lr_Qs = [1e-1, 1e-2, 1e-3]
            lr_Ks = [1e-2, 5e-3,  1e-3]
            lr_alphas = [1e-2,1e-3]
            lr_covinfls = [1e-2,1e-3]
            count = 0
            folder = '../results3/CW_r/CW_3DVar_p6_inflNone_lrinflNone_N1_alphaNone_lralphaNone_dx6_varyHFalse_dydx1_L20_epochs40_learnKFalse_taperNone_lrtaperNone_clipgradFalse_lrcorr{}_lrKNone_lrB{}_lrQNone_' + f'cn{cn}_sim{sim}'+'_dtstep10.0_r{}'
            params_B = get_best_params(rs, lr_corrs, lr_Bs, folder, method = "3dvar learn C")
            os.makedirs("../results3/hyperparams/CW", exist_ok = True)
            with open(f"../results3/hyperparams/CW/3dvar_rs_sim{sim}_cn0.03.pkl", "wb") as f: # 'wb' for write binary
                pickle.dump(params_B, f)
            print(params_B)
            
            
            
            print("##########################################################")
            count = 0
            folder = '../results3/CW_r/CW_3DVar_pNone_inflNone_lrinflNone_N1_alphaNone_lralphaNone_dx6_varyHFalse_dydx1_L20_epochs40_learnKTrue_taperNone_lrtaperNone_clipgradFalse_lrcorr{}_lrK{}_lrBNone_lrQNone_' + f'cn{cn}_sim{sim}_'+'dtstep10.0_r{}'
            params_K = get_best_params(rs, lr_corrs, lr_Ks, folder, method = "3dvar learn K")
            
            with open(f"../results3/hyperparams/CW/3dvar_learnK_rs_sim{sim}_cn0.03.pkl", "wb") as f: # 'wb' for write binary
                pickle.dump(params_K, f)
            print(params_K)
            print("count ", count)
            
        
            print("##########################################################")
            folder = '../results3/CW_r/CW_EnKF_pNone_infl1.1_lrinfl{}_N25_alphaNone_lralphaNone_dx6_varyHFalse_dydx1_L20_epochs40_learnKFalse_taperNone_lrtaperNone_clipgradFalse_lrcorr{}_lrKNone_lrBNone_lrQ{}_'+ f'cn{cn}_sim{sim}_'+'dtstep10.0_r{}'
            params_Q = get_best_params(rs, lr_corrs, lr_Qs, folder, lr_covinfls = lr_covinfls, method = "EnKF")
            with open(f"../results3/hyperparams/CW/enkf_rs_sim{sim}_cn0.03.pkl", "wb") as f: # 'wb' for write binary
                pickle.dump(params_Q, f)
            print(params_Q)
        
            
            print("##########################################################")
            folder = '../results3/CW_r/CW_Ens3DVar_p6_infl1.05_lrinflNone_N25_alpha0.5_lralpha{}_dx6_varyHFalse_dydx1_L20_epochs40_learnKFalse_taperNone_lrtaperNone_clipgradFalse_lrcorr{}_lrKNone_lrB{}_lrQ{}_'+f'cn{cn}_sim{sim}_'+'dtstep10.0_r{}'
            params_ens = get_best_params(rs, lr_corrs, lr_Bs, folder, lr_das2 = lr_Qs,lr_covinfls = lr_covinfls, lr_alphas = lr_alphas, method = "Ens3DVar")
            with open(f"../results3/hyperparams/CW/ens3dvar_rs_sim{sim}_cn0.03.pkl", "wb") as f: # 'wb' for write binary
                pickle.dump(params_ens, f)
            print(params_ens)

    if args.tune_N:

        cn = 0.05
        r = 1.0
        for sim in range(10): 
            Ns =   [5,10,35,50]
            lr_corrs = [5e-3, 1e-2, 1e-3]
            lr_Bs = [1e-2, 5e-3,  1e-3]
            lr_Qs = [1e-1, 1e-2, 1e-3]
            lr_Ks = [1e-2, 5e-3,  1e-3]
            lr_alphas = [1e-2,1e-3]
            lr_covinfls = [1e-2,1e-3]
            count = 0
            
            print("##########################################################")
            folder = '../results3/CW_r/CW_EnKF_pNone_infl1.1_lrinfl{}_N{}_alphaNone_lralphaNone_dx6_varyHFalse_dydx1_L20_epochs40_learnKFalse_taperNone_lrtaperNone_clipgradFalse_lrcorr{}_lrKNone_lrBNone_lrQ{}_'+ f'cn{cn}_sim{sim}_dtstep10.0_r{r}'
            params_Q = get_best_params(Ns, lr_corrs, lr_Qs, folder, lr_covinfls = lr_covinfls, method = "EnKF")
            with open(f"../results3/hyperparams/CW/enkf_Ns_sim{sim}_cn{cn}r{r}.pkl", "wb") as f: # 'wb' for write binary
                pickle.dump(params_Q, f)
            print(params_Q)
        
            
            print("##########################################################")
            folder = '../results3/CW_r/CW_Ens3DVar_p6_infl1.05_lrinflNone_N{}_alpha0.5_lralpha{}_dx6_varyHFalse_dydx1_L20_epochs40_learnKFalse_taperNone_lrtaperNone_clipgradFalse_lrcorr{}_lrKNone_lrB{}_lrQ{}_'+f'cn{cn}_sim{sim}_dtstep10.0_r{r}'
            params_ens = get_best_params(rs, lr_corrs, lr_Bs, folder, lr_das2 = lr_Qs,lr_covinfls = lr_covinfls, lr_alphas = lr_alphas, method = "Ens3DVar")
            with open(f"../results3/hyperparams/CW/ens3dvar_Ns_sim{sim}_cn{cn}r{r}.pkl", "wb") as f: # 'wb' for write binary
                pickle.dump(params_ens, f)
            print(params_ens)

            
import pickle
import numpy as np 

def get_best_params(vals, lr_corrs, lr_das, folder, lr_covinfls = [None], lr_alphas = [None], lr_das2 = [None], tune = "val_LL", method = "3dvar learn K"):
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
                                if method == '3DVar':
                                    folder_c = folder.format(v, lr_corr, lr_da)
                                elif "EnKF" in folder:
                                    folder_c = folder.format(lr_covinfl, v, lr_corr, lr_da)
                                elif method == "3DVarK":
                                    folder_c = folder.format(v, lr_corr, lr_da)
                                else:
                                    folder_c = folder.format( lr_alpha, v , lr_corr, lr_da, lr_da2)
                            
                                if tune == "val_LL":
                                    data = np.load(f"{folder_c}/monitor.npy")[-10:,3].mean()
                                else: 
                                    # tune with training filter rmse
                                    data = -np.load(f"{folder_c}/monitor.npy")[-10:,1].mean()

                            except:

                                data = -50**16
        
                            if data > best_loss:
                                if method == "3DVar" or method == "3DVarK":
                                    params[v] = [lr_corr, lr_da]
                                elif method == "EnKF":
                                    params[v] = [lr_corr, lr_da, lr_covinfl]
                                else:
                                    params[v] = [lr_corr, lr_da, lr_da2, lr_alpha]
                                best_loss = data
                    
    return params

for sim in range(10):
    dydxs = [0.1,0.3,0.5,0.7,0.9]
    dx = 300
    count = 0
    lr_corrs = [5e-3, 1e-2, 1e-3,1e-4]
    lr_Bs = [1e-2, 5e-3,  1e-3,1e-4]
    lr_Qs = [1e-1, 1e-2, 1e-3,1e-4]
    lr_alphas = [1e-2,1e-3]
    lr_covinfls = [1e-2,1e-3]
    
    folder = "../results3/GLV_dydx/GLV_3DVar_p" + f"{dx}" + "_inflNone_lrinflNone_N1_alphaNone_lralphaNone_dx" + f"{dx}" + "_varyHTrue_dydx{}_L20_epochs40_learnKFalse_taperNone_lrtaperNone_clipgradFalse_lrcorr{}_lrKNone_lrB{}_lrQNone_cn0.1_sim" + f"{sim}"

    params_B = get_best_params( dydxs, lr_corrs, lr_Bs, folder, method = "3DVar")
    with open(f"../results3/hyperparams/GLV/3dvar_dydx_sim{sim}.pkl", "wb") as f: # 'wb' for write binary
        pickle.dump(params_B, f)
    print("3DVar", sim, params_B)
    
    
    folder = "../results3/GLV_dydx/GLV_EnKF_pNone_infl1.1_lrinfl{}_N" + f"{dx}" + "_alphaNone_lralphaNone_dx" + f"{dx}" + "_varyHTrue_dydx{}_L20_epochs40_learnKFalse_taperNone_lrtaperNone_clipgradFalse_lrcorr{}_lrKNone_lrBNone_lrQ{}_cn0.1_sim" + f"{sim}"


    params_Q = get_best_params(dydxs, lr_corrs, lr_Qs, folder, lr_covinfls = lr_covinfls, method = "EnKF")
    with open(f"../results3/hyperparams/GLV/enkf_dydx_sim{sim}.pkl", "wb") as f: # 'wb' for write binary
        pickle.dump(params_Q, f)
    print("EnKF", sim, params_Q)

    
    folder = "../results3/GLV_dydx/GLV_Ens3DVar_p" + f"{dx}" + "_infl1.05_lrinflNone_N" + f"{dx}" + "_alpha0.5_lralpha{}_dx" + f"{dx}" + "_varyHTrue_dydx{}_L20_epochs40_learnKFalse_taperNone_lrtaperNone_clipgradFalse_lrcorr{}_lrKNone_lrB{}_lrQ{}_cn0.1_sim" + f"{sim}"

    params_ens = get_best_params(dydxs, lr_corrs, lr_Bs, folder, lr_alphas = lr_alphas, lr_das2 = lr_Qs, method = "Ens3DVar")
    with open(f"../results3/hyperparams/GLV/ens3dvar_dydx_sim{sim}.pkl", "wb") as f: # 'wb' for write binary
        pickle.dump(params_ens, f)
    print("ens3dvar", sim, params_ens)
    

import pickle
import numpy as np 

def get_best_params(vals, lr_corrs, lr_das, folder, tune = "val_LL", lr_infls = None, lr_tapers = None):
    params = {}
    for v in vals:
        best_loss = -10**16
        for lr_corr in lr_corrs:
            for lr_da in lr_das:
                for lr_infl in lr_infls:
                    for lr_taper in lr_tapers:
                        try:
                            if "l96_noise" in folder:
                                folder_c = folder.format(lr_corr, lr_da, v)
        
                            elif "varyHTrue" in folder and "3DVar" in folder and not("B_dxp" in folder) and "_dx{}" in folder:
                                folder_c = folder.format(v,v, lr_corr, lr_da)
                            else:
                                
                                if not(lr_infls is None) and not(lr_tapers is None):
                                    folder_c = folder.format(lr_infl, v, lr_taper, lr_corr, lr_da)
                                else:
                                    folder_c = folder.format(v, lr_corr, lr_da)
                            if tune == "val_LL":
                                data = np.load(f"{folder_c}/monitor.npy")[-10:,3].mean()
                            else: 
                                # tune with training filter rmse
                                data = -np.load(f"{folder_c}/monitor.npy")[-10:,1].mean()
        
                        except:
                            data = -50**16
        
                        if data > best_loss:
                            params[v] = [lr_corr, lr_da, lr_infl,lr_taper]
                            best_loss = data
                    
    return params

coef_noise_params = [0.5,1.0, 1.5, 2.0, 3.0]
dydxs = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
dxs = [20, 40, 80, 100, 150, 175, 200]
ps = [50, 75, 100, 150, 175, 200]

##########################################################
# fixed H, no Q

folder = "../results3/dx_noQ/L96_EnKF_pNone_infl1.0_lrinfl{}_N50_alphaNone_lralphaNone_dx{}_varyHFalse_dydx1_L20_epochs40_learnKFalse_taper5.0_lrtaper{}_clipgradFalse_lrcorr{}_lrKNone_lrBNone_lrQ{}_cn1.0_sim0"
lr_corrs = [1e-2, 1e-3, 1e-4]
lr_Qs = [0.]
lr_infls = [0.]
lr_tapers = [0.]
params_Q = get_best_params(dxs, lr_corrs, lr_Qs, folder, lr_tapers = lr_tapers, lr_infls = lr_infls)
print(params_Q)
with open("../results3/hyperparams/enkf_dx_new_noQ.pkl", "wb") as f: # 'wb' for write binary
    pickle.dump(params_Q, f)
print(params_Q)


#######################################################################
# Fixed H
#######################################################################

################################
# fixed H, dx = 200, sigma_0^2 = 1
# varied dy/dx
# tune with training filter rmse
################################
folder = "../results3/dydx/EnKF_pNone_infl1.0_N50_dx200_varyHFalse_dydx{}_L20_epochs40_learnKFalse_taper5_clipgradFalse_lrcorr{}_lrKNone_lrBNone_lrQ{}_cn1.0_sim0"
dydxs = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
lr_corrs = [1e-2, 1e-3, 1e-4]
lr_Qs = [1e-1, 1e-2, 1e-3, 1e-4]
params_Q = get_best_params(dydxs, lr_corrs, lr_Qs, folder, tune = 'filter')
#with open("../results3/hyperparams/enkf_dydx_200_filter.pkl", "wb") as f: # 'wb' for write binary
#    pickle.dump(params_Q, f)
#print(params_Q)

folder = "../results3/dydx/3DVar_p200_inflNone_N1_dx200_varyHFalse_dydx{}_L20_epochs40_learnKFalse_taperNone_clipgradFalse_lrcorr{}_lrKNone_lrB{}_lrQNone_cn1.0_sim0"
lr_corrs = [1e-2, 1e-3, 1e-4]
lr_Bs = [1e-1, 1e-2, 1e-3, 1e-4]
params_B = get_best_params(dydxs, lr_corrs, lr_Bs, folder, tune = 'filter')
#with open("../results3/hyperparams/3dvar_dydx_200_filter.pkl", "wb") as f: # 'wb' for write binary
#    pickle.dump(params_B, f)
#print(params_B)

folder = "../results3/dydx/3DVar_pNone_inflNone_N1_dx200_varyHFalse_dydx{}_L20_epochs40_learnKTrue_taperNone_clipgradFalse_lrcorr{}_lrK{}_lrBNone_lrQNone_cn1.0_sim0"
lr_corrs = [1e-2, 1e-3, 1e-4]
lr_Ks = [1e-1, 1e-2, 1e-3, 1e-4]
params_K = get_best_params(dydxs, lr_corrs, lr_Ks, folder, tune = 'filter')
#with open("../results3/hyperparams/3dvark_dydx_200_filter.pkl", "wb") as f: # 'wb' for write binary
#    pickle.dump(params_K, f)
#print(params_K)

################################
# fixed H, dx = 200, sigma_0^2 = 1
# varied dy/dx
# tune with training validation LL
################################
folder = "../results3/dydx/EnKF_pNone_infl1.0_N50_dx200_varyHFalse_dydx{}_L20_epochs40_learnKFalse_taper5_clipgradFalse_lrcorr{}_lrKNone_lrBNone_lrQ{}_cn1.0_sim0"
dydxs = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
lr_corrs = [1e-2, 1e-3, 1e-4]
lr_Qs = [1e-1, 1e-2, 1e-3, 1e-4]
params_Q = get_best_params(dydxs, lr_corrs, lr_Qs, folder)
#with open("../results3/hyperparams/enkf_dydx_200.pkl", "wb") as f: # 'wb' for write binary
#    pickle.dump(params_Q, f)
#print(params_Q)

folder = "../results3/dydx/3DVar_p200_inflNone_N1_dx200_varyHFalse_dydx{}_L20_epochs40_learnKFalse_taperNone_clipgradFalse_lrcorr{}_lrKNone_lrB{}_lrQNone_cn1.0_sim0"
lr_corrs = [1e-2, 1e-3, 1e-4]
lr_Bs = [1e-1, 1e-2, 1e-3, 1e-4]
params_B = get_best_params(dydxs, lr_corrs, lr_Bs, folder)
#with open("../results3/hyperparams/3dvar_dydx_200.pkl", "wb") as f: # 'wb' for write binary
#    pickle.dump(params_B, f)
#print(params_B)

folder = "../results3/dydx/3DVar_pNone_inflNone_N1_dx200_varyHFalse_dydx{}_L20_epochs40_learnKTrue_taperNone_clipgradFalse_lrcorr{}_lrK{}_lrBNone_lrQNone_cn1.0_sim0"
lr_corrs = [1e-2, 1e-3, 1e-4]
lr_Ks = [1e-1, 1e-2, 1e-3, 1e-4]
params_K = get_best_params(dydxs, lr_corrs, lr_Ks, folder)
#with open("../results3/hyperparams/3dvark_dydx_200.pkl", "wb") as f: # 'wb' for write binary
#    pickle.dump(params_K, f)
#print(params_K)

################################
# fixed H, dy/dx = 1, dx = 200
# varied sigma_0^2
# tune with training validation LL
################################
folder = "../results3/l96_noise/EnKF_pNone_infl1.05_N50_dx200_varyHFalse_dydx1_L20_epochs40_learnKFalse_taper5_clipgradFalse_lrcorr{}_lrKNone_lrBNone_lrQ{}_cn{}_sim0"
lr_corrs = [1e-2, 1e-3, 1e-4]
lr_Qs = [1e-1, 1e-2, 1e-3, 1e-4]
params_Q = get_best_params(coef_noise_params, lr_corrs, lr_Qs, folder)
#with open("../results3/hyperparams/enkf_noise_200.pkl", "wb") as f: # 'wb' for write binary
#    pickle.dump(params_Q, f)
#print(params_Q)

folder = "results3/l96_noise/3DVar_p200_inflNone_N1_dx200_varyHFalse_dydx1_L20_epochs40_learnKFalse_taperNone_clipgradFalse_lrcorr{}_lrKNone_lrB{}_lrQNone_cn{}_sim0"
lr_corrs = [1e-2, 1e-3, 1e-4]
lr_Bs = [1e-1, 1e-2, 1e-3, 1e-4]
params_B = get_best_params(coef_noise_params, lr_corrs, lr_Bs, folder)
#with open("results3/hyperparams/3dvar_noise_200.pkl", "wb") as f: # 'wb' for write binary
#    pickle.dump(params_B, f)
#print(params_B)

folder = "../results3/l96_noise/3DVar_pNone_inflNone_N1_dx200_varyHFalse_dydx1_L20_epochs40_learnKTrue_taperNone_clipgradFalse_lrcorr{}_lrK{}_lrBNone_lrQNone_cn{}_sim0"
lr_corrs = [1e-2, 1e-3, 1e-4, 5e-2, 5e-3, 5e-4]
lr_Ks = [1e-1, 1e-2, 1e-3, 1e-4, 5e-3, 5e-2, 5e-4]
params_K = get_best_params(coef_noise_params, lr_corrs, lr_Ks, folder)
#with open("../results3/hyperparams/3dvark_noise_200.pkl", "wb") as f: # 'wb' for write binary
#    pickle.dump(params_K, f)
#print(params_K)

################################
# fixed H, dy/dx = 1, sigma_0^2 = 1
# varied dx
# tune with training validation LL
################################
folder = "../results3/dx/3DVar_pNone_inflNone_N1_dx{}_varyHFalse_dydx1_L20_epochs50_learnKTrue_taperNone_clipgradFalse_lrcorr{}_lrK{}_lrBNone_lrQNone_cn1.0_sim0"
lr_corrs = [1e-2, 1e-3, 1e-4]
lr_Ks = [1e-1, 1e-2, 1e-3, 1e-4]
params_K = get_best_params(dxs, lr_corrs, lr_Ks, folder)
#with open("../results3/hyperparams/3dvark_dx_new.pkl", "wb") as f: # 'wb' for write binary
#    pickle.dump(params_K, f)
#print(params_K)

folder = "../results3/dx/3DVar_inflNone_N1_dx{}_varyHFalse_dydx1_L20_epochs50_learnKFalse_taperNone_clipgradFalse_lrcorr{}_lrKNone_lrB{}_lrQNone_cn1.0_sim0"
lr_corrs = [1e-1,1e-2,1e-3,1e-4] 
lr_Bs = [1e-1,1e-2,1e-3,1e-4] 
params_B= get_best_params(dxs, lr_corrs, lr_Bs, folder)
#with open("../results3/hyperparams/3dvar_dx.pkl", "wb") as f: # 'wb' for write binary
#    pickle.dump(params_B, f)
#print(params_B)

folder = "../results3/dx/EnKF_pNone_infl1.05_N50_dx{}_varyHFalse_dydx1_L20_epochs50_learnKFalse_taper5_clipgradFalse_lrcorr{}_lrKNone_lrBNone_lrQ{}_cn1.0_sim0"
lr_corrs = [1e-2, 1e-3, 1e-4]
lr_Qs = [1e-1, 1e-2, 1e-3, 1e-4]
params_Q = get_best_params(dxs, lr_corrs, lr_Qs, folder)
#with open("../results3/hyperparams/enkf_dx_new.pkl", "wb") as f: # 'wb' for write binary
#    pickle.dump(params_Q, f)
#print(params_Q)


################################
# vary p 
################################

lr_corrs = [1e-2, 1e-3, 1e-4]
lr_Bs = [1e-1, 1e-2, 1e-3, 1e-4]
folder = "../results3/B_dxp/3DVar_p{}_inflNone_N1_dx200_varyHTrue_dydx0.3_L20_epochs50_learnKFalse_taperNone_clipgradFalse_lrcorr{}_lrKNone_lrB{}_lrQNone_cn1.0_sim0"
params_03 = get_best_params(ps, lr_corrs, lr_Bs, folder)
#with open("../results3/hyperparams/3dvar_p0.3.pkl", "wb") as f: # 'wb' for write binary
#    pickle.dump(params_03, f)
#print(params_03)

lr_corrs = [1e-2, 1e-3, 1e-4]
lr_Bs = [1e-1, 1e-2, 1e-3, 1e-4]
folder = "../results3/B_dxp/3DVar_p{}_inflNone_N1_dx200_varyHTrue_dydx0.5_L20_epochs50_learnKFalse_taperNone_clipgradFalse_lrcorr{}_lrKNone_lrB{}_lrQNone_cn1.0_sim0"
params_05 = get_best_params(ps, lr_corrs, lr_Bs, folder)
#with open("../results3/hyperparams/3dvar_p0.5.pkl", "wb") as f: # 'wb' for write binary
#    pickle.dump(params_05, f)
#print(params_05)

lr_corrs = [1e-2, 1e-3, 1e-4]
lr_Bs = [1e-1, 1e-2, 1e-3, 1e-4]
folder = "../results3/B_dxp/3DVar_p{}_inflNone_N1_dx200_varyHTrue_dydx0.8_L20_epochs50_learnKFalse_taperNone_clipgradFalse_lrcorr{}_lrKNone_lrB{}_lrQNone_cn1.0_sim0"
params_08 = get_best_params(ps, lr_corrs, lr_Bs, folder)
#with open("../results3/hyperparams/3dvar_p0.8.pkl", "wb") as f: # 'wb' for write binary
#    pickle.dump(params_08, f)
#print(params_08)
'''
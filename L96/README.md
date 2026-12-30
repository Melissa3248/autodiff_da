# Auto-differentiable filtering: Lorenz-96 example


## 1. Generate the neural network models 

Run the following line to generate 10 independent models in the ```../initial_coefs``` folder.

```
python nn_correction.py
```

## 2. Compute the base performance of $\mathcal{F}_{\beta^{(j)}}$ for $j=1,\dots,J$ for a specified $d_x$ and number of models $J$

An example to compute the forecast performance for the Lorenz-96 system with $d_x=200$, $J=10$, $\sigma_0^2=1$ in the directory ```results/test``` folder is shown below.

```
python initial_F0_performance.py --x_dim 200 --sim_nums 10 --coef_noise_param 1.0 --folder_name "test"
```

## 3. Submit hyperparameter tuning jobs

```
python submit_dx_jobs.py --tune True
python submit_dydx_jobs.py --tune True
python submit_noisyl96_jobs.py --tune True
```

## 4. Submit hyperparameter tuning jobs across $p$

```
python submit_varyp_jobs.py --tune True
```

## 5. Select the optimal hyperparameters for each training task

This file assumes that all jobs have finished from steps 5-7
```
python hyperparam_tuning.py
```

## 6. Submit jobs for the fixed $H$ setting across simulations

```
python submit_dx_jobs.py 
python submit_noisyl96_jobs.py
python submit_dydx_jobs.py 
```

## 7. Visualizing the results

All Lorenz-96 experiments are visualized in the ```training_results.ipynb``` Jupyter notebook.

## 8. Evaluating the learned covariance inflation factor in EnKF and the covariance mixing parameter in Ens3DVar

To compute the optimal choices of the covariance inflation factor in EnKF and the covariance mixing parameter in Ens3DVar, run the following commands

```
cd ..
python cov_infl_mixing_grid.py --example 'L96'
```

Visualize the results of the optimal EnKF covariance inflation and optimal Ens3DVar covariance mixing results in the ```../cov_infl_mixing.ipynb``` notebook.
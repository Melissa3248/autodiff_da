# Auto-differentiable filtering for the Clohessy-Wiltshire equations

## 1. Generating noisy initializations of $\theta_1^*$

```
python initial_theta_CW.py
```

## 2. Submit jobs across various values of noise in the forecast parameter initialization $ \sigma_0^2$ and the observation error variance $R$

```
python CW_submit_cn_jobs.py --tune True
python CW_submit_r_jobs.py --tune True
```

## 3. Hyperparameter tune to select the best hyperparameter combination for each simulation

```
python hyperparam_tuning_CW.py --tune_r True
python hyperparam_tuning_CW.py --tune_cn True
```

## 4. Compute the forecast log-likelihood evaluated at observations across all methods learned from auto-differentiable filtering compared to the optimal log-likelihood given by the Kalman filter

```
python CW_LL.py
```

## 5. Visualizing the results

The results for the Clohessy-Wiltshire example can be found in the ```CW Equations.ipynb``` notebook.

## 6. Evaluating the learned covariance inflation factor in EnKF and the covariance mixing parameter in Ens3DVar

To compute the optimal choices of the covariance inflation factor in EnKF and the covariance mixing parameter in Ens3DVar, run the following commands

```
cd ..
python cov_infl_mixing_grid.py --example 'CW'
```

Visualize the results of the optimal EnKF covariance inflation and optimal Ens3DVar covariance mixing results in the ```../cov_infl_mixing.ipynb``` notebook.
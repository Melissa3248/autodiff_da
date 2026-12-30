# Generalized Lotka-Volterra Example

## 1. Initialize randomly generated interaction matrices $A$ and $x_s^*$ vectors across $\sigma^2_0$ and $d_x$

```
python initialize_models_GLV.py
```

## 2. Submit parallel jobs to hyperparameter tune across simulations for various values of $T$, $d_x$, and $d_y/d_x$

```
python GLV_submit_T_jobs.py
python GLV_submit_dydx_jobs.py
python GLV_submit_dx_jobs.py
```

## 3. Once the previous jobs have completed, hyperparameter tune each simulation across the values of $T$, $d_x$, and $d_y/d_x$

```
python hyperparam_tuning_GLV_T.py --tune True
python hyperparam_tuning_GLV_dydx.py --tune True
python hyperparam_tuning_GLV_dx.py --tune True
```

## 4. Visualize the results in the ```generalized LV.ipynb``` notebook.

## 5. Evaluating the learned covariance inflation factor in EnKF and the covariance mixing parameter in Ens3DVar

To compute the optimal choices of the covariance inflation factor in EnKF and the covariance mixing parameter in Ens3DVar, run the following commands

```
cd ..
python cov_infl_mixing_grid.py --example 'GLV'
```

Visualize the results of the optimal EnKF covariance inflation and optimal Ens3DVar covariance mixing results in the ```../cov_infl_mixing.ipynb``` notebook.
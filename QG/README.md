# Auto-differentiable filtering: two-layer quasi-geostrophic (QG) example

All commands below are run from the repository root (the scripts use paths such as ```QG/models/...``` and ```data/...```). The two learning tasks are parameter estimation (learning $\theta_1 = \{\beta, U, \tau_f\}$ of the Phillips two-layer QG model) and emulation (learning a residual U-Net emulator). Both are trained with ```examples/QG_param_estim.py```; the emulator is selected with ```--model emulator```.

## 1. Generate the data

The truth is the Phillips two-layer QG model on a $96 \times 48$ grid ($d_x = 9216$) integrated with RK4 at true parameters $\beta=0.196$, $\nu=1.024\times10^{-3}$, $\tau_f=0.2$, $k_d=1$, $U=1$.

The parameter estimation record ```data/phillips_qg_U1_seed0_N48x96``` ($\Delta t = 0.0025$, 300 t.u. spin-up, snapshots every 0.5 t.u.) was produced by ```QG/run_phillips_qg.py```, which is not yet in this repository.

The emulation record ```data/phillips_qg_U1_seed0_N48x96_dt005``` (snapshots every 0.05 t.u.) restarts from the end of that record and is generated with

```
python QG/datagen/make_phillips_fine.py --verify
sbatch QG/datagen/make_phillips_fine.sh
```

## 2. Generate the initial models $\theta^{(0)}$

The reference initialization ```btu50_up``` and nine further draws ```r1```-```r9``` ($\theta^{(0)} = \theta^*(1 + s\epsilon)$, $\epsilon \sim \mathcal{N}(0.5, 0.05^2)$, $s \in \{-1, 1\}$) are written to ```QG/models/phillips_qg_perturbed_btu50_*.pt```.

```
python QG/models/make_perturbed_btu.py up
python QG/models/make_perturbed_multi.py --n 9
```

## 3. Generate the snapshots $L_0$ for the AD-3DVar-C background

$p = 801$ snapshots, every 0.5 t.u. after a 200 t.u. spin-up of each initial model, are written to ```QG/models/c0_snaps_btu50_*.pt```.

```
sbatch QG/models/make_c0_btu50.sh
python QG/models/submit_c0_jobs.py --submit
```

The mapping from an initialization tag to its parameters, $L_0$ snapshots, and background scale (```--c0_std_frac```) is defined in ```QG/models/qg_init_sets.py```.

## 4. Submit hyperparameter tuning jobs

Each script writes one job per learning-rate combination and observed fraction $d_y/d_x \in \{0.1, 0.3, 0.5, 0.8, 1.0\}$ for AD-3DVar-C, AD-EnKF, and AD-Ens3DVar ($N=50$) to ```QG/models/jobs/<sweep>/```. Without ```--submit``` the job scripts and manifests are written but nothing is submitted; ```--dry_run``` also validates one job per method.

Parameter estimation (20 epochs):

```
python QG/models/submit_lr_obs_jobs.py --submit
```

Emulation (40 epochs):

```
python QG/models/submit_emulator_obs_jobs.py --submit
```

## 5. Select the optimal hyperparameters

This assumes that all jobs from step 4 have finished. Hyperparameters are selected by the validation log-likelihood averaged over the final 3 epochs and written to ```results3/hyperparams/QG/<sweep>.pkl```.

```
python QG/models/hyperparam_tuning_QG.py --sweep qg_lr_obs
python QG/models/hyperparam_tuning_QG.py --sweep qg_emulator_fine_qI_dt01
```

## 6. Submit jobs across the initial models with the selected hyperparameters

Parameter estimation, for each initialization ```r1```-```r9``` (the ```btu50_up``` runs are the tuning runs from step 4):

```
for i in 1 2 3 4 5 6 7 8 9; do
    python QG/models/submit_lr_obs_jobs.py --sweep qg_init_best --init r$i \
        --best results3/hyperparams/QG/qg_lr_obs.pkl --submit
done
```

Emulation, for each emulator initialization ```r1```-```r10```:

```
for i in 1 2 3 4 5 6 7 8 9 10; do
    python QG/models/submit_emulator_obs_jobs.py --sweep qg_emulator_fine_qI_dt01_init_best \
        --freeze_lr_emulator --emulator_init r$i --submit
done
```

## 7. Save the filtered fields for the snapshot figures

These evaluation-only jobs (```--eval_only --save_res```) rerun the selected models on the test observations at $d_y/d_x = 0.5$ and save ```test_res.pt```.

```
for f in QG/models/jobs/qg_fields/fields_*_obs0.5.sh; do sbatch $f; done
for f in QG/models/jobs/qg_fields_emulator_dt01/fieldsemu01_*_obs0.5_r3.sh; do sbatch $f; done
```

## 8. Computational cost comparison

The cost study uses static observation locations so that AD-3DVar-K can be included. First build the snapshot sets for each rank $p$, then submit the profiling jobs across ensemble size $N$ and rank $p$.

```
python QG/models/submit_cost_probe_jobs.py --build_c0
python QG/models/submit_cost_probe_jobs.py --submit
python QG/models/report_cost_probe.py --sweep qg_cost_probe_static
```

## 9. Visualizing the results

Figures are saved to the repository-level ```figures/``` folder.

- Parameter estimation (relative coefficient errors across $d_y/d_x$ and the layer 1 and 2 filtering snapshots) is visualized in the ```QG_param_mae_sweeps.ipynb``` notebook.
- Emulation (one-step forecast RMSE across $d_y/d_x$ and the layer 1 and 2 filtering snapshots) is visualized in the ```QG_emulator_forecast_sweeps.ipynb``` notebook.
- The computational cost across ensemble size $N$ and rank $p$ is visualized in the ```QG_cost_probe_static.ipynb``` notebook.

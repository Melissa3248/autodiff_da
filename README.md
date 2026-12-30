# Auto-differentiable filtering: A framework for co-learning states, dynamics, and filtering algorithms in data assimilation

Melissa Adrian, Daniel Sanz-Alonso, Rebecca Willett

Data assimilation algorithms estimate the state of a dynamical system from partial observations, where the successful performance of these algorithms hinges on costly parameter tuning and on employing an accurate model for the dynamics. This paper introduces a framework for jointly learning the state, dynamics, and parameters of filtering algorithms in data assimilation through a process we refer to as auto-differentiable filtering. The framework leverages a theoretically motivated loss function that enables learning from partial, noisy observations via gradient-based optimization using auto-differentiation. We further demonstrate how several well-known data assimilation methods can be learned or tuned within this framework. To underscore the versatility of auto-differentiable filtering, we perform experiments on dynamical systems spanning multiple scientific domains, such as the Clohessy-Wiltshire equations from aerospace engineering, the Lorenz-96 system from atmospheric science, the generalized Lotka-Volterra equations from systems biology, and the two-layer quasi-geostrophic model from geophysical fluid dynamics. Finally, we provide guidelines for practitioners to customize our framework according to their observation model, accuracy requirements, and computational budget.

## Getting Started

All package dependencies are specified in the environment.yml file, and to activate the conda environment with these necessary dependencies, run the following lines. Note that the prefix section in environment.yml will need to be changed to point toward the directory with your conda environments.

```
conda env create -f environment.yml
conda activate ad_filter
```

All code and visualizations needed to reproduce the results presented in the paper are in the ```CW```, ```GLV```, ```L96```, and ```QG``` folders for the Clohessy-Wiltshire, generalized Lotka-Volterra, Lorenz-96, and two-layer quasi-geostrophic systems.

The code in this repository is largely built from https://github.com/ymchen0/torchEnKF.

## Citing this work

```
@misc{Adrian2026autodiff_da,
      title={Auto-differentiable data assimilation: Co-learning of states, dynamics, and filtering algorithms}, 
      author={Melissa Adrian and Daniel Sanz-Alonso and Rebecca Willett},
      year={2026},
      eprint={2603.20891},
      archivePrefix={arXiv},
      primaryClass={stat.ML},
      url={https://arxiv.org/abs/2603.20891}, 
}
```

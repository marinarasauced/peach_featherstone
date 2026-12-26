# newton_peach

![Ubuntu](https://img.shields.io/badge/Ubuntu-26.04-E95420?logo=ubuntu&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.14-3776AB?logo=python&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-13-76B900?logo=nvidia&logoColor=white)
![Newton](https://img.shields.io/badge/Newton-1.9-0A66C2)
![License](https://img.shields.io/badge/License-MIT-yellow)

`peach_featherstone` quadruped dynamics packaged as a [Newton](https://github.com/newton-physics/newton)
1.9 solver (`SolverPeach`), with an optional PyTorch differentiable step (`PeachDiff`) and an Isaac
Lab 3.1 solver configuration (`PeachSolverCfg`). The native extension `newton_peach_ext` is built
with CMake, pybind11, and `nvcc` and has no `libtorch` dependency.

| Path                           | Contents                                                                                       |
| ------------------------------ | ---------------------------------------------------------------------------------------------- |
| `CMakeLists.txt`               | Torch-free CMake build for `newton_peach_ext` (links `CUDA::cudart` only)                      |
| `native/`                      | CUDA extension `newton_peach_ext` : solver step, differentiable step, and reverse-mode adjoint |
| `newton_peach/config.py`       | `SolverPeachConfig`, `ContactConfig`, `TerrainConfig`                                          |
| `newton_peach/solver_peach.py` | `SolverPeach` (`SolverPeach.Config` aliases `SolverPeachConfig`)                               |
| `newton_peach/model.py`        | Newton model to peach parameter layout, foot discovery, and body sphere fitting                |
| `newton_peach/terrain.py`      | Terrain height grid and distance field from Newton plane, heightfield, or mesh ground shapes   |
| `newton_peach/diff.py`         | `PeachDiff` : PyTorch autograd wrapper over `diff_step` and `diff_step_backward`               |
| `newton_peach/isaaclab/`       | `PeachSolver`, `PeachSolverCfg`, and `follow_terrain_friction`                                 |

## License

This package is released under an [MIT license](../LICENSE).

Authors : [Marina Nelson](https://github.com/marinarasauced) 
Maintainer : Marina Nelson, marinarasauced@outlook.com

Parts of this package were developed with the assistance of AI coding models.
All AI contributions were reviewed, tested, and applied by the author.

## Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)

## Requirements

| Component    | Version tested          |
| ------------ | ----------------------- |
| Python       | 3.12 / 3.14             |
| CMake        | >= 3.24 (+ Ninja)       |
| pybind11     | system or pip package   |
| Newton       | 1.9.0                   |
| Warp         | 1.20.1                  |
| PyTorch      | 2.11 (optional, `diff`) |
| Isaac Lab    | 3.1 (optional)          |
| `peach_math` | headers                 |

## Installation

From this folder. `PEACH_MATH_INCLUDE` defaults to `../../peach_math/include` (the `orchard`
libraries layout). If `CMAKE_CUDA_ARCHITECTURES` and `TORCH_CUDA_ARCH_LIST` are unset, `setup.py`
detects the active GPU compute capability via `nvidia-smi` (or falls back to `native`).

```zsh
# Editable install (produces an ABI-tagged .so per Python version)
pip install --no-build-isolation -e .

# Or build the CUDA extension in place
python setup.py build_ext --inplace
```

## Usage

### Newton solver and differentiable step

```python
from newton_peach import ContactConfig, SolverPeach, TerrainConfig
from newton_peach.diff import PeachDiff

config = SolverPeach.Config(contact=ContactConfig(), terrain=TerrainConfig())
solver = SolverPeach(model, config=config)
diff = PeachDiff(solver, physics_dt=0.005)
```

### Isaac Lab preset

The `physics=newton_peach` preset is not built into Isaac Lab. Add it to the physics presets in
`isaaclab_tasks/core/velocity/velocity_env_cfg.py`:

```python
    try:
        from newton_peach.isaaclab import PeachSolverCfg

        newton_peach = NewtonCfg(solver_cfg=PeachSolverCfg(), num_substeps=1)
    except ImportError:
        pass
```

# peach_featherstone

![Ubuntu](https://img.shields.io/badge/Ubuntu-26.04-E95420?logo=ubuntu&logoColor=white)
![C++](https://img.shields.io/badge/C++-20-00599C?logo=cplusplus&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-13-76B900?logo=nvidia&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow)

Header-only C++20 / CUDA library for floating-base rigid-body dynamics (`peach::featherstone`),
built on `peach_math`.
Provides spatial inertia, compliant contact, terrain height and signed-distance fields, 12-DoF
quadruped forward dynamics with pre-generated Unitree models, and analytical reverse-mode adjoints.

| Header                     | Contents                                                                                                               |
| -------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `rigid_body_inertia.cuh` | Rigid-body spatial inertia (`RigidBodyInertia`)                                                                      |
| `base.cuh`               | Floating-base pose, base-frame gravity, and semi-implicit Euler step                                                   |
| `joint.cuh`              | Joint PD commands, limits, and torque clamping                                                                         |
| `terrain.cuh`            | Terrain planes, bilinear height fields, and 3-D signed distance fields                                                 |
| `contact/`               | `Contact` concept, `HuntCrossley` compliant contact with regularized friction, and its adjoint                     |
| `adjoint/`               | Reverse-mode adjoints for base integration, joints, and terrain queries                                                |
| `quadruped.cuh`          | Umbrella header for quadruped state, bodies, mass matrix, wrenches, contact, model step, and adjoints (`quadruped/`) |
| `quadruped/models.cuh`   | Model lookup and generated headers (`unitree_go1.cuh`, `unitree_go2.cuh`)                                          |

## License

This library is released under an [MIT license](LICENSE).

Authors : [Marina Nelson](https://github.com/marinarasauced)
Maintainer : Marina Nelson, marinarasauced@outlook.com

Parts of this library were developed with the assistance of AI coding models.
All AI contributions were reviewed, tested, and applied by the author.

## Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Newton Solver](#newton-solver)
- [Tools and Verification](#tools-and-verification)
- [References](#references)

## Requirements

| Component                                        | Version tested                                |
| ------------------------------------------------ | --------------------------------------------- |
| CMake                                            | >= 3.28                                       |
| C++                                              | C++20                                         |
| CUDA                                             | 13                                            |
| `peach_math`                                     | matching prefix                               |
| GoogleTest (optional, tests)                     | GTest                                         |
| Python / MuJoCo (optional, tools & verification) | Python 3.14, MuJoCo 4.1.0                     |
| Newton / pybind11 (optional, newton/)            | Python 3.12 / 3.14, Newton 1.9.0, Warp 1.20.1 |

GoogleTest is only required when `BUILD_TESTING=ON`.
Python and MuJoCo (plus MuJoCo Warp and Warp for the GPU `step` suites) are only needed for
`tools/` and `verification/`. Newton, Warp, and `pybind11` (plus optional PyTorch for `PeachDiff`)
are only needed when installing `newton/`.

## Installation

Clone, configure, and install with CMake (ensure `peach_math` is installed in the same prefix or
listed in `CMAKE_PREFIX_PATH`):

```zsh
git clone https://github.com/marinarasauced/peach_featherstone.git
cd peach_featherstone
cmake -B build -G Ninja -DBUILD_TESTING=OFF -DCMAKE_PREFIX_PATH=~/.local
cmake --install build --prefix ~/.local
```

To build and run the host/device test suite:

```zsh
cmake -B build -G Ninja -DBUILD_TESTING=ON -DCMAKE_PREFIX_PATH=~/.local
cmake --build build
ctest --test-dir build --output-on-failure
```

To build the C++/CUDA verification binary against MuJoCo (`OFF` by default):

```zsh
cmake -B build -G Ninja -DPEACH_FEATHERSTONE_VERIFICATION=ON -DCMAKE_PREFIX_PATH=~/.local
cmake --build build
```

## Usage

Link against the exported CMake target (`peach_math` is resolved transitively via
`find_dependency`):

```cmake
find_package(peach_featherstone REQUIRED)
target_link_libraries(my_target PRIVATE peach_featherstone::peach_featherstone)
```

Include the quadruped umbrella header and model registry:

```cpp
#include <peach_featherstone/quadruped.cuh>
#include <peach_featherstone/quadruped/models.cuh>
```

## Newton Solver

The [newton/](newton/README.md) folder packages `peach_featherstone` as `newton_peach`
(`SolverPeach`, optional PyTorch `PeachDiff`, and Isaac Lab `PeachSolverCfg`). It is **not** built
by the top-level CMake project : install it into each target Python virtualenv instead (the native
extension `newton_peach_ext` builds with CMake, `pybind11`, and `nvcc` and has no `libtorch`
dependency, so the same source tree works for both Python 3.12 Isaac Lab and Python 3.14 ROS 2
`newtonian`).

```zsh
# Editable install from the repository root (PEACH_MATH_INCLUDE defaults to ../peach_math/include)
pip install --no-build-isolation -e newton
```

See [newton/README.md](newton/README.md) for requirements, usage examples, and the Isaac Lab preset.

## Tools and Verification

| Folder                                 | Contents                                                                                   |
| -------------------------------------- | ------------------------------------------------------------------------------------------ |
| [tools/](tools/README.md)              | Python MJCF/URDF model header generator (`export`, `export --check`, `index`, `selftest`)  |
| [verification/](verification/README.md) | CUDA (`peach_featherstone_verification`) and MuJoCo / MuJoCo Warp data-generation suites   |

Quick start from the root of `peach_featherstone` (see each folder's README for virtualenv setup and
options ; model files are not provided):

```zsh
# Export or verify a quadruped model header
python3 tools/main.py export path/to/unitree_go2/go2.xml --name "Unitree Go2" --leg-order FR,FL,RR,RL

# Run the featherstone side, then the MuJoCo side of the verification suites
build/peach_featherstone_verification --robot unitree_go2
python3 verification/mujoco/main.py path/to/unitree_go2/go2.xml --robot unitree_go2
```

## References

- Featherstone, *Rigid Body Dynamics Algorithms*, Springer, 2008.
  [doi:10.1007/978-1-4899-7560-7](https://doi.org/10.1007/978-1-4899-7560-7) — spatial inertia
  (`rigid_body_inertia.cuh`, Ch. 2), quadruped dynamics (`quadruped/bodies.cuh`, Ch. 5–6), and mass
  matrix factorization (`quadruped/mass.cuh`, Sec. 6.5 and 9.3).
- Carpentier and Mansard, *Analytical Derivatives of Rigid Body Dynamics Algorithms*, RSS, 2018.
  [doi:10.15607/RSS.2018.XIV.038](https://doi.org/10.15607/RSS.2018.XIV.038) — analytical
  reverse-mode dynamics derivatives (`quadruped/adjoint/bodies.cuh`, Sec. III-C and IV-B).
- Hunt and Crossley, *Coefficient of Restitution Interpreted as Damping in Vibroimpact*, Journal of
  Applied Mechanics, 1975. [doi:10.1115/1.3423596](https://doi.org/10.1115/1.3423596) — compliant
  normal contact (`contact/huntcrossley.cuh`).

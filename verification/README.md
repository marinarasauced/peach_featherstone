# verification

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-13.3-76B900?logo=nvidia&logoColor=white)
![MuJoCo](https://img.shields.io/badge/MuJoCo-4.1.0-0A66C2)

Data generation of `peach_featherstone` against MuJoCo. Each suite has a featherstone side, a C++/CUDA program, and a MuJoCo side, a Python script that reads the featherstone data and adds the MuJoCo data. This folder only writes CSV data; it does not plot.

| Command | Description |
|---|---|
| `peach_featherstone_verification` | Runs the featherstone side of the suites and writes `metadata.json` |
| `verification/mujoco/main.py` | Runs the MuJoCo side of the suites, after the program |

## Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Suites](#suites)
- [Output](#output)

## Requirements

| Component | Version tested |
|---|---|
| CUDA | 13.3 |
| Python | 3.14 |
| MuJoCo | 4.1.0 |
| MuJoCo Warp | 4.1.0 |
| Warp | 1.20.1 |
| NumPy | 2.5.3 |

The program needs CUDA and `peach_math`, as `peach_featherstone` does. MuJoCo Warp and Warp are needed only for the suite `step` and for the MuJoCo Warp part of `horizon_latency`; without them, `horizon_latency` runs CPU MuJoCo only.

Use the MuJoCo version that compiled the model headers, so that both sides use the same compiled robot.

## Installation

Build the program with the CMake option `PEACH_FEATHERSTONE_VERIFICATION` (OFF by default):

```zsh
cmake -S libraries/peach_featherstone -B build -DPEACH_FEATHERSTONE_VERIFICATION=ON
cmake --build build
```

Create a virtual environment and install the Python dependencies:

```zsh
python3 -m venv ~/.virtualenvs/peach_featherstone_verification
source ~/.virtualenvs/peach_featherstone_verification/bin/activate
pip install -r libraries/peach_featherstone/verification/requirements.txt
```

Run all commands from the root of `peach_featherstone`:

```zsh
cd libraries/peach_featherstone
build/peach_featherstone_verification --help
python3 verification/mujoco/main.py --help
```

## Usage

### Run all suites

Run the featherstone side first, then the MuJoCo side with the MJCF file of the same robot:

```zsh
build/peach_featherstone_verification --robot unitree_go2
python3 verification/mujoco/main.py path/to/unitree_go2/go2.xml --robot unitree_go2
```

The model files are not provided. Both sides write to `verification/results/ROBOT` by default.

### Run some suites

Give the same suites to both sides. On the MuJoCo side, the suite `step` covers `step_throughput` and `step_time`:

```zsh
build/peach_featherstone_verification --suites flight,accuracy
python3 verification/mujoco/main.py path/to/unitree_go2/go2.xml --suites flight,accuracy
```

The suite `horizon_latency` reads the controls of `rollout_divergence`, so run that suite first.

### Options

| Option | Side | Description |
|---|---|---|
| `--robot NAME` | both | Robot name of a model header (default: `unitree_go2`) |
| `--output DIR` | both | Output folder (default: `verification/results/ROBOT`) |
| `--suites A,B` | both | Comma-separated suites (default: all) |
| `--seed N` | featherstone | Seed of the random states, drops, and controls (default: `42`) |
| `MODEL` | MuJoCo | MJCF file of the robot; required |

The settings of each suite are in `featherstone/config.hpp`. The program writes them all to `metadata.json`, with the device, and the MuJoCo side reads them from there.

### Layout

| Folder | Contents |
|---|---|
| `featherstone/` | C++/CUDA program `peach_featherstone_verification`: the featherstone side of each suite |
| `mujoco/` | Python: the MuJoCo side of each suite |
| `results/ROBOT/` | Default output of both sides (not in git) |

The MuJoCo side uses the foot lookup of `tools/modules/robot.py`.

## Suites

| Suite | featherstone side | MuJoCo side |
|---|---|---|
| `step_throughput` | `data/step_throughput/featherstone.csv`: steps per second of batches | `mujoco_warp.csv` (suite `step`) |
| `step_time` | `data/step_time/featherstone.csv`: time of one step of all robots and a wait; also `data/step_memory` | `mujoco_warp.csv` (suite `step`) |
| `contact_stability` | `data/contact_stability/featherstone.csv`: largest stable step size of drops for each stiffness | none |
| `contact_penetration` | `data/contact_penetration/featherstone.csv`: penetration of drops on a grid of step sizes and stiffness values | none |
| `flight` | `data/flight/{inputs,featherstone}.csv`: free flights at each step size | `errors.csv`: errors against a MuJoCo RK4 reference, MuJoCo Euler, and the floor `mujoco_perturbed` |
| `accuracy` | `data/accuracy/{states,featherstone}.csv`: foot kinematics, inverse dynamics, mass matrix, forward dynamics of random states | `errors.csv` and `components.csv`: errors against MuJoCo in double, and the floor `mujoco_f32_floor` |
| `energy` | `data/energy/featherstone.csv`: flights without gravity, damping, or torques | `energy.csv`: energy drift, with MuJoCo Euler and RK4 |
| `rollout_divergence` | `data/rollout_divergence/{controls,featherstone}.csv`: rollouts with sampled controls at each step size and stiffness | `mujoco.csv`: CPU MuJoCo with the same controls, variants `model` and `feet` |
| `horizon_latency` | `data/horizon_latency/featherstone.csv`: time of one horizon of a batch and a wait | `mujoco.csv`: CPU MuJoCo (one thread per core) and MuJoCo Warp (one CUDA graph per horizon) |

### MuJoCo variants

| Variant | Description |
|---|---|
| `model` | The MJCF file as it is, with every collision shape |
| `feet` | Only the foot spheres in collision |
| `lean` | `feet` with a pyramidal cone and few solver iterations |

MuJoCo Warp runs all three variants. A batch that does not fit in GPU memory is logged as skipped, and the suite continues.

Both sides use the same settings where the models allow it:

- Rollouts and step suites start at `robot.standing_height` of `metadata.json`: the home pose, moved so that the lowest foot touches the floor.
- The floor and every MuJoCo geom get the sliding friction of the featherstone contact (`contact.friction`).
- MuJoCo clamps the joint targets to the joint range, as the featherstone joint command does.

### Sampled controls

The sampled controls are joint targets: the home pose plus AR(1) noise, held for one knot period, as an MPPI controller makes them. On the MuJoCo side, each actuator becomes a PD servo with the same gains and torque limits.

In `rollout_divergence`, `diverged` is a non-finite state (`reason` 1), a base too high (3), or a base too fast (4). `fell` is a base below the lowest height; with foot contact only, a collapsed robot falls through the floor. A fall does not end a rollout. In `contact_stability` and `contact_penetration`, a base that sinks below the lowest height into a soft floor is not diverged.

### Floors

The floors tell what error is unavoidable:

| Floor | Description |
|---|---|
| `mujoco_f32_floor` | MuJoCo on inputs changed by one float32 rounding, with the output rounded to float32 |
| `mujoco_perturbed` | The reference flight from a start state changed by 1e-7 |

## Output

For a robot `ROBOT`, both sides write to `verification/results/ROBOT/`:

| Path | Contents |
|---|---|
| `metadata.json` | Robot, device, seed, gains, contact, and the settings of every suite |
| `data/SUITE/featherstone.csv` | The featherstone side of a suite |
| `data/SUITE/*.csv` | The MuJoCo side of a suite, as in [Suites](#suites) |

Run the program again before the MuJoCo side after a change of the settings, because the MuJoCo side reads them from `metadata.json`.

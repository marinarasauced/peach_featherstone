# tools

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![MuJoCo](https://img.shields.io/badge/MuJoCo-4.1.0-0A66C2)

Generator of the quadruped robot models of `peach_featherstone`. It compiles an MJCF or URDF file with MuJoCo, checks that the robot has the structure of `peach::featherstone::quadruped::Bodies`, and writes the model constants as a C++ header in `include/peach_featherstone/quadruped/models/`.

| Command | Description |
|---|---|
| `export` | Writes the model header of a robot and rewrites the index `models.cuh` |
| `export --check` | Compares a robot with its model header without writing anything |
| `index` | Rewrites the index `models.cuh` only |
| `selftest` | Checks the frame handling of the generator on a Go2 with scrambled body frames |

## Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Tests](#tests)

## Requirements

| Component | Version tested |
|---|---|
| Python | 3.14 |
| MuJoCo | 4.1.0 |
| NumPy | 2.5.3 |

The generated headers record the MuJoCo version that compiled the model. Use the same MuJoCo version as the simulator, so that the C++ model and the simulated robot have the same compiled values.

## Installation

Create a virtual environment and install the Python dependencies:

```zsh
python3 -m venv ~/.virtualenvs/peach_featherstone_tools
source ~/.virtualenvs/peach_featherstone_tools/bin/activate
pip install mujoco==4.1.0 numpy==2.5.3
```

Run all commands from the root of `peach_featherstone`:

```zsh
cd libraries/peach_featherstone
python3 tools/main.py --help
python3 tools/main.py export --help
```

## Usage

### Regenerate a model

Regenerate a model after a change of its model file or of the MuJoCo version. The Go1 and Go2 headers use the leg order of the Unitree SDK:

```zsh
python3 tools/main.py export path/to/unitree_go2/go2.xml --name "Unitree Go2" --leg-order FR,FL,RR,RL
python3 tools/main.py export path/to/unitree_go1/go1.xml --name "Unitree Go1" --leg-order FR,FL,RR,RL
```

The model files are not provided.

### Check a model

Compare a model file with its header without writing anything. The command exits with status 1 if they differ. The MuJoCo version and the git commit in the header are ignored; the hash of the model file is not:

```zsh
python3 tools/main.py export path/to/unitree_go2/go2.xml --name "Unitree Go2" --leg-order FR,FL,RR,RL --check
```

Use this before a commit or in CI to find a header that is out of date.

### Add a robot

Export a new robot from MJCF or URDF. `--name` sets the file and the namespace: `"Unitree A1"` gives `unitree_a1.cuh` and `peach::featherstone::quadruped::unitree_a1`:

```zsh
python3 tools/main.py export path/to/a1.urdf --name "Unitree A1" --leg-order FR,FL,RR,RL
```

If the model file does not give a value, or gives a value you do not want, use the options:

| Option | Description |
|---|---|
| `--name NAME` | Model name; the file and the namespace are the name in lower case |
| `--out-dir DIR` | Directory of the model headers (default: `include/peach_featherstone/quadruped/models`); `DIR/../models.cuh` is the index |
| `--leg-order ORDER` | Leg order of the header, for example `FR,FL,RR,RL`; default: the order of the model file |
| `--armature A` | Rotor inertia of every leg joint; overrides the model file |
| `--damping B` | Viscous damping of every leg joint; overrides the model file |
| `--foot NAME` | Foot geom or site, with `{leg}` for the leg name, for example `"{leg}_foot"`; default: found automatically |
| `--home-key KEY` | Keyframe of the home pose (default: `home`); if the keyframe does not exist, the home pose is `qpos0` |
| `--axis-tolerance TOL` | Largest deviation of a joint axis that is snapped to the coordinate axis (default: `1e-4`) |

Torque limits come from the actuator `ctrlrange` × `gear` or `forcerange`, else from the joint `actuatorfrcrange` (URDF `effort`), else there is no limit.

After an export, include `peach_featherstone/quadruped/models.cuh` to find the model by name at runtime, or include its header to use its namespace directly.

### Remove a robot

Delete the model header, then rewrite the index so that `models.cuh` no longer includes it:

```zsh
rm include/peach_featherstone/quadruped/models/unitree_a1.cuh
python3 tools/main.py index
```

### Check the generator

Run the self-test on the Go2 model file. It gives every leg body a random frame rotation and origin shift; MuJoCo and the generator must give the same results as for the original model:

```zsh
python3 tools/main.py selftest path/to/unitree_go2/go2.xml
```

The expected output ends with `ok`.

### Robot structure

The generator stops with a message if the robot does not have this structure:

- A floating base and 4 legs with 3 revolute joints each: hip, thigh, and calf.
- In the dynamics frame of each body, the joint axis is `+x` for the hip and `+y` for the thigh and the calf.
- No joint springs, no polynomial joint damping, and no gravity compensation, because `peach_featherstone` does not model them.
- One foot point per leg on the calf.

When it loads the file, the generator:

- Removes the URDF `<visual>` elements and mesh `<collision>` elements, because the dynamics do not need meshes.
- Fuses bodies without joints (rotors, feet, sensors) into their parent, keeping their mass and inertia.
- Adds a free joint to a root body that has none, because URDF models are fixed to the world otherwise.

Each body frame in the header is the MuJoCo body frame, moved to its joint anchor and rotated parallel to the base at `q = 0`. Inertias are about that origin.

### Generated header

For a model `NAME`, `export` writes `models/NAME.cuh` with the namespace `peach::featherstone::quadruped::NAME`:

| Name | Contents |
|---|---|
| `BODIES` | Base and leg bodies: masses, first moments, rotational inertias, joint offsets, armature, damping, and foot points |
| `NAME`, `LEG_NAMES`, `JOINT_NAMES` | Model name, and leg and joint names in the order of the header |
| `MUJOCO_LEG` | Index of each leg in the leg order of the model file (MuJoCo `qpos`) |
| `TOTAL_MASS`, `GRAVITY`, `FOOT_RADIUS` | Total mass, gravity vector, and foot radius of the model |
| `TORQUE_LIMIT`, `JOINT_RANGE` | Torque limit and joint range per leg and joint |
| `HOME_POSITIONS` | Base position, base quaternion (w, x, y, z), and 12 joint positions from the home keyframe |
| `dynamics()` | Returns the `Model` of the robot with the plain contact |
| `home_joint_positions()` | Writes the home joint positions |

`models.cuh` includes every model header and finds a model by name. Do not edit the generated files: export the model again.

## Tests

Run the unit tests without a model file. The tests that need the Go2 are skipped:

```zsh
python3 -m unittest discover -s tools/tests -t tools
```

Run all the unit tests with the Go2 model file:

```zsh
python3 tools/tests/test_generator.py path/to/unitree_go2/go2.xml
```

# DexGraspLab

**A Dexterous Grasp Pose and Arm Trajectory Generation Pipeline from Object Meshes**

DexGraspLab uses object meshes to sample dexterous grasp poses, plan arm
trajectories with cuRobo, and collect grasp-and-lift demonstrations in Isaac Lab.
It also includes the retained V30 reinforcement learning hand policy.

![V30 multi-object grasp showcase](docs/media/v30-grasp-showcase.gif)

*Original V30 showcase: 25 selected rollouts on training objects at 50 g.
The Isaac Sim 6.2 runtime was validated separately.
[Rollout metadata](docs/media/v30-grasp-showcase.json).*

## Runtime

```bash
git clone --recurse-submodules https://github.com/richardLi9903/DexGraspLab.git
cd DexGraspLab
```

Tested runtime: Python 3.12, Isaac Sim 6.2 and Isaac Lab 3.0
(checkout `v3.0.0-9-g39394453c`), with PyTorch 2.11 / CUDA 12.8,
cuRobo 0.7.7 and skrl 2.1.2.

From the repository root, after installing Isaac Sim and Isaac Lab into the
`isaac6.2` environment:

```bash
conda activate isaac6.2
python -m pip install -e '.[collection,rl]'
```

For a fresh cuRobo submodule checkout, apply the included patch before building:

```bash
git submodule update --init curobo
git -C curobo apply --check ../patches/curobo-v0.7.7-motion-gen.patch
git -C curobo apply ../patches/curobo-v0.7.7-motion-gen.patch
python -m pip install ninja pybind11 'setuptools_scm>=8,<9'
CUDA_HOME=/usr/local/cuda-12.8 MAX_JOBS=2 \
  python -m pip install --no-build-isolation --no-deps -e ./curobo
```

Robot USD/URDF files, hand models, table and object assets live in `assets/`.
Download the [starter asset release](https://github.com/richardLi9903/DexGraspLab/releases/tag/assets-v0.1.0)
(robot, hand, table and 15 objects), then follow the [extraction instructions](docs/assets.md).
The starter package supports the default collection workflow. The collection catalog is
`src/dexgrasplab/sim/scenes/targets_catalog.json`; paths are relative to the
repository root. V30 uses `src/dexgrasplab/rl/data/`.

## Collect

```bash
scripts/isaac_python.sh -m workflows.a2d_curobo.collect_inprocess \
  --num-envs 1 --episodes 1 \
  --sampling-processes 1 --planning-batch-envs 1 \
  --max-attempts 8 --max-minutes 5
```

Add `--gui` for the simulator window. RGBD recording is enabled by default;
`--no-record-cameras` collects joint/action data only. Increase `--num-envs`,
`--sampling-processes` and `--planning-batch-envs` for parallel collection.

Outputs under `outputs/` contain `run.log`, control settings and successful
HDF5 episodes. Each episode includes joint states, targets, phase labels and
physics tick IDs, plus images when recording is enabled. Collection accepts a
lift when the object root rises at least 2.5 cm and the wrist reaches its target.

## V30

The retained checkpoint and its model configuration are in `models/v30/`.
V30 training and the DGN showcase also require the DGN object assets described
in [the asset guide](docs/assets.md#v30-and-dgn-assets); these are not part of
the starter release.

```bash
scripts/isaac_python.sh workflows/rl/a2d_power_grasp/play.py \
  --viz none --num_envs 1 --steps 150
scripts/isaac_python.sh workflows/rl/a2d_power_grasp/render_dgn_lift_montage.py \
  --output-dir outputs/v30_showcase
scripts/isaac_python.sh workflows/rl/a2d_power_grasp/train.py \
  --viz none --max_iterations 2
```

Training allocates two environments per object/mass combination by default;
explicit `--num_envs` values must cover whole sets of object/mass combinations. W&B is opt-in
with `--wandb`. Evaluation defaults to 50 g; `play.py --mass` selects 10, 50,
150 or 200 g using values in kg. The montage is a curated demonstration on training objects,
not an estimate of generalization performance.

## Verify

```bash
python -m unittest discover -s tests -q
```

The tests require the robot URDF assets above. The validated runtime supports
RGBD collection, V30 checkpoint rollouts and PPO updates on Isaac Sim 6.2.
The retained checkpoint is `models/v30/checkpoints/agent_5000.pt` (SHA-256
`b13ad776c61ed9e4562a63055d14b0c1f6b8114e6e0d6e60b8b498190487e258`).

## Code

- `src/dexgrasplab/sim`: native collection configuration and task I/O.
- `src/dexgrasplab/kinematics`: grasp sampling, hand kinematics and cuRobo planning.
- `src/dexgrasplab/rl`: the standalone V30 task.
- `workflows/a2d_curobo`: parallel collection and HDF5 recording.
- `workflows/rl/a2d_power_grasp`: training, rollout and montage entry points.

`scripts/isaac_python.sh` uses the active Python environment, or
`DEXGRASPLAB_PYTHON` when set. On systems with only `libcuda.so.1`, it exposes
the existing driver library under the unversioned name in a temporary process
library path; it does not install or modify the driver.

The collection pipeline is described in [the workflow guide](docs/current/a2d_curobo_pipeline.md).
Motion planning uses [cuRobo](https://github.com/NVlabs/curobo); the exact local
changes are preserved in [patches/](patches/README.md). The RL training entry
was adapted from TacSL_IAR/XHand1 and the force observations from KIT
basic_grasp_v1_1, as recorded in their source headers.

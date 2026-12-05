# A2D collection pipeline: code walkthrough

Start with the [run tutorial](../../README.md#2-collect-a-grasp) to collect an
episode. Use this guide to follow its inputs through sampling, IK, planning,
execution and recording.

## Read the code in this order

| Step | File and entry | What to follow |
|---|---|---|
| 1. Launch | [`collect_inprocess.py`](../../workflows/a2d_curobo/collect_inprocess.py): `main` | CLI arguments, Isaac startup and environment lifetime |
| 2. Schedule | [`inprocess_collection.py`](../../workflows/a2d_curobo/inprocess_collection.py): `_CollectionRunner.run` | Per-environment stages, worker results and physics ticks |
| 3. Read the scene | [`scene.py`](../../workflows/a2d_curobo/scene.py): `_build_scene_context` | Measured joints, object geometry, table height and coordinate frames |
| 4. Sample grasps | [`sampling_process.py`](../../workflows/a2d_curobo/sampling_process.py): `sample_candidates` → [`candidates.py`](../../workflows/a2d_curobo/candidates.py): `_collect_raw_candidates` | Contact pairs, Placo hand IK, approach poses and candidate ranking |
| 5. Solve and plan | [`planning_process.py`](../../workflows/a2d_curobo/planning_process.py): `plan_candidates` → [`planning.py`](../../workflows/a2d_curobo/planning.py): `_select_pregrasp_candidates_multi_env` | Arm IK screening, joint-goal trajectories and acceptance |
| 6. Execute | [`control/approach.py`](../../workflows/a2d_curobo/control/approach.py), [`control/hand.py`](../../workflows/a2d_curobo/control/hand.py), [`control/lift.py`](../../workflows/a2d_curobo/control/lift.py) | Pregrasp tracking, grasp servo, closure and lift |
| 7. Save | [`recording.py`](../../workflows/a2d_curobo/recording.py): `detach_successful_episode` → `write_save_job` | Detach completed data and write HDF5 |

```mermaid
flowchart TD
    A[Reset and settle] --> B[Read scene and robot state]
    B --> C[Sample contact pairs and solve hand IK]
    C --> D[Screen arm IK goals]
    D --> E[Plan and accept pregrasp trajectory]
    E --> F[Execute pregrasp and servo to grasp]
    F --> G[Close and settle fingers]
    G --> H[Lift and measure object displacement]
    H --> I[Queue successful episode for HDF5 writing]
    I --> A
```

Isaac and the scheduler run in the parent process. A sampling process pool
owns Placo hand solvers, one persistent planning process owns cuRobo, and two
writer threads save episodes. The collection scene is an Isaac Lab
`ManagerBasedEnv` with native articulation, camera, contact-sensor and reset
configuration. Assets are read from this repository's local `assets/` directory.
`DifferentialInverseKinematicsAction` runs on every physics tick during approach
and lift; joint commands from cuRobo remain active in other environments.
Isaac Lab 3 uses XYZW quaternions; the recording/planning boundary preserves
the dataset's XYZ/WXYZ pose format.

Each active scheduler iteration advances one physics tick. Worker results
advance the corresponding environment's stage. Failed attempts reset that
environment; other environments continue their current stages. Reset settling
uses 200 physics ticks. Collection stops at the global successful-episode
target or the requested attempt/time limit.

## Follow the data between stages

| Value | Contents | Consumer |
|---|---|---|
| `SceneContext` | Current robot/object state, geometry and hand resources | Candidate sampling and planning requests |
| `PregraspCandidate` | Contact geometry, hand shape, grasp/pregrasp poses and quality scores | IK screening and execution |
| `PlanningEnvInput` | Environment ID, measured state, hand joint order, table height, object bbox and candidates | cuRobo worker |
| `Arm2IKGoalProbeResult` | Feasible ranked joint goals and endpoint errors | Trajectory planning |
| `Arm2MotionPlanResult` | Joint trajectory, endpoint errors, status and planning timings | Selection and trajectory execution |
| `PlannedCandidate` | Candidate plus its pregrasp plan and optional grasp-stage record | Scheduler commit and controller |
| `TickCommand` | The current stage's joint or wrist command | Simulation step |
| `SaveJob` | Completed episode and recording settings | HDF5 writer |

Candidate and task types live in [`types.py`](../../workflows/a2d_curobo/types.py),
[`sampling_process.py`](../../workflows/a2d_curobo/sampling_process.py) and
[`planning_process.py`](../../workflows/a2d_curobo/planning_process.py). Solver
result types live in
[`curobo_backend.py`](../../src/dexgrasplab/kinematics/curobo_backend.py).
The `Arm2` names identify the right arm used by the collector.

Pose arrays use `[x, y, z, qw, qx, qy, qz]`; distances are metres and joint
angles are radians. Candidate poses are in world coordinates. cuRobo converts
them to the robot root frame. Multi-environment planning converts each target
into its own root frame before forming a batch.

## Trace IK and trajectory selection

[`robot_config.py`](../../src/dexgrasplab/kinematics/robot_config.py)
contains the right-hand model paths, joint order, frames, fingertip offsets
and collision spheres used by collection.

The solver code has three responsibilities:

| Module | Responsibility |
|---|---|
| [`curobo_backend.py`](../../src/dexgrasplab/kinematics/curobo_backend.py) | Build robot/world models, apply joint limits, cache solvers and transform poses |
| [`curobo_ik_queries.py`](../../src/dexgrasplab/kinematics/curobo_ik_queries.py) | Probe batched IK and rank joint goals near the reference posture |
| [`curobo_motion_planning.py`](../../src/dexgrasplab/kinematics/curobo_motion_planning.py) | Plan batches of trajectories to the ranked joint goals |

The collector uses the measured arm posture as the reference and calls the
nearest-IK planning path with `prefer_current_branch=True`. It solves arm IK
first, ranks feasible joint goals, then plans to those joint goals. Trajectory
optimization runs with graph search disabled.

[`ranked_plan_selection.py`](../../src/dexgrasplab/kinematics/ranked_plan_selection.py)
compares successful plans by maximum joint excursion and cumulative joint-space
path length when branch preference is enabled. The collector additionally calls
`pregrasp_plan_reject_reason` during selection and before execution:

- Accept the retained `batch_nearest_ik_js` planning mode.
- Require a successful plan with at least two trajectory rows.
- Limit every joint's excursion from its start to **1.5 rad**.
- Limit cumulative path length, `sum(norm(q[t+1] - q[t]))`, to **3.0 rad**.

The path-length metric is measured in seven-dimensional joint space. These
limits reject excessive motion; the logged `overshoot` and `backtrack` values
help distinguish a distant endpoint from a detour.

After pregrasp, `control/approach.py` servos toward the grasp using measured
state. The `runtime_replan_pending` grasp record stores that stage's target;
its trajectory is empty. `control/hand.py` closes and settles the fingers using
joint-progress feedback. `control/lift.py` follows vertical wrist targets and
checks object displacement.

## Inspect the collision inputs

| Input | Representation used by cuRobo |
|---|---|
| Robot kinematics | A2D URDF and the selected joint/frame profile |
| Right wrist and hand | Configured collision spheres |
| Table | A box placed at the measured table height |
| Robot body | A fixed box in the robot root frame |
| Target object | A box derived from the supplied world-space bounds |

Robot spheres have a **4 mm** buffer. The single-environment collector uses a
**15 mm** object-bbox buffer for pregrasp. Self-collision checks use the configured
sphere pairs, with hand-internal and specified adjacent-link pairs ignored.
MotionGen evaluates the interpolated trajectory with the configured world.

The probe and planning paths construct a world model through
`_table_world_model`. Candidate sampling also checks the hand proxy's bottom
height against the table. Isaac executes the commands using the scene's USD
physics collision shapes.

The planning collision model covers arm links 6–7 and the hand. It does not
model the opposite arm. When planning targets from multiple environments in a
shared robot-root frame, the world model includes the table and body box but
omits per-object bounding boxes. The separate cuRobo start-state validity gate
is disabled; Isaac still simulates the USD collision shapes during execution.

## Check a change

Run the CPU regression suite in `isaac6.2`:

```bash
python -m unittest discover -s tests -v
```

It checks the resolved control profile, scheduling, sampling recovery, model
inputs, hand geometry and episode readers. For changes to planning or execution
behavior, run the tutorial's
one-environment collection command and inspect `run.log`,
`control_settings.json` and the saved trajectory. Collection records success
at an object root-frame height increase of **0.025 m**.

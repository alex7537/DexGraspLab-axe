# DexGraspLab

- Project scope: A2D grasp data collection and the retained V30 RL grasp policy.
- Visual-policy inference is not a project deliverable.
- Target runtime: Isaac Sim 6.2 and Isaac Lab 3.0.
- Use the `isaac6.2` environment and `scripts/isaac_python.sh` for simulator runs.
- Verify collection with saved episodes, not just simulator startup. RGBD
  recording belongs to collection; it does not imply a visual-policy pipeline.
- Remove all runtime dependencies on PsiLab. Use Isaac Lab's native scene,
  articulation, sensor, reset/event, and IK APIs directly.
- Keep only task-specific collection and recording logic; do not vendor or
  recreate PsiLab's environment, scene, robot, or controller framework.

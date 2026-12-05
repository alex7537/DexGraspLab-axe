"""Ground-truth data builders for collection and replay."""

from __future__ import annotations

from typing import Any, Sequence
import importlib
import copy
import re

import numpy


def _resolve_env_prim_path(prim_path_pattern: str, env_id: int = 0) -> str:
    value = prim_path_pattern.replace("{ENV_REGEX_NS}", f"/World/envs/env_{int(env_id)}")
    return re.sub(r"env_(?:\[0-9\]\+|\[\^/\]\+|\.\*)", f"env_{int(env_id)}", value)


def _recorded_root_pose(asset, env_id):
    return (asset.data.root_link_pose_w.torch[int(env_id), [0, 1, 2, 6, 3, 4, 5]]
            .detach().cpu().numpy().astype(numpy.float32).copy())


def _path_name(path: Any) -> str:
    return str(path).rstrip("/").split("/")[-1]


def _quat_wxyz(quat: Any) -> numpy.ndarray:
    imaginary = quat.GetImaginary()
    return numpy.asarray(
        [
            float(quat.GetReal()),
            float(imaginary[0]),
            float(imaginary[1]),
            float(imaginary[2]),
        ],
        dtype=numpy.float32,
    )


def _joint_pose(prim: Any, pos_attr: str, rot_attr: str) -> numpy.ndarray:
    pos = prim.GetAttribute(pos_attr).Get()
    quat = _quat_wxyz(prim.GetAttribute(rot_attr).Get())
    return numpy.asarray(
        [float(pos[0]), float(pos[1]), float(pos[2]), quat[0], quat[1], quat[2], quat[3]],
        dtype=numpy.float32,
    )


def _joint_axis(prim: Any) -> numpy.ndarray:
    axis = str(prim.GetAttribute("physics:axis").Get()).upper()
    axis_map = {
        "NONE": numpy.asarray([0.0, 0.0, 0.0], dtype=numpy.float32),
        "X": numpy.asarray([1.0, 0.0, 0.0], dtype=numpy.float32),
        "Y": numpy.asarray([0.0, 1.0, 0.0], dtype=numpy.float32),
        "Z": numpy.asarray([0.0, 0.0, 1.0], dtype=numpy.float32),
    }
    return axis_map[axis]


def _resolve_spawn_scale3(rigid_obj: Any) -> numpy.ndarray:
    spawn_cfg = getattr(getattr(rigid_obj, "cfg", None), "spawn", None)
    scale = getattr(spawn_cfg, "scale", None)
    if scale is None:
        return numpy.asarray([1.0, 1.0, 1.0], dtype=numpy.float64)

    try:
        scale_array = numpy.asarray(scale, dtype=numpy.float64).reshape(-1)
    except Exception:
        return numpy.asarray([1.0, 1.0, 1.0], dtype=numpy.float64)

    if scale_array.size == 1:
        return numpy.repeat(scale_array[:1], 3).astype(numpy.float64)
    if scale_array.size >= 3:
        return scale_array[:3].astype(numpy.float64)
    return numpy.asarray([1.0, 1.0, 1.0], dtype=numpy.float64)


def _collect_object_frame_mesh(
    stage: Any,
    prim_path: str,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    gf = importlib.import_module("pxr.Gf")
    usd = importlib.import_module("pxr.Usd")
    usd_geom = importlib.import_module("pxr.UsdGeom")

    root_prim = stage.GetPrimAtPath(prim_path)
    mesh_prim = next(prim for prim in usd.PrimRange(root_prim, usd.TraverseInstanceProxies()) if prim.IsA(usd_geom.Mesh))
    mesh = usd_geom.Mesh(mesh_prim)
    points = mesh.GetPointsAttr().Get()
    face_counts = mesh.GetFaceVertexCountsAttr().Get()
    face_indices = mesh.GetFaceVertexIndicesAttr().Get()

    # Convert mesh-local points into the target object's root-local frame first.
    # This keeps the mesh geometry static in object coordinates and lets us
    # rebuild the current world mesh from the runtime rigid-body pose later.
    object_world_xform = usd_geom.Xformable(root_prim).ComputeLocalToWorldTransform(usd.TimeCode.Default())
    world_object_inverse = object_world_xform.GetInverse()
    mesh_world_xform = usd_geom.Xformable(mesh_prim).ComputeLocalToWorldTransform(usd.TimeCode.Default())

    vertices_object_frame = numpy.asarray(
        [
            [
                float(object_point[0]),
                float(object_point[1]),
                float(object_point[2]),
            ]
            for object_point in (
                world_object_inverse.Transform(
                    mesh_world_xform.Transform(gf.Vec3d(float(point[0]), float(point[1]), float(point[2])))
                )
                for point in points
            )
        ],
        dtype=numpy.float64,
    )

    faces: list[list[int]] = []
    cursor = 0
    for count in face_counts:
        polygon = [int(face_indices[cursor + i]) for i in range(int(count))]
        for index in range(1, int(count) - 1):
            faces.append([polygon[0], polygon[index], polygon[index + 1]])
        cursor += int(count)

    return vertices_object_frame, numpy.asarray(faces, dtype=numpy.int32).reshape(-1, 3)


def _extract_hand_kinematic_data(
    stage: Any,
    robot_prim_path: str,
    active_hand_joint_names: Sequence[str],
) -> dict[str, Any]:
    usd = importlib.import_module("pxr.Usd")

    root_prim = stage.GetPrimAtPath(robot_prim_path)
    joint_name_list: list[str] = []
    link_names: set[str] = set()
    parent_link_names: set[str] = set()
    child_link_names: set[str] = set()
    root_link_name = ""
    joint_parent_links: dict[str, str] = {}
    joint_child_links: dict[str, str] = {}
    joint_axes: dict[str, numpy.ndarray] = {}
    joint_local_poses_parent: dict[str, numpy.ndarray] = {}
    joint_local_poses_child: dict[str, numpy.ndarray] = {}

    for prim in usd.PrimRange(root_prim, usd.TraverseInstanceProxies()):
        if not str(prim.GetTypeName()).endswith("Joint"):
            continue

        joint_name = prim.GetName()
        body0_targets = prim.GetRelationship("physics:body0").GetTargets()
        body1_targets = prim.GetRelationship("physics:body1").GetTargets()

        # root: body0_targets are empty
        # body1 is unlikely empty, but just in case so we have to check it
        if not body1_targets:
            continue

        if not body0_targets:
            root_link_name = _path_name(body1_targets[0])
            link_names.add(root_link_name)
            continue
        # root_link_name = _path_name(body1_targets[0])
        # link_names.add(root_link_name)

        parent_link = _path_name(body0_targets[0])
        child_link = _path_name(body1_targets[0])

        joint_name_list.append(joint_name)
        link_names.add(parent_link)
        link_names.add(child_link)
        parent_link_names.add(parent_link)
        child_link_names.add(child_link)
        joint_parent_links[joint_name] = parent_link
        joint_child_links[joint_name] = child_link
        joint_axes[joint_name] = _joint_axis(prim)
        joint_local_poses_parent[joint_name] = _joint_pose(prim, "physics:localPos0", "physics:localRot0")
        joint_local_poses_child[joint_name] = _joint_pose(prim, "physics:localPos1", "physics:localRot1")

    link_name_list = sorted(link_names)
    if not root_link_name:
        root_link_name = sorted(parent_link_names - child_link_names)[0]

    return {
        "hand_root_link_name": root_link_name,
        "hand_joint_names": joint_name_list,
        "hand_active_joint_names": list(active_hand_joint_names),
        "hand_link_names": link_name_list,
        "hand_joint_parent_links": joint_parent_links,
        "hand_joint_child_links": joint_child_links,
        "hand_joint_axes": joint_axes,
        "hand_joint_local_poses_parent": joint_local_poses_parent,
        "hand_joint_local_poses_child": joint_local_poses_child,
    }


def _extract_hand_mimic_data(
    stage: Any,
    robot_prim_path: str,
) -> dict[str, Any]:
    usd = importlib.import_module("pxr.Usd")
    physx_schema = importlib.import_module("pxr.PhysxSchema")

    root_prim = stage.GetPrimAtPath(robot_prim_path)
    mimic_reference_joints: dict[str, str] = {}
    mimic_reference_axes: dict[str, str] = {}
    mimic_target_axes: dict[str, str] = {}
    mimic_gearing: dict[str, float] = {}
    mimic_offsets: dict[str, float] = {}

    for prim in usd.PrimRange(root_prim, usd.TraverseInstanceProxies()):
        if not str(prim.GetTypeName()).endswith("Joint"):
            continue

        mimic_instance_names = [
            schema_name.split(":", 1)[1]
            for schema_name in prim.GetAppliedSchemas()
            if schema_name.startswith("PhysxMimicJointAPI:")
        ]
        if not mimic_instance_names:
            continue

        target_joint_name = prim.GetName()
        for target_axis in mimic_instance_names:
            mimic_api = physx_schema.PhysxMimicJointAPI.Get(prim, target_axis)
            reference_joint_targets = mimic_api.GetReferenceJointRel().GetTargets()
            if not reference_joint_targets:
                continue

            reference_joint_name = _path_name(reference_joint_targets[0])
            reference_axis = str(mimic_api.GetReferenceJointAxisAttr().Get())
            gearing = float(mimic_api.GetGearingAttr().Get())
            offset = float(mimic_api.GetOffsetAttr().Get())

            mimic_reference_joints[target_joint_name] = reference_joint_name
            mimic_reference_axes[target_joint_name] = reference_axis
            mimic_target_axes[target_joint_name] = target_axis
            mimic_gearing[target_joint_name] = gearing
            mimic_offsets[target_joint_name] = offset

    return {
        "hand_joint_mimic_reference_joints": mimic_reference_joints,
        "hand_joint_mimic_reference_axes": mimic_reference_axes,
        "hand_joint_mimic_target_axes": mimic_target_axes,
        "hand_joint_mimic_gearing": mimic_gearing,
        "hand_joint_mimic_offsets": mimic_offsets,
    }


def _build_hand_env_gt_data_uncached(
    scene: Any,
    *,
    robot_prim_path: str,
    active_hand_joint_names: Sequence[str],
    pose_only: bool = True,
    target_name: str = "target",
    env_id: int = 0,
) -> dict[str, Any]:

    obj_name = target_name
    rigid_obj = scene.rigid_objects[obj_name]
    poses: dict[str, numpy.ndarray] = {}
    point_clouds: dict[str, numpy.ndarray] = {}
    vertices_map: dict[str, numpy.ndarray] = {}
    faces_map: dict[str, numpy.ndarray] = {}

    poses[obj_name] = _recorded_root_pose(rigid_obj, env_id)

    stage = importlib.import_module("omni.usd").get_context().get_stage()
    resolved_robot_prim_path = _resolve_env_prim_path(robot_prim_path, env_id)
    hand_kinematic_data = _extract_hand_kinematic_data(
        stage,
        resolved_robot_prim_path,
        active_hand_joint_names,
    )
    hand_mimic_data = _extract_hand_mimic_data(
        stage,
        resolved_robot_prim_path,
    )

    if pose_only:
        return {
            "poses": poses,
            "point_clouds": point_clouds,
            "vertices": vertices_map,
            "faces": faces_map,
            **hand_kinematic_data,
            **hand_mimic_data,
            "success": True,
            "message": "Pose-only GT generated",
        }

    resolved_target_prim_path = _resolve_env_prim_path(rigid_obj.cfg.prim_path, env_id)

    # Keep the original stable object-local frame contract for grasp planning,
    # then explicitly bake back the configured outer spawn scale. This fixes
    # the size mismatch without changing the frame convention used by the
    # downstream wrist-pose solving / execution pipeline.
    vertices_object_frame, faces = _collect_object_frame_mesh(
        stage,
        resolved_target_prim_path,
    )
    spawn_scale = _resolve_spawn_scale3(rigid_obj)
    vertices = (vertices_object_frame * spawn_scale.reshape(1, 3)).astype(numpy.float32)

    point_clouds[obj_name] = vertices
    vertices_map[obj_name] = vertices
    faces_map[obj_name] = faces

    return {
        "poses": poses,
        "point_clouds": point_clouds,
        "vertices": vertices_map,
        "faces": faces_map,
        **hand_kinematic_data,
        **hand_mimic_data,
        "success": True,
        "message": "GT generated successfully",
    }


def build_hand_env_gt_data(
    scene: Any,
    *,
    robot_prim_path: str,
    active_hand_joint_names: Sequence[str],
    pose_only: bool = True,
    target_name: str = "target",
    env_id: int = 0,
) -> dict[str, Any]:
    stage = importlib.import_module("omni.usd").get_context().get_stage()
    cache = getattr(scene, "_gt_static_cache", None)
    if cache is None or cache[0] != stage:
        cache = (stage, {})
        scene._gt_static_cache = cache
    rigid_obj = scene.rigid_objects[target_name]
    slot = (robot_prim_path, target_name, int(env_id), bool(pose_only))
    signature = (
        id(rigid_obj), getattr(rigid_obj.cfg.spawn, "usd_path", None),
        tuple(_resolve_spawn_scale3(rigid_obj)), tuple(active_hand_joint_names),
    )
    entry = cache[1].get(slot)
    if entry is None or entry[0] != signature:
        data = _build_hand_env_gt_data_uncached(
            scene, robot_prim_path=robot_prim_path,
            active_hand_joint_names=active_hand_joint_names,
            pose_only=pose_only, target_name=target_name, env_id=env_id,
        )
        # Keep only invariant data; callers may freely modify their returned copy.
        entry = (signature, {key: value for key, value in data.items() if key != "poses"})
        cache[1][slot] = entry
    data = copy.deepcopy(entry[1])
    data["poses"] = {
        target_name: _recorded_root_pose(rigid_obj, env_id)
    }
    return data

"""Model inputs and the collection-to-solver boundary; no CUDA solver required."""

from dataclasses import replace
from pathlib import Path
from scipy.spatial.transform import Rotation
from types import SimpleNamespace
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET
import unittest

import numpy as np

from dexgrasplab.kinematics.robot_config import (
    ARM_URDF_PATH,
    HAND_URDF_PATH,
    RIGHT_ARM_IK,
    RIGHT_HAND_IK,
    HAND_DATA_CONFIG,
)
from workflows.a2d_curobo import planning
from workflows.a2d_curobo.kinematics import JOINT_VALUE_LIMITS_RAD


def urdf_hand_data(path: Path) -> dict:
    root = ET.parse(path).getroot()
    joints = root.findall('joint')
    identity = [0., 0., 0., 1., 0., 0., 0.]
    links = [link.get('name') for link in root.findall('link')]
    parents = {j.get('name'): j.find('parent').get('link') for j in joints}
    children = {j.get('name'): j.find('child').get('link') for j in joints}
    origins = {}
    for j in joints:
        origin = j.find('origin')
        xyz = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
        rpy = np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')
        quat = Rotation.from_euler('xyz', rpy).as_quat()[[3, 0, 1, 2]]
        origins[j.get('name')] = np.r_[xyz, quat]
    mimic = {j.get('name'): j.find('mimic') for j in joints if j.find('mimic') is not None}
    return dict(
        hand_root_link_name=next(link for link in links if link not in children.values()),
        hand_joint_names=list(parents),
        hand_active_joint_names=[
            j.get('name') for j in joints
            if j.get('type') == 'revolute' and j.get('name') not in mimic
        ],
        hand_link_names=links,
        hand_joint_parent_links=parents,
        hand_joint_child_links=children,
        hand_joint_axes={
            j.get('name'): np.fromstring(j.find('axis').get('xyz'), sep=' ')
            if j.get('type') == 'revolute' else np.zeros(3)
            for j in joints
        },
        hand_joint_local_poses_parent=origins,
        hand_joint_local_poses_child={name: identity for name in parents},
        hand_joint_mimic_reference_joints={name: m.get('joint') for name, m in mimic.items()},
        hand_joint_mimic_reference_axes={name: 'axis' for name in mimic},
        hand_joint_mimic_target_axes={name: 'axis' for name in mimic},
        hand_joint_mimic_gearing={name: -float(m.get('multiplier', '1')) for name, m in mimic.items()},
        hand_joint_mimic_offsets={name: -float(m.get('offset', '0')) for name, m in mimic.items()},
    )


def integrated_hand_data() -> dict:
    """Build the same hand naming/frame input from the two existing URDFs."""
    from workflows.a2d_curobo.hand_data import normalize_hand_gt_data

    full = urdf_hand_data(ARM_URDF_PATH)
    hand = urdf_hand_data(HAND_URDF_PATH)
    config = HAND_DATA_CONFIG
    solver_prefix, joint_prefix = config['solver_prefix'], config['joint_prefix']
    full['hand_active_joint_names'] = [
        name.replace(solver_prefix, joint_prefix, 1) for name in hand['hand_active_joint_names']
    ]
    for field in (
        'hand_joint_mimic_reference_joints', 'hand_joint_mimic_reference_axes',
        'hand_joint_mimic_target_axes', 'hand_joint_mimic_gearing', 'hand_joint_mimic_offsets',
    ):
        full[field] = {
            name.replace(solver_prefix, joint_prefix, 1): (
                value.replace(solver_prefix, joint_prefix, 1)
                if field == 'hand_joint_mimic_reference_joints' else value
            )
            for name, value in hand[field].items()
        }
    return normalize_hand_gt_data(full)


class RobotConfigTests(unittest.TestCase):
    def test_arm_profile_references_real_model_joints_and_links(self):
        root = ET.parse(ARM_URDF_PATH).getroot()
        joints = {joint.get('name') for joint in root.findall('joint')}
        links = {link.get('name') for link in root.findall('link')}
        self.assertTrue(set(RIGHT_ARM_IK['arm2_joint_names']) <= joints)
        self.assertTrue(set(RIGHT_ARM_IK['locked_joint_names']) <= joints)
        self.assertTrue(set(RIGHT_ARM_IK['collision_link_names']) <= links)
        self.assertEqual(
            set(RIGHT_ARM_IK['collision_link_names']),
            set(RIGHT_ARM_IK['collision_spheres']),
        )
        for name, ignored in RIGHT_ARM_IK['self_collision_ignore'].items():
            self.assertIn(name, links)
            self.assertTrue(set(ignored) <= links)


    def test_hand_normalization_keeps_requested_side_and_native_tip_geometry(self):
        from dexgrasplab.kinematics.hand_kinematics import HandKinematics

        data = integrated_hand_data()
        config = HAND_DATA_CONFIG
        self.assertEqual(len(data['hand_active_joint_names']), 6)
        self.assertTrue(all(name.startswith(config['solver_prefix']) for name in data['hand_joint_names']))
        fk = HandKinematics.from_gt_data(data).forward_kinematics_from_active({})
        self.assertIn(config['root_frame'], fk.link_transforms)
        for name, parent, child, xyz, _rpy in config['tip_joints']:
            np.testing.assert_allclose(
                data['hand_joint_local_poses_parent'][name][:3], xyz, atol=1e-8,
            )
            self.assertIn(child, fk.fingertip_positions)

    def test_planning_factory_passes_model_and_existing_tuning(self):
        constructor = Mock()
        module = SimpleNamespace(CuroboArm2HandRootIKSolver=constructor)
        with patch.dict('sys.modules', {
            'dexgrasplab.kinematics.curobo_motion_planning': module,
        }):
            result = planning._make_solver(use_motion_gen_cuda_graph=False)
        self.assertIs(result, constructor.return_value)
        kwargs = constructor.call_args.kwargs
        for name, value in RIGHT_ARM_IK.items():
            self.assertEqual(kwargs[name], value)
        self.assertEqual(kwargs['num_seeds'], planning.DEFAULT_CUROBO_SEEDS)
        self.assertEqual(kwargs['position_threshold_m'], planning.a2d_config.EXECUTE_WRIST_POS_TOL_M)
        self.assertEqual(kwargs['rotation_threshold_rad'], planning.a2d_config.EXECUTE_WRIST_ROT_TOL_RAD)
        self.assertFalse(kwargs['use_motion_gen_cuda_graph'])
        self.assertEqual(kwargs['joint_limits_by_name'], {
            name: JOINT_VALUE_LIMITS_RAD[name] for name in RIGHT_ARM_IK['arm2_joint_names']
        })

    def test_explicit_hand_geometry_is_used_and_instance_local(self):
        from dexgrasplab.kinematics.hand_ik_placo import PlacoHandIKSolver
        from dexgrasplab.kinematics.hand_kinematics import HandKinematics

        kin = HandKinematics.from_gt_data(urdf_hand_data(HAND_URDF_PATH))
        default = PlacoHandIKSolver(kin, urdf_path=HAND_URDF_PATH)
        custom_config = replace(RIGHT_HAND_IK, thumb_tip_offset_local=(0.002, 0., -0.001))
        custom = PlacoHandIKSolver(kin, urdf_path=HAND_URDF_PATH, hand_config=custom_config)
        rotation = np.asarray(default._robot.get_T_world_frame(default.THUMB_TIP_LINK))[:3, :3]
        p_default = default._tip_position(default.THUMB_TIP_LINK, default.THUMB_TIP_OFFSET_LOCAL)
        p_custom = custom._tip_position(custom.THUMB_TIP_LINK, custom.THUMB_TIP_OFFSET_LOCAL)
        np.testing.assert_allclose(p_custom - p_default, rotation @ [0.002, 0., 0.], atol=1e-12)
        custom.THUMB_TIP_OFFSET_LOCAL[0] = 0.5
        np.testing.assert_array_equal(default.THUMB_TIP_OFFSET_LOCAL, RIGHT_HAND_IK.thumb_tip_offset_local)


if __name__ == '__main__':
    unittest.main()

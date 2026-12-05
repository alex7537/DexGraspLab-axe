"""High-level hand kinematics utilities built on top of hand_tf_ry2."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from dexgrasplab.kinematics.hand_tf_ry2 import (
    HandFKResult,
    HandTFModel,
    build_hand_tf_model,
    compute_root_relative_fk,
    joint_state_dict_from_array,
)


class HandKinematics:
    def __init__(
        self,
        model: HandTFModel,
        mimic_reference_joints: Mapping[str, str],
        mimic_reference_axes: Mapping[str, str],
        mimic_target_axes: Mapping[str, str],
        mimic_gearing: Mapping[str, float],
        mimic_offsets: Mapping[str, float],
    ) -> None:
        self.model = model
        self.mimic_reference_joints = dict(mimic_reference_joints)
        self.mimic_reference_axes = dict(mimic_reference_axes)
        self.mimic_target_axes = dict(mimic_target_axes)
        self.mimic_gearing = {
            joint_name: float(value)
            for joint_name, value in mimic_gearing.items()
        }
        self.mimic_offsets = {
            joint_name: float(value)
            for joint_name, value in mimic_offsets.items()
        }

    @classmethod
    def from_gt_data(cls, gt_data: Mapping[str, Any]) -> "HandKinematics":
        return cls(
            model=build_hand_tf_model(gt_data),
            mimic_reference_joints=gt_data.get("hand_joint_mimic_reference_joints", {}),
            mimic_reference_axes=gt_data.get("hand_joint_mimic_reference_axes", {}),
            mimic_target_axes=gt_data.get("hand_joint_mimic_target_axes", {}),
            mimic_gearing=gt_data.get("hand_joint_mimic_gearing", {}),
            mimic_offsets=gt_data.get("hand_joint_mimic_offsets", {}),
        )

    @property
    def joint_names(self) -> list[str]:
        return self.model.joint_names

    @property
    def active_joint_names(self) -> list[str]:
        return self.model.active_joint_names

    @property
    def passive_joint_names(self) -> list[str]:
        return self.model.passive_joint_names

    def build_full_joint_state(
        self,
        joint_values_by_name: Mapping[str, float],
    ) -> dict[str, float]:
        full_joint_state = {
            joint_name: 0.0
            for joint_name in self.model.joint_names
        }

        for joint_name, joint_value in joint_values_by_name.items():
            full_joint_state[str(joint_name)] = float(joint_value)

        for target_joint_name, reference_joint_name in self.mimic_reference_joints.items():
            full_joint_state[target_joint_name] = -(
                self.mimic_gearing[target_joint_name] * full_joint_state[reference_joint_name]
                + self.mimic_offsets[target_joint_name]
            )

        return full_joint_state

    def build_full_joint_state_from_array(
        self,
        joint_values: Sequence[float],
        joint_names_in_state_order: Sequence[str] | None = None,
    ) -> dict[str, float]:
        if joint_names_in_state_order is None:
            joint_names_in_state_order = self.model.active_joint_names
        joint_values_by_name = joint_state_dict_from_array(
            joint_values,
            joint_names_in_state_order,
        )
        return self.build_full_joint_state(joint_values_by_name)

    def joint_state_to_array(
        self,
        joint_values_by_name: Mapping[str, float],
        joint_names_in_order: Sequence[str] | None = None,
    ) -> np.ndarray:
        if joint_names_in_order is None:
            joint_names_in_order = self.model.joint_names
        return np.asarray(
            [float(joint_values_by_name.get(joint_name, 0.0)) for joint_name in joint_names_in_order],
            dtype=np.float64,
        )

    def forward_kinematics(
        self,
        joint_values_by_name: Mapping[str, float],
    ) -> HandFKResult:
        return compute_root_relative_fk(self.model, joint_values_by_name)

    def forward_kinematics_from_active(
        self,
        joint_values_by_name: Mapping[str, float],
    ) -> HandFKResult:
        full_joint_state = self.build_full_joint_state(joint_values_by_name)
        return self.forward_kinematics(full_joint_state)

    def forward_kinematics_from_active_array(
        self,
        joint_values: Sequence[float],
        joint_names_in_state_order: Sequence[str] | None = None,
    ) -> HandFKResult:
        full_joint_state = self.build_full_joint_state_from_array(
            joint_values,
            joint_names_in_state_order,
        )
        return self.forward_kinematics(full_joint_state)


__all__ = [
    "HandKinematics",
]

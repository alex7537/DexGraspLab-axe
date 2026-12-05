"""Antipodal contact pair sampling on triangle meshes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class AntipodalContactPair:
    p1_world: np.ndarray
    p2_world: np.ndarray
    n1_world: np.ndarray
    n2_world: np.ndarray
    v_world: np.ndarray
    width: float
    p1_face_index: int
    p2_face_index: int
    p1_angle_rad: float
    p2_angle_rad: float
    score: float


def _normalize_rows(vectors: np.ndarray, eps: float) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return vectors / norms


class AntipodalSampler:
    def __init__(
        self,
        vertices: Sequence[Sequence[float]],
        faces: Sequence[Sequence[int]],
    ) -> None:
        self.vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.asarray(faces, dtype=np.int32).reshape(-1, 3)

        self.tri_v0 = self.vertices[self.faces[:, 0]]
        self.tri_v1 = self.vertices[self.faces[:, 1]]
        self.tri_v2 = self.vertices[self.faces[:, 2]]
        self.tri_e1 = self.tri_v1 - self.tri_v0
        self.tri_e2 = self.tri_v2 - self.tri_v0

        bbox_min = self.vertices.min(axis=0)
        bbox_max = self.vertices.max(axis=0)
        self.mesh_scale = float(np.linalg.norm(bbox_max - bbox_min))
        self.eps = max(1e-12, 1e-9 * self.mesh_scale)

        raw_face_normals = np.cross(self.tri_e1, self.tri_e2)
        raw_norms = np.linalg.norm(raw_face_normals, axis=1)
        self.face_areas = 0.5 * raw_norms
        self.face_normals = _normalize_rows(raw_face_normals, self.eps)

        self.valid_face_indices = np.flatnonzero(self.face_areas > self.eps)
        valid_face_areas = self.face_areas[self.valid_face_indices]
        self.valid_face_probabilities = valid_face_areas / valid_face_areas.sum()

    def _sample_face_index(self, rng: np.random.Generator) -> int:
        sampled = rng.choice(
            self.valid_face_indices,
            p=self.valid_face_probabilities,
        )
        return int(sampled)

    def _sample_point_on_face(
        self,
        face_index: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        r1 = float(rng.random())
        r2 = float(rng.random())
        sqrt_r1 = np.sqrt(r1)
        b0 = 1.0 - sqrt_r1
        b1 = sqrt_r1 * (1.0 - r2)
        b2 = sqrt_r1 * r2
        return (
            b0 * self.tri_v0[face_index]
            + b1 * self.tri_v1[face_index]
            + b2 * self.tri_v2[face_index]
        )

    def _ray_triangle_intersections(
        self,
        ray_origin: np.ndarray,
        ray_direction: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        direction = np.asarray(ray_direction, dtype=np.float64).reshape(3)
        direction_norm = np.linalg.norm(direction)
        if direction_norm <= self.eps:
            return np.empty((0,), dtype=np.int32), np.empty((0, 3), dtype=np.float64)
        direction = direction / direction_norm

        pvec = np.cross(np.broadcast_to(direction, self.tri_e2.shape), self.tri_e2)
        det = np.einsum("ij,ij->i", self.tri_e1, pvec)
        det_mask = np.abs(det) > self.eps
        if not np.any(det_mask):
            return np.empty((0,), dtype=np.int32), np.empty((0, 3), dtype=np.float64)

        inv_det = np.zeros_like(det)
        inv_det[det_mask] = 1.0 / det[det_mask]

        tvec = np.asarray(ray_origin, dtype=np.float64).reshape(1, 3) - self.tri_v0
        u = np.einsum("ij,ij->i", tvec, pvec) * inv_det

        qvec = np.cross(tvec, self.tri_e1)
        v = np.einsum("j,ij->i", direction, qvec) * inv_det
        t = np.einsum("ij,ij->i", self.tri_e2, qvec) * inv_det

        mask = det_mask
        mask &= u >= -self.eps
        mask &= v >= -self.eps
        mask &= (u + v) <= 1.0 + self.eps
        mask &= t > self.eps
        if not np.any(mask):
            return np.empty((0,), dtype=np.int32), np.empty((0, 3), dtype=np.float64)

        face_indices = np.flatnonzero(mask)
        hit_points = ray_origin.reshape(1, 3) + t[mask].reshape(-1, 1) * direction.reshape(1, 3)
        order = np.argsort(t[mask])
        return face_indices[order].astype(np.int32), hit_points[order].astype(np.float64)

    def sample_contact_pair(
        self,
        rng: np.random.Generator,
        *,
        min_width: float = 0.0,
        max_width: float = np.inf,
        max_angle_friction_rad: float = np.deg2rad(30.0),
    ) -> AntipodalContactPair | None:
        p1_face_index = self._sample_face_index(rng)
        p1_world = self._sample_point_on_face(p1_face_index, rng)
        n1_world = self.face_normals[p1_face_index]

        ray_origin = p1_world - n1_world * (10.0 * self.eps)
        ray_direction = -n1_world
        hit_face_indices, hit_points = self._ray_triangle_intersections(ray_origin, ray_direction)
        if hit_face_indices.size == 0:
            return None

        different_face_mask = hit_face_indices != p1_face_index
        if not np.any(different_face_mask):
            return None

        for p2_face_index, p2_world in zip(
            hit_face_indices[different_face_mask],
            hit_points[different_face_mask],
        ):
            p2_face_index = int(p2_face_index)
            n2_world = self.face_normals[p2_face_index]

            v_world = p2_world - p1_world
            width = float(np.linalg.norm(v_world))
            if width <= self.eps or width < float(min_width):
                continue
            if width > float(max_width):
                # Ray intersections are ordered nearest-to-farthest.
                break
            v_world = v_world / width

            p1_cos = float(np.clip(np.dot(-v_world, n1_world), -1.0, 1.0))
            p2_cos = float(np.clip(np.dot(v_world, n2_world), -1.0, 1.0))
            p1_angle_rad = float(np.arccos(p1_cos))
            p2_angle_rad = float(np.arccos(p2_cos))
            if p1_angle_rad > float(max_angle_friction_rad):
                continue
            if p2_angle_rad > float(max_angle_friction_rad):
                continue

            score = 0.5 * (p1_cos + p2_cos)
            return AntipodalContactPair(
                p1_world=np.asarray(p1_world, dtype=np.float64),
                p2_world=np.asarray(p2_world, dtype=np.float64),
                n1_world=np.asarray(n1_world, dtype=np.float64),
                n2_world=np.asarray(n2_world, dtype=np.float64),
                v_world=np.asarray(v_world, dtype=np.float64),
                width=width,
                p1_face_index=p1_face_index,
                p2_face_index=p2_face_index,
                p1_angle_rad=p1_angle_rad,
                p2_angle_rad=p2_angle_rad,
                score=float(score),
            )

        return None

    def sample_contact_pairs(
        self,
        *,
        num_pairs: int,
        max_attempts: int,
        min_width: float = 0.0,
        max_width: float = np.inf,
        max_angle_friction_rad: float = np.deg2rad(30.0),
        random_seed: int | None = None,
    ) -> list[AntipodalContactPair]:
        rng = np.random.default_rng(random_seed)
        pairs: list[AntipodalContactPair] = []

        for _ in range(int(max_attempts)):
            if len(pairs) >= int(num_pairs):
                break
            pair = self.sample_contact_pair(
                rng,
                min_width=min_width,
                max_width=max_width,
                max_angle_friction_rad=max_angle_friction_rad,
            )
            if pair is not None:
                pairs.append(pair)

        return pairs


__all__ = [
    "AntipodalContactPair",
    "AntipodalSampler",
]

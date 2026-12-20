"""Object-frame human priors and bounded geometric references. No force calibration."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from tactile_spade.contracts import HumanTactileEpisode
from tactile_spade.stage1.geometry_recovery import MANO_REGION_NAMES, MANOCanonicalModel
from tactile_spade.stage2 import RobotHandURDFModel


@dataclass
class Reference:
    source_id: str
    urdf_hash: str
    joint_names: list[str]
    time_s: np.ndarray
    anchor_object_m: np.ndarray
    object_vertex: np.ndarray
    importance: np.ndarray
    q_ref: np.ndarray
    pad_error_m: np.ndarray


def retarget(ep: HumanTactileEpisode, robot: RobotHandURDFModel, world_from_object,
             q0, *, max_gap_m=.012, template=None):
    """Right-hand rigid objects only. Caller supplies registered robot-side object poses.

    The Stage 1 synthetic layout is the default. External estimates need matching UV
    and region indices. Missing anchors have index -1 and zero supervision weight.
    """
    ep.validate()
    poses, prev = np.asarray(world_from_object), np.asarray(q0, dtype=float)
    if (ep.object_is_articulated or poses.shape != (ep.T, 4, 4)
            or prev.shape != (robot.num_dof,) or np.any(prev < robot.q_min)
            or np.any(prev > robot.q_max) or not 0 < ep.fps < np.inf or not 0 < max_gap_m < np.inf):
        raise ValueError("invalid registration, initial pose, clock or object type")
    for transforms in (poses, ep.object_T_cam):
        r = transforms[:, :3, :3]
        if (not np.isfinite(transforms).all() or not np.allclose(np.linalg.det(r), 1, atol=1e-4)
                or not np.allclose(r @ r.transpose(0, 2, 1), np.eye(3), atol=1e-4)
                or not np.allclose(transforms[:, 3], [0, 0, 0, 1])):
            raise ValueError("expected SE(3) transforms")
    template = template or MANOCanonicalModel()
    u, v = np.rint(template.vertex_uv*127).astype(int).T
    regions = [MANO_REGION_NAMES.index(p.region) for p in robot.pads]
    anchors = np.zeros((ep.T, len(regions), 3))
    weights = np.zeros(anchors.shape[:2])
    indices = np.full(weights.shape, -1, dtype=int)
    errors = np.zeros_like(weights)
    path = np.empty((ep.T, robot.num_dof))
    delta = np.array([j.velocity for j in robot.joints])/ep.fps
    for t, transform in enumerate(ep.object_T_cam):
        if ep.hand_valid[t, 1]:
            obj = ep.object_verts_cam[t]
            gap, idx = cKDTree(obj).query(ep.hand_verts_cam[t, 1])
            uv = ep.uv_pressure_map[t, 1, v, u]
            relative = .5*(uv + ep.hand_force_mag_rel[t, 1])
            strength = np.linalg.norm(ep.obj_force_vec_rel[t, idx], axis=-1)
            score = (ep.fusion_confidence[t]*ep.hand_contact_prob[t, 1]*ep.obj_contact_prob[t, idx]
                     * relative * (.5 + .5*strength) * np.maximum(0, 1-gap/max_gap_m))
            if not np.isfinite(score).all() or score.min() < 0:
                raise ValueError("invalid human confidence")
            for p, region in enumerate(regions):
                importance = np.where(template.vertex_region_ids == region, score, 0.)
                h = importance.argmax()
                if importance[h] > 0:
                    indices[t, p] = idx[h]
                    weights[t, p] = min(importance[h], 1.)
                    anchors[t, p] = (obj[idx[h]] - transform[:3, 3]) @ transform[:3, :3]
        goal = anchors[t] @ poses[t, :3, :3].T + poses[t, :3, 3]
        if weights[t].any():
            scale = np.sqrt(weights[t, :, None])/.005

            def residual(q):
                xyz = robot.pad_centers_and_jacobians_np(q)[0]
                return np.r_[((xyz-goal)*scale).ravel(), .1*(q-prev)/delta]

            def jacobian(q):
                jac = robot.pad_centers_and_jacobians_np(q)[2]
                return np.vstack([(jac*scale[..., None]).reshape(-1, len(q)), np.diag(.1/delta)])

            result = least_squares(residual, prev, jac=jacobian,
                                   bounds=(np.maximum(robot.q_min, prev-delta),
                                           np.minimum(robot.q_max, prev+delta)))
            if not result.success:
                raise ValueError("IK did not converge")
            prev = result.x
            xyz = robot.pad_centers_and_jacobians_np(prev)[0]
            errors[t] = np.where(weights[t] > 0, np.linalg.norm(xyz-goal, axis=1), 0.)
        path[t] = prev
    return Reference(ep.episode_id, robot.urdf_hash, robot.joint_names, np.arange(ep.T)/ep.fps,
                     anchors, indices, weights, path, errors)

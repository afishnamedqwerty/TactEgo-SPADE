"""Canonical 5 Held-Out Tactile Benchmark Environments (Phase 3 Exit Gate, Section 8)."""

from __future__ import annotations

from typing import Any, Dict, Type

from tactile_spade.stage4.env_contract import BaseTactileSPADEEnv


class FragilePinchEnv(BaseTactileSPADEEnv):
    """Domain 1: Lift a 120 g thin-walled paper cup without exceeding P_fragile = 14 kPa."""

    def get_scene_spec(self) -> Dict[str, Any]:
        return {
            "env_name": "fragile_pinch",
            "task_type": "lift",
            "object_uri": "simready://cups/thin_paper_cup.usd",
            "object_shape": "thin_cup",
            "object_extents": (0.035, 0.035, 0.10),
            "goal_offset": [0.0, 0.0, 0.09],
            "fragility_ceiling_pa": 14000.0,
            "v_slip_max": 0.025,
            "visual_occlusion": 0.25,
            "domain_randomization": {
                "mass_kg": (0.09, 0.16),
                "mu_static": (0.34, 0.52),
                "stiffness_eff": (1.1e5, 1.8e5),
            },
            "tactile_taxonomy_tags": ["fragile-pinch"],
            "skill_hint_text": "Apply gentle opposing fingertip pinch below 14 kPa while lifting smoothly.",
            "cosmos_prompt": "Egocentric POV of a robotic dexterous hand gently pinching a thin paper cup on a kitchen counter.",
        }


class LowMuShearLiftEnv(BaseTactileSPADEEnv):
    """Domain 2: Lift a heavy low-friction wet cylinder (mu ~ 0.20-0.30) without tangential slip."""

    def get_scene_spec(self) -> Dict[str, Any]:
        return {
            "env_name": "low_mu_shear_lift",
            "task_type": "lift",
            "object_uri": "simready://bottles/wet_glass_cylinder.usd",
            "object_shape": "cylinder",
            "object_extents": (0.032, 0.032, 0.12),
            "goal_offset": [0.06, 0.0, 0.11],
            "fragility_ceiling_pa": 36000.0,
            "v_slip_max": 0.015,
            "visual_occlusion": 0.15,
            "domain_randomization": {
                "mass_kg": (0.28, 0.42),
                "mu_static": (0.20, 0.30),
                "stiffness_eff": (1.6e5, 2.4e5),
            },
            "tactile_taxonomy_tags": ["precision-shear"],
            "skill_hint_text": "Increase normal grip force early to satisfy Coulomb friction cone on slippery surface.",
            "cosmos_prompt": "Egocentric POV of a robotic hand lifting a wet frosted-glass cylinder on a stainless bench.",
        }


class BlindInHandReorientationEnv(BaseTactileSPADEEnv):
    """Domain 3: Reorient/translate object laterally under heavy 65% visual thumb/hand occlusion."""

    def get_scene_spec(self) -> Dict[str, Any]:
        return {
            "env_name": "blind_in_hand_reorientation",
            "task_type": "lift",
            "object_uri": "simready://blocks/precision_prism.usd",
            "object_shape": "box",
            "object_extents": (0.050, 0.050, 0.075),
            "goal_offset": [-0.075, 0.065, 0.045],
            "fragility_ceiling_pa": 26000.0,
            "v_slip_max": 0.020,
            "visual_occlusion": 0.65,
            "domain_randomization": {
                "mass_kg": (0.14, 0.28),
                "mu_static": (0.40, 0.65),
                "stiffness_eff": (1.5e5, 2.2e5),
            },
            "tactile_taxonomy_tags": ["blind-regrasp", "in-hand-gait"],
            "skill_hint_text": "Rely on compliant taxel contact localization under heavy visual occlusion.",
            "cosmos_prompt": "Egocentric POV of a robotic hand reorienting a dark cube under heavy thumb occlusion.",
        }


class ArticulatedDetentEnv(BaseTactileSPADEEnv):
    """Domain 4: Rotate an articulated rotary detent knob past detent resistance."""

    def get_scene_spec(self) -> Dict[str, Any]:
        return {
            "env_name": "articulated_detent",
            "task_type": "articulated_detent",
            "object_uri": "simready://switches/rotary_detent_knob.urdf",
            "object_shape": "cylinder",
            "object_extents": (0.026, 0.026, 0.045),
            "goal_offset": [0.0, 0.0, 0.0],
            "goal_dof": 0.70,
            "detent_torque_nm": 0.12,
            "fragility_ceiling_pa": 28000.0,
            "v_slip_max": 0.020,
            "visual_occlusion": 0.20,
            "domain_randomization": {
                "mass_kg": (0.12, 0.22),
                "mu_static": (0.38, 0.62),
                "stiffness_eff": (1.6e5, 2.4e5),
            },
            "tactile_taxonomy_tags": ["articulated-detent"],
            "skill_hint_text": "Pinch knob firmly and apply rotational wrist torque to clear mechanical detent.",
            "cosmos_prompt": "Egocentric POV of a robotic hand twisting a rotary detent knob on a lab instrument panel.",
        }


class DeformableComplianceEnv(BaseTactileSPADEEnv):
    """Domain 5: Grasp a soft compliant object with wide stiffness variation without over-compression."""

    def get_scene_spec(self) -> Dict[str, Any]:
        return {
            "env_name": "deformable_compliance",
            "task_type": "lift",
            "object_uri": "simready://soft/compliant_silicone_bottle.usd",
            "object_shape": "cylinder",
            "object_extents": (0.036, 0.036, 0.11),
            "goal_offset": [0.0, 0.0, 0.085],
            "fragility_ceiling_pa": 16500.0,
            "v_slip_max": 0.022,
            "visual_occlusion": 0.22,
            "domain_randomization": {
                "mass_kg": (0.11, 0.24),
                "mu_static": (0.42, 0.72),
                "stiffness_eff": (0.9e5, 2.2e5),
            },
            "tactile_taxonomy_tags": ["fragile-pinch", "deformable-compliance"],
            "skill_hint_text": "Probe compliance gently during exploratory touch window, then regulate pinch pressure.",
            "cosmos_prompt": "Egocentric POV of a robotic hand lifting a soft matte silicone bottle on a workshop table.",
        }


CANONICAL_BENCHMARK_ENVS: Dict[str, Type[BaseTactileSPADEEnv]] = {
    "fragile_pinch": FragilePinchEnv,
    "low_mu_shear_lift": LowMuShearLiftEnv,
    "blind_in_hand_reorientation": BlindInHandReorientationEnv,
    "articulated_detent": ArticulatedDetentEnv,
    "deformable_compliance": DeformableComplianceEnv,
}

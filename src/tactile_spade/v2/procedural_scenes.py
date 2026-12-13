"""Tactile-SPADE v2.0: Procedural Large-Scale 3D Scene & Articulated Asset Generator.

Emits rich, multi-object, multi-physics SceneTaskIR blueprints across:
  1. Living Room Cleanup & Garbage Removal (articulated trash bin, tearable plastic bag, soft cushions)
  2. Kitchen Dishwasher + Wet Countertop Workflow (articulated dishwasher door/rack, fragile ceramic plates,
     viscous soapy counter film, compliant sponge, hinged upper cupboards)
  3. Robotic Surgical Operating Suite (bimanual humanoid + RCM trocar + needle driver/forceps,
     visco-hyperelastic tissue phantom, surgical suture thread, irrigation fluid)
"""

from __future__ import annotations

from typing import Dict, List
import numpy as np

from tactile_spade.v2.scene_ir import (
    ArticulationJointIR,
    DomainRandomizationIR,
    MaterialPhysicsSpec,
    PhysicsMaterialKind,
    RobotEmbodimentIR,
    SceneObjectIR,
    SceneTaskIR,
    VerifierSpecIR,
)


def generate_living_room_garbage_scene(seed: int = 42, bag_payload_kg: float = 1.6) -> SceneTaskIR:
    """Procedural living room with cluttered coffee table, sofa cushions, articulated trash bin,
    and tearable thin-shell plastic garbage bag requiring bimanual lifting & whole-body balance."""
    rng = np.random.default_rng(seed)
    jitter_x = float(rng.uniform(-0.08, 0.08))
    return SceneTaskIR(
        scene_id=f"living_room_garbage_{seed:03d}",
        domain_name="living_room_cleanup_and_garbage",
        description="Tidy living room clutter, open articulated trash bin, tie and carry tearable garbage bag.",
        robot=RobotEmbodimentIR(
            embodiment_type="humanoid_bimanual",
            base_position=(-0.55, 0.0, 0.0),
            enable_locomotion=True,
            enable_bimanual=True,
        ),
        objects=[
            SceneObjectIR(
                object_id="trash_bin_lid",
                category="articulated_trash_bin",
                asset_uri="simready://household/step_trash_bin.usd",
                shape="box",
                extents=(0.34, 0.28, 0.62),
                position=(0.45 + jitter_x, -0.35, 0.31),
                material=MaterialPhysicsSpec(kind=PhysicsMaterialKind.ARTICULATED, mass_kg=2.2, mu_static=0.55),
                articulation=ArticulationJointIR(
                    name="lid_hinge", joint_type="revolute", axis=(0.0, 1.0, 0.0), lower=0.0, upper=1.45, detent_torque_nm=0.18
                ),
                semantic_state={"room": "living_room", "is_open": False},
            ),
            SceneObjectIR(
                object_id="garbage_bag",
                category="plastic_trash_bag",
                asset_uri="procedural://cloth/ldpe_trash_bag.usd",
                shape="sheet",
                extents=(0.32, 0.32, 0.002),
                position=(0.45 + jitter_x, -0.35, 0.58),
                material=MaterialPhysicsSpec(
                    kind=PhysicsMaterialKind.CLOTH_SHELL,
                    mass_kg=bag_payload_kg,
                    mu_static=0.38,
                    youngs_modulus_pa=2.8e5,
                    fragility_ceiling_pa=35000.0,
                    tear_stress_pa=5.2e4,
                ),
                semantic_state={"room": "living_room", "is_tied": False, "is_inside_bin": True},
            ),
            SceneObjectIR(
                object_id="sofa_cushion",
                category="deformable_cushion",
                asset_uri="simready://furniture/linen_cushion.usd",
                shape="box",
                extents=(0.42, 0.42, 0.14),
                position=(1.10, 0.65, 0.45),
                material=MaterialPhysicsSpec(
                    kind=PhysicsMaterialKind.SOFT_FEM_TISSUE,
                    mass_kg=0.85,
                    mu_static=0.72,
                    youngs_modulus_pa=3.5e4,
                    poisson_ratio=0.35,
                    fragility_ceiling_pa=24000.0,
                ),
                semantic_state={"room": "living_room", "is_tidy": False},
            ),
            SceneObjectIR(
                object_id="coffee_mug_clutter",
                category="fragile_ceramic_mug",
                asset_uri="simready://kitchen/ceramic_mug.usd",
                shape="thin_cup",
                extents=(0.042, 0.042, 0.095),
                position=(0.15, 0.25, 0.48),
                material=MaterialPhysicsSpec(
                    kind=PhysicsMaterialKind.RIGID,
                    mass_kg=0.28,
                    mu_static=0.42,
                    fragility_ceiling_pa=18000.0,
                ),
                semantic_state={"room": "living_room", "is_dirty": True},
            ),
        ],
        verifier=VerifierSpecIR(
            task_family="bimanual_garbage_bag_lift",
            target_object_id="garbage_bag",
            goal_position=(0.45 + jitter_x, -0.35, 0.88),
            fragility_ceiling_pa=35000.0,
            max_von_mises_stress_pa=5.2e4,
            max_slip_speed_mps=0.025,
            episode_horizon_steps=60,
        ),
        domain_randomization=DomainRandomizationIR(mass_scale=(0.75, 1.35), mu_scale=(0.75, 1.25)),
        cosmos_prompt=(
            "Egocentric POV from a humanoid robot in a sunlit modern living room opening a stainless trash bin "
            "and lifting a dark plastic garbage bag with both dexterous tactile hands."
        ),
        tactile_taxonomy_tags=["bimanual-lift", "cloth-tear-safe", "whole-body-balance"],
        skill_hint_text="Distribute garbage bag load symmetrically across both hands to keep tensile stress below tear limit and ZMP centered.",
    )


def generate_kitchen_dishwasher_scene(seed: int = 43) -> SceneTaskIR:
    """Procedural kitchen with articulated dishwasher door & sliding rack, fragile ceramic plates,
    viscous soapy counter film, compliant sponge, and hinged upper cupboards."""
    rng = np.random.default_rng(seed)
    plate_y = float(rng.uniform(-0.10, 0.10))
    return SceneTaskIR(
        scene_id=f"kitchen_dishwasher_workflow_{seed:03d}",
        domain_name="kitchen_dishwasher_and_counter",
        description="Load dirty fragile plates into articulated dishwasher, wipe wet counter film with sponge, unload clean plates into upper cupboard.",
        robot=RobotEmbodimentIR(
            embodiment_type="humanoid_bimanual",
            base_position=(-0.50, 0.0, 0.0),
            enable_locomotion=True,
            enable_bimanual=True,
        ),
        objects=[
            SceneObjectIR(
                object_id="dishwasher_door",
                category="articulated_appliance_door",
                asset_uri="simready://kitchen/dishwasher_unit.urdf",
                shape="box",
                extents=(0.60, 0.06, 0.72),
                position=(0.48, -0.55, 0.42),
                material=MaterialPhysicsSpec(kind=PhysicsMaterialKind.ARTICULATED, mass_kg=6.5, mu_static=0.55),
                articulation=ArticulationJointIR(
                    name="door_hinge", joint_type="revolute", axis=(0.0, 1.0, 0.0), lower=0.0, upper=1.55, detent_torque_nm=0.45
                ),
                semantic_state={"room": "kitchen", "is_open": False, "cycle_done": False},
            ),
            SceneObjectIR(
                object_id="dishwasher_rack",
                category="sliding_wire_rack",
                asset_uri="simready://kitchen/dishwasher_rack.urdf",
                shape="box",
                extents=(0.52, 0.52, 0.12),
                position=(0.48, -0.55, 0.36),
                material=MaterialPhysicsSpec(kind=PhysicsMaterialKind.ARTICULATED, mass_kg=1.8, mu_static=0.45),
                articulation=ArticulationJointIR(
                    name="rack_slide", joint_type="prismatic", axis=(-1.0, 0.0, 0.0), lower=0.0, upper=0.45, detent_torque_nm=0.10
                ),
                semantic_state={"room": "kitchen", "is_extended": False},
            ),
            SceneObjectIR(
                object_id="ceramic_dinner_plate",
                category="fragile_ceramic_plate",
                asset_uri="simready://kitchen/ceramic_plate_26cm.usd",
                shape="cylinder",
                extents=(0.13, 0.13, 0.02),
                position=(0.25, plate_y, 0.88),
                material=MaterialPhysicsSpec(
                    kind=PhysicsMaterialKind.RIGID,
                    mass_kg=0.42,
                    mu_static=0.28,  # Wet soapy porcelain -> low friction!
                    mu_dynamic=0.22,
                    fragility_ceiling_pa=16000.0,
                ),
                semantic_state={"room": "kitchen", "is_clean": False, "location": "counter"},
            ),
            SceneObjectIR(
                object_id="kitchen_sponge",
                category="compliant_sponge",
                asset_uri="procedural://soft/cellulose_sponge.usd",
                shape="box",
                extents=(0.11, 0.07, 0.03),
                position=(0.20, 0.22, 0.88),
                material=MaterialPhysicsSpec(
                    kind=PhysicsMaterialKind.SOFT_FEM_TISSUE,
                    mass_kg=0.06,
                    mu_static=0.62,
                    youngs_modulus_pa=4.2e4,
                    fragility_ceiling_pa=28000.0,
                ),
                semantic_state={"room": "kitchen", "is_wet": True},
            ),
            SceneObjectIR(
                object_id="counter_soap_film",
                category="viscous_surface_film",
                asset_uri="procedural://fluid/counter_soap_film.usd",
                shape="sheet",
                extents=(0.60, 0.50, 0.002),
                position=(0.22, 0.05, 0.86),
                material=MaterialPhysicsSpec(
                    kind=PhysicsMaterialKind.FLUID_FILM,
                    mass_kg=0.02,
                    mu_static=0.22,
                    viscosity_pa_s=0.008,
                ),
                is_static=True,
                semantic_state={"room": "kitchen", "is_clean": False},
            ),
            SceneObjectIR(
                object_id="upper_cupboard_door",
                category="articulated_cupboard",
                asset_uri="simready://kitchen/upper_cupboard.urdf",
                shape="box",
                extents=(0.03, 0.45, 0.65),
                position=(0.55, 0.30, 1.48),
                material=MaterialPhysicsSpec(kind=PhysicsMaterialKind.ARTICULATED, mass_kg=3.1, mu_static=0.55),
                articulation=ArticulationJointIR(
                    name="cupboard_hinge", joint_type="revolute", axis=(0.0, 0.0, 1.0), lower=0.0, upper=1.65, detent_torque_nm=0.15
                ),
                semantic_state={"room": "kitchen", "is_open": False},
            ),
        ],
        verifier=VerifierSpecIR(
            task_family="wet_counter_wipe_and_plate_load",
            target_object_id="kitchen_sponge",
            goal_position=(0.28, -0.05, 0.88),
            fragility_ceiling_pa=16000.0,
            max_slip_speed_mps=0.020,
            episode_horizon_steps=60,
        ),
        cosmos_prompt=(
            "Egocentric POV from a humanoid robot in a residential kitchen wiping soapy water off a granite "
            "countertop with a yellow sponge next to an open stainless-steel dishwasher and ceramic plates."
        ),
        tactile_taxonomy_tags=["surface-wiping", "wet-low-mu", "fragile-ceramic", "articulated-appliance"],
        skill_hint_text="Maintain steady 4-8 kPa normal wiping pressure while sweeping sponge smoothly across soapy film.",
    )


def generate_robotic_surgery_scene(seed: int = 44) -> SceneTaskIR:
    """Procedural robotic surgical operating suite: bimanual humanoid holding needle driver + bipolar
    forceps through an RCM trocar port above soft hyperelastic biological tissue & suture thread."""
    return SceneTaskIR(
        scene_id=f"robotic_surgery_suturing_{seed:03d}",
        domain_name="robotic_surgery_micro_manipulation",
        description="Bimanual humanoid hands operating precision needle driver and forceps through RCM port to suture soft tissue phantom without exceeding Von Mises vessel tear limit.",
        robot=RobotEmbodimentIR(
            embodiment_type="humanoid_surgical",
            base_position=(-0.48, 0.0, 0.0),
            enable_locomotion=False,
            enable_bimanual=True,
            attached_tools={"right_hand": "needle_driver", "left_hand": "bipolar_forceps"},
            rcm_port_world=(0.22, 0.0, 1.02),
        ),
        objects=[
            SceneObjectIR(
                object_id="soft_tissue_phantom",
                category="biological_soft_tissue",
                asset_uri="simready://medical/vascular_tissue_phantom.usd",
                shape="box",
                extents=(0.14, 0.14, 0.035),
                position=(0.25, 0.0, 0.86),
                material=MaterialPhysicsSpec(
                    kind=PhysicsMaterialKind.SOFT_FEM_TISSUE,
                    mass_kg=0.32,
                    mu_static=0.22,
                    mu_dynamic=0.16,
                    youngs_modulus_pa=2.2e4,
                    poisson_ratio=0.46,
                    damping_alpha=0.45,
                    fragility_ceiling_pa=14000.0,
                    tear_stress_pa=1.5e4,
                    hydroelastic_modulus_pa=2.2e4,
                ),
                is_static=True,
                semantic_state={"room": "operating_suite", "is_sutured": False, "vessel_intact": True},
            ),
            SceneObjectIR(
                object_id="surgical_suture_thread",
                category="suture_filament",
                asset_uri="procedural://medical/nylon_suture_3_0.usd",
                shape="sheet",
                extents=(0.12, 0.004, 0.001),
                position=(0.25, 0.02, 0.885),
                material=MaterialPhysicsSpec(
                    kind=PhysicsMaterialKind.CLOTH_SHELL,
                    mass_kg=0.002,
                    mu_static=0.30,
                    youngs_modulus_pa=1.5e6,
                    fragility_ceiling_pa=12000.0,
                    tear_stress_pa=2.5e5,
                ),
                semantic_state={"room": "operating_suite", "is_knotted": False},
            ),
            SceneObjectIR(
                object_id="irrigation_fluid_film",
                category="surgical_irrigation_film",
                asset_uri="procedural://medical/saline_film.usd",
                shape="sheet",
                extents=(0.14, 0.14, 0.001),
                position=(0.25, 0.0, 0.878),
                material=MaterialPhysicsSpec(
                    kind=PhysicsMaterialKind.FLUID_FILM,
                    mass_kg=0.005,
                    mu_static=0.15,
                    viscosity_pa_s=0.003,
                ),
                is_static=True,
                semantic_state={"room": "operating_suite", "field_clear": False},
            ),
        ],
        verifier=VerifierSpecIR(
            task_family="surgical_tissue_suturing",
            target_object_id="soft_tissue_phantom",
            goal_position=(0.25, 0.0, 0.86),
            fragility_ceiling_pa=14000.0,
            max_von_mises_stress_pa=1.5e4,
            max_rcm_deviation_m=0.0005,
            max_slip_speed_mps=0.005,
            control_hz=100.0,
            sim_hz=500.0,
            episode_horizon_steps=80,
        ),
        domain_randomization=DomainRandomizationIR(mass_scale=(0.9, 1.1), mu_scale=(0.7, 1.3), stiffness_scale=(0.6, 1.5)),
        cosmos_prompt=(
            "Egocentric surgical POV of precision metallic needle driver and bipolar forceps held by humanoid "
            "dexterous hands suturing a moist pink silicone vascular tissue phantom under bright shadowless OR LEDs."
        ),
        tactile_taxonomy_tags=["surgical-micro-force", "rcm-constrained", "hyperelastic-tissue", "bimanual-suture"],
        skill_hint_text="Keep shaft aligned through RCM trocar within 0.5 mm and cap distal tip force below 1.2 N to avoid tissue Von Mises rupture.",
    )


PROCEDURAL_SCENE_GENERATORS = {
    "living_room_garbage": generate_living_room_garbage_scene,
    "kitchen_dishwasher": generate_kitchen_dishwasher_scene,
    "robotic_surgery": generate_robotic_surgery_scene,
}

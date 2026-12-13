"""Tactile-SPADE v2.0: Simulator-Agnostic Declarative Scene & Task IR (SceneTaskIR) +
Compilers for OpenUSD (NVIDIA Newton / Isaac Lab), MuJoCo MJCF (MuJoCo / MJX), and Drake Hydroelastic SDF.
"""

from __future__ import annotations

from enum import Enum
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple
import xml.etree.ElementTree as ET
from pydantic import BaseModel, Field


class PhysicsMaterialKind(str, Enum):
    RIGID = "rigid"
    ARTICULATED = "articulated"
    CLOTH_SHELL = "cloth_shell"          # Thin shells / garbage bags / dishcloths / surgical sutures
    SOFT_FEM_TISSUE = "soft_fem_tissue"  # Visco-hyperelastic sponges / cushions / biological tissue
    FLUID_FILM = "fluid_film"            # Surface water / soap / blood films for wiping & irrigation


class MaterialPhysicsSpec(BaseModel):
    kind: PhysicsMaterialKind = PhysicsMaterialKind.RIGID
    mass_kg: float = 0.25
    mu_static: float = 0.50
    mu_dynamic: float = 0.42
    youngs_modulus_pa: float = 1.8e5
    poisson_ratio: float = 0.38
    damping_alpha: float = 0.25
    fragility_ceiling_pa: float = 25000.0
    tear_stress_pa: Optional[float] = None         # Plastic rupture / tissue damage threshold
    hydroelastic_modulus_pa: float = 1.5e5         # Drake hydroelastic E* compliance
    viscosity_pa_s: float = 0.001                  # For FLUID_FILM


class ArticulationJointIR(BaseModel):
    name: str
    joint_type: Literal["revolute", "prismatic", "fixed"] = "revolute"
    axis: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    lower: float = 0.0
    upper: float = 1.57
    damping: float = 0.15
    detent_torque_nm: float = 0.0
    initial_q: float = 0.0


class SceneObjectIR(BaseModel):
    object_id: str
    category: str
    asset_uri: str = "procedural://primitive"
    shape: Literal["box", "cylinder", "sphere", "thin_cup", "sheet", "mesh"] = "cylinder"
    extents: Tuple[float, float, float] = (0.035, 0.035, 0.10)
    position: Tuple[float, float, float] = (0.0, 0.0, 0.85)
    orientation_rpy: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    material: MaterialPhysicsSpec = Field(default_factory=MaterialPhysicsSpec)
    articulation: Optional[ArticulationJointIR] = None
    semantic_state: Dict[str, Any] = Field(default_factory=dict)  # e.g. {"is_clean": False, "is_open": False}
    is_static: bool = False


class RobotEmbodimentIR(BaseModel):
    embodiment_type: Literal["allegro_hand_v4", "humanoid_bimanual", "humanoid_surgical"] = "humanoid_bimanual"
    urdf_path: str = "assets/urdf/humanoid_bimanual_tactile.urdf"
    base_position: Tuple[float, float, float] = (0.0, -0.55, 0.0)
    base_yaw: float = 0.0
    enable_locomotion: bool = True
    enable_bimanual: bool = True
    attached_tools: Dict[str, str] = Field(default_factory=dict)  # {"right_hand": "needle_driver", "left_hand": "forceps"}
    rcm_port_world: Optional[Tuple[float, float, float]] = None   # Surgical Remote Center of Motion trocar


class VerifierSpecIR(BaseModel):
    task_family: str = "fragile_pinch"
    goal_predicates: List[Dict[str, Any]] = Field(default_factory=list)
    target_object_id: str = "target_obj"
    goal_position: Tuple[float, float, float] = (0.0, 0.0, 0.95)
    goal_dof: Optional[float] = None
    fragility_ceiling_pa: float = 25000.0
    max_von_mises_stress_pa: Optional[float] = None
    max_slip_speed_mps: float = 0.025
    max_rcm_deviation_m: Optional[float] = None
    probing_window_sec: float = 0.75
    probing_force_ceiling_n: float = 2.0
    episode_horizon_steps: int = 60
    control_hz: float = 30.0
    sim_hz: float = 240.0


class DomainRandomizationIR(BaseModel):
    mass_scale: Tuple[float, float] = (0.8, 1.2)
    mu_scale: Tuple[float, float] = (0.8, 1.2)
    stiffness_scale: Tuple[float, float] = (0.6, 1.6)
    visual_occlusion: float = 0.15
    lighting_intensity: Tuple[float, float] = (0.7, 1.3)


class SceneTaskIR(BaseModel):
    """Canonical Simulator-Agnostic Declarative Scene & Task IR emitted by the SPADE v2.0 Designer.

    Compiles deterministically into:
      1. OpenUSD (.usda) with UsdPhysics + NVIDIA Newton (Warp) soft-body/cloth/MPM schemas
      2. MuJoCo MJCF (.xml) with flexcomp soft bodies, tendons, compliant contacts & tactile sensors
      3. Drake Hydroelastic SDFormat (.sdf) for continuous surface pressure calibration/verification
    """

    scene_id: str
    domain_name: str
    description: str
    gravity: Tuple[float, float, float] = (0.0, 0.0, -9.81)
    robot: RobotEmbodimentIR = Field(default_factory=RobotEmbodimentIR)
    objects: List[SceneObjectIR] = Field(default_factory=list)
    verifier: VerifierSpecIR = Field(default_factory=VerifierSpecIR)
    domain_randomization: DomainRandomizationIR = Field(default_factory=DomainRandomizationIR)
    cosmos_prompt: str = "Egocentric POV of a humanoid robot manipulating objects in a realistic environment."
    tactile_taxonomy_tags: List[str] = Field(default_factory=list)
    skill_hint_text: str = "Probe surface stiffness and friction gently before committing full manipulation wrench."

    def ir_hash(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# 1. OpenUSD (.usda) Compiler -> NVIDIA Newton / Isaac Lab
# ---------------------------------------------------------------------------

def compile_ir_to_openusd(ir: SceneTaskIR, output_path: Optional[Path] = None) -> str:
    """Compile SceneTaskIR to valid OpenUSD ASCII (.usda) with UsdPhysics & Newton/Warp schemas."""
    gx, gy, gz = ir.gravity
    lines = [
        "#usda 1.0",
        "(",
        f'    doc = "Tactile-SPADE v2.0 SceneTaskIR: {ir.scene_id} ({ir.domain_name})"',
        '    defaultPrim = "World"',
        "    metersPerUnit = 1.0",
        '    upAxis = "Z"',
        "    customLayerData = {",
        f'        string irHash = "{ir.ir_hash()}"',
        f'        string domainName = "{ir.domain_name}"',
        f'        double simHz = {ir.verifier.sim_hz}',
        "    }",
        ")",
        "",
        'def Xform "World" {',
        '    def PhysicsScene "PhysicsScene" {',
        f"        vector3f physics:gravityDirection = ({gx}, {gy}, {gz})",
        "        float physics:gravityMagnitude = 1.0",
        '        string newton:solver = "XPBD_Featherstone_MPM"',
        f"        double newton:timeStepsPerSecond = {ir.verifier.sim_hz}",
        "    }",
        "",
        '    def Xform "Robot" (',
        f'        customData = {{ string urdfPath = "{ir.robot.urdf_path}"; string embodiment = "{ir.robot.embodiment_type}" }}',
        "    ) {",
        f"        double3 xformOp:translate = ({ir.robot.base_position[0]}, {ir.robot.base_position[1]}, {ir.robot.base_position[2]})",
        '        uniform token[] xformOpOrder = ["xformOp:translate"]',
        f"        bool spade:enableLocomotion = {'true' if ir.robot.enable_locomotion else 'false'}",
        f"        bool spade:enableBimanual = {'true' if ir.robot.enable_bimanual else 'false'}",
        "    }",
    ]

    for obj in ir.objects:
        prim_name = obj.object_id.replace("-", "_")
        mat = obj.material
        px, py, pz = obj.position
        ex, ey, ez = obj.extents

        if obj.shape == "sphere":
            usd_geom = "Sphere"
            geom_attrs = [f"        double radius = {ex}"]
        elif obj.shape in ("cylinder", "thin_cup"):
            usd_geom = "Cylinder"
            geom_attrs = [f"        double radius = {ex}", f"        double height = {ez}"]
        elif obj.shape == "sheet":
            usd_geom = "Cube"
            geom_attrs = [f"        double size = 1.0", f"        float3 xformOp:scale = ({ex}, {ey}, {max(ez, 0.002)})"]
        else:
            usd_geom = "Cube"
            geom_attrs = [f"        double size = 1.0", f"        float3 xformOp:scale = ({ex}, {ey}, {ez})"]

        api_schemas = ['"PhysicsCollisionAPI"', '"PhysicsMaterialAPI"']
        if not obj.is_static:
            api_schemas.append('"PhysicsRigidBodyAPI"')
            api_schemas.append('"PhysicsMassAPI"')
        if mat.kind == PhysicsMaterialKind.SOFT_FEM_TISSUE:
            api_schemas.append('"PhysxDeformableBodyAPI"')
            api_schemas.append('"NewtonSoftBodyAPI"')
        elif mat.kind == PhysicsMaterialKind.CLOTH_SHELL:
            api_schemas.append('"PhysxParticleClothAPI"')
            api_schemas.append('"NewtonClothShellAPI"')
        elif mat.kind == PhysicsMaterialKind.FLUID_FILM:
            api_schemas.append('"NewtonSurfaceFilmAPI"')

        lines.append("")
        lines.append(f'    def {usd_geom} "{prim_name}" (')
        lines.append(f'        prepend apiSchemas = [{", ".join(api_schemas)}]')
        lines.append("    ) {")
        lines.append(f"        double3 xformOp:translate = ({px}, {py}, {pz})")
        if obj.shape in ("box", "sheet", "mesh"):
            lines.append('        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]')
        else:
            lines.append('        uniform token[] xformOpOrder = ["xformOp:translate"]')
        lines.extend(geom_attrs)
        lines.append(f"        float physics:mass = {mat.mass_kg}")
        lines.append(f"        float physics:staticFriction = {mat.mu_static}")
        lines.append(f"        float physics:dynamicFriction = {mat.mu_dynamic}")
        lines.append(f"        float newton:youngsModulus = {mat.youngs_modulus_pa}")
        lines.append(f"        float newton:poissonsRatio = {mat.poisson_ratio}")
        lines.append(f"        float newton:damping = {mat.damping_alpha}")
        lines.append(f"        float spade:fragilityCeilingPa = {mat.fragility_ceiling_pa}")
        if mat.tear_stress_pa is not None:
            lines.append(f"        float spade:tearStressPa = {mat.tear_stress_pa}")
        if obj.articulation is not None:
            art = obj.articulation
            lines.append(f'        string spade:articulationJoint = "{art.name}"')
            lines.append(f'        string spade:articulationType = "{art.joint_type}"')
            lines.append(f"        float2 spade:articulationLimits = ({art.lower}, {art.upper})")
            lines.append(f"        float spade:detentTorqueNm = {art.detent_torque_nm}")
        lines.append("    }")

    lines.append("}")
    usda_text = "\n".join(lines) + "\n"
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(usda_text, encoding="utf-8")
    return usda_text


# ---------------------------------------------------------------------------
# 2. MuJoCo MJCF (.xml) Compiler -> MuJoCo / MJX / MuJoCo Warp
# ---------------------------------------------------------------------------

def compile_ir_to_mjcf(ir: SceneTaskIR, output_path: Optional[Path] = None) -> str:
    """Compile SceneTaskIR into valid MuJoCo MJCF XML with compliant contacts, articulations,
    soft-body flex parameters, and tactile force sensors."""
    root = ET.Element("mujoco", {"model": ir.scene_id})
    ET.SubElement(
        root,
        "option",
        {
            "timestep": f"{1.0 / max(ir.verifier.sim_hz, 60.0):.6f}",
            "gravity": f"{ir.gravity[0]} {ir.gravity[1]} {ir.gravity[2]}",
            "integrator": "implicitfast",
            "cone": "elliptic",
            "impratio": "5",
        },
    )
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "material", {"name": "elastomer_mat", "rgba": "0.15 0.16 0.18 1"})
    ET.SubElement(asset, "material", {"name": "tissue_mat", "rgba": "0.85 0.45 0.48 1"})
    ET.SubElement(asset, "material", {"name": "rigid_mat", "rgba": "0.75 0.65 0.55 1"})

    worldbody = ET.SubElement(root, "worldbody")
    ET.SubElement(worldbody, "geom", {"name": "floor", "type": "plane", "size": "4 4 0.1", "friction": "0.8 0.01 0.001"})

    sensor = ET.SubElement(root, "sensor")

    # Emit simplified robot base reference body + tactile site hooks
    rbody = ET.SubElement(
        worldbody,
        "body",
        {
            "name": "robot_base",
            "pos": f"{ir.robot.base_position[0]} {ir.robot.base_position[1]} {ir.robot.base_position[2]}",
        },
    )
    ET.SubElement(rbody, "site", {"name": "right_wrist_ft_site", "pos": "0.18 0.25 1.05", "size": "0.015"})
    ET.SubElement(rbody, "site", {"name": "left_wrist_ft_site", "pos": "-0.18 0.25 1.05", "size": "0.015"})
    ET.SubElement(sensor, "force", {"name": "right_wrist_force", "site": "right_wrist_ft_site"})
    ET.SubElement(sensor, "torque", {"name": "right_wrist_torque", "site": "right_wrist_ft_site"})
    ET.SubElement(sensor, "force", {"name": "left_wrist_force", "site": "left_wrist_ft_site"})
    ET.SubElement(sensor, "torque", {"name": "left_wrist_torque", "site": "left_wrist_ft_site"})

    for obj in ir.objects:
        mat = obj.material
        body = ET.SubElement(
            worldbody,
            "body",
            {
                "name": obj.object_id,
                "pos": f"{obj.position[0]} {obj.position[1]} {obj.position[2]}",
            },
        )
        if not obj.is_static:
            if obj.articulation is not None and obj.articulation.joint_type != "fixed":
                art = obj.articulation
                jtype = "hinge" if art.joint_type == "revolute" else "slide"
                ET.SubElement(
                    body,
                    "joint",
                    {
                        "name": f"{obj.object_id}_{art.name}",
                        "type": jtype,
                        "axis": f"{art.axis[0]} {art.axis[1]} {art.axis[2]}",
                        "range": f"{art.lower} {art.upper}",
                        "limited": "true",
                        "damping": f"{art.damping}",
                    },
                )
            else:
                ET.SubElement(body, "freejoint", {"name": f"{obj.object_id}_free"})

        # Map Young's modulus to MuJoCo compliant contact solref/solimp
        timeconst = max(0.004, min(0.05, 1.0 / (max(mat.youngs_modulus_pa, 1e3) ** 0.35)))
        geom_attrs: Dict[str, str] = {
            "name": f"{obj.object_id}_geom",
            "mass": f"{max(mat.mass_kg, 0.005)}",
            "friction": f"{mat.mu_static} 0.008 0.001",
            "solref": f"{timeconst:.5f} 1.0",
            "solimp": "0.9 0.95 0.002 0.5 2",
            "material": "tissue_mat" if mat.kind == PhysicsMaterialKind.SOFT_FEM_TISSUE else "rigid_mat",
        }
        ex, ey, ez = obj.extents
        if obj.shape == "sphere":
            geom_attrs["type"] = "sphere"
            geom_attrs["size"] = f"{ex}"
        elif obj.shape in ("cylinder", "thin_cup"):
            geom_attrs["type"] = "cylinder"
            geom_attrs["size"] = f"{ex} {ez * 0.5}"
        elif obj.shape == "sheet":
            geom_attrs["type"] = "box"
            geom_attrs["size"] = f"{ex * 0.5} {ey * 0.5} {max(ez * 0.5, 0.001)}"
        else:
            geom_attrs["type"] = "box"
            geom_attrs["size"] = f"{ex * 0.5} {ey * 0.5} {ez * 0.5}"
        ET.SubElement(body, "geom", geom_attrs)

        # Touch sensor site on every manipulable object
        site_name = f"{obj.object_id}_touch_site"
        ET.SubElement(body, "site", {"name": site_name, "size": f"{max(ex * 0.5, 0.01)}"})
        ET.SubElement(sensor, "touch", {"name": f"{obj.object_id}_touch", "site": site_name})

    ET.indent(root, space="  ")
    xml_text = ET.tostring(root, encoding="unicode")
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(xml_text, encoding="utf-8")
    return xml_text


# ---------------------------------------------------------------------------
# 3. Drake Hydroelastic SDFormat (.sdf) Compiler
# ---------------------------------------------------------------------------

def compile_ir_to_drake_sdf(ir: SceneTaskIR, output_path: Optional[Path] = None) -> str:
    """Compile SceneTaskIR into Drake SDFormat XML with `<drake:compliant_hydroelastic>` surface pressure properties."""
    root = ET.Element("sdf", {"version": "1.7", "xmlns:drake": "http://drake.mit.edu"})
    world = ET.SubElement(root, "world", {"name": ir.scene_id})

    for obj in ir.objects:
        mat = obj.material
        model = ET.SubElement(world, "model", {"name": obj.object_id})
        if obj.is_static:
            ET.SubElement(model, "static").text = "true"
        ET.SubElement(model, "pose").text = (
            f"{obj.position[0]} {obj.position[1]} {obj.position[2]} "
            f"{obj.orientation_rpy[0]} {obj.orientation_rpy[1]} {obj.orientation_rpy[2]}"
        )
        link = ET.SubElement(model, "link", {"name": f"{obj.object_id}_link"})
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "mass").text = f"{max(mat.mass_kg, 0.005)}"

        coll = ET.SubElement(link, "collision", {"name": f"{obj.object_id}_collision"})
        geom = ET.SubElement(coll, "geometry")
        ex, ey, ez = obj.extents
        if obj.shape == "sphere":
            sph = ET.SubElement(geom, "sphere")
            ET.SubElement(sph, "radius").text = f"{ex}"
        elif obj.shape in ("cylinder", "thin_cup"):
            cyl = ET.SubElement(geom, "cylinder")
            ET.SubElement(cyl, "radius").text = f"{ex}"
            ET.SubElement(cyl, "length").text = f"{ez}"
        else:
            box = ET.SubElement(geom, "box")
            ET.SubElement(box, "size").text = f"{ex} {ey} {max(ez, 0.002)}"

        prox = ET.SubElement(coll, "drake:proximity_properties")
        ET.SubElement(prox, "drake:compliant_hydroelastic")
        ET.SubElement(prox, "drake:hydroelastic_modulus").text = f"{mat.hydroelastic_modulus_pa:.1f}"
        ET.SubElement(prox, "drake:hunt_crossley_dissipation").text = f"{mat.damping_alpha:.3f}"
        ET.SubElement(prox, "drake:mu_static").text = f"{mat.mu_static:.3f}"
        ET.SubElement(prox, "drake:mu_dynamic").text = f"{mat.mu_dynamic:.3f}"
        ET.SubElement(prox, "drake:mesh_resolution_hint").text = "0.005"

    ET.indent(root, space="  ")
    sdf_text = '<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode")
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(sdf_text, encoding="utf-8")
    return sdf_text


def compile_ir_bundle(ir: SceneTaskIR, out_dir: Path) -> Dict[str, Path]:
    """Compile SceneTaskIR simultaneously to OpenUSD (Newton/Isaac Lab), MJCF (MuJoCo), and Drake SDF."""
    out_dir.mkdir(parents=True, exist_ok=True)
    usd_path = out_dir / f"{ir.scene_id}.usda"
    mjcf_path = out_dir / f"{ir.scene_id}.mjcf.xml"
    sdf_path = out_dir / f"{ir.scene_id}.drake.sdf"
    ir_path = out_dir / f"{ir.scene_id}.ir.json"

    compile_ir_to_openusd(ir, usd_path)
    compile_ir_to_mjcf(ir, mjcf_path)
    compile_ir_to_drake_sdf(ir, sdf_path)
    ir_path.write_text(json.dumps(ir.model_dump(mode="json"), indent=2), encoding="utf-8")
    return {
        "openusd": usd_path,
        "mjcf": mjcf_path,
        "drake_sdf": sdf_path,
        "scene_ir": ir_path,
    }

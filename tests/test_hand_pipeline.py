"""File-backed regression of the optional registered-hand pipeline."""

from dataclasses import replace
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch

pytest.importorskip("mujoco")
pytest.importorskip("diffusers")
pytest.importorskip("accelerate")
from tactile_spade.hand.commands import chunk
from tactile_spade.hand.corpus import Session, targets
from tactile_spade.hand.cosmos import Adapter, World
from tactile_spade.hand.fixture import example
from tactile_spade.hand.learning import optimize, trainer
from tactile_spade.hand.native import Scene, SUB, replay, judge
from tactile_spade.hand.recording import hand_model, dense_prior, register


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    if not (shutil.which("ffprobe") and shutil.which("ffmpeg")):
        pytest.skip("FFmpeg required")
    root = tmp_path_factory.mktemp("hand")
    # Visible pressure on a single instrumented link. No private URDF required.
    path = root/"slide.urdf"
    path.write_text("""<robot name="test">
        <link name="base"/>
        <link name="finger">
          <inertial><mass value=".08"/><inertia ixx=".0001" iyy=".0001" izz=".0001"/></inertial>
          <collision><geometry><sphere radius=".012"/></geometry></collision>
        </link>
        <joint name="drive" type="prismatic">
          <parent link="base"/><child link="finger"/><axis xyz="1 0 0"/>
          <origin xyz="0 0 .22"/><limit lower="-.01" upper=".04" effort="60" velocity="1"/>
        </joint>
        <tactile_pads grid_h="8" grid_w="8">
          <pad id="0" name="index_tip_pad" link="finger" region="distal_index"
             origin=".012 0 0" normal="1 0 0" size=".018 .018"/>
        </tactile_pads></robot>""")
    hand = hand_model(path)
    example(hand, root/"raw")
    video = root/"raw/ego.mkv"
    mocap = root/"raw/markers.npz"
    return Session.prepare(root/"s", video, mocap, path, fixture=True), video, mocap


def test_time_pose_and_contact_registration(inputs, tmp_path):
    session, video, mocap = inputs
    cap = session.capture
    assert cap.q_ref.shape == (25, 1)
    assert cap.error_m.max() < 1e-5
    assert np.all(cap.frame_pts_s-cap.frame_pts_s[0] <= cap.time_s+1e-8)
    assert np.ptp(cap.rgb[:, :, :, 0].astype(float), axis=0).sum() > 0
    with np.load(mocap) as data:
        bad = dict(data)
    bad["time_s"][10] = bad["time_s"][9]
    np.savez(tmp_path/"bad.npz", **bad)
    with pytest.raises(ValueError):
        register(session.robot, video, tmp_path/"bad.npz")


def test_dense_human_prior():
    fields = dict(vertex_to_marker=np.array([0, 1]), vertex_uv=np.array([[0, 0], [1, 1]]),
                  uv_rel=np.array([[[.8, 0], [0, .5]]]), vertex_contact=np.array([[1., .5]]),
                  vertex_force_rel=np.array([[[0., .2, 0], [0., .5, 0]]]))
    np.testing.assert_allclose(dense_prior(fields, (1, 2)), [[.5, .25]])
    with pytest.raises(ValueError):
        dense_prior(dict(fields, load_rel=np.ones((1, 2))), (1, 2))


def test_native_invariants_and_interventions(inputs):
    s, _, _ = inputs
    scene, data = s.read("press")
    trace, _ = replay(s.robot, s.capture, scene, data["action"])
    assert trace["q"].shape == (24*SUB+1, 2)
    assert judge(trace, scene)["success"]
    assert not judge(trace, Scene("release"))["success"]
    assert np.max(abs(trace["closure"])) < 1e-6
    assert trace["pressure_pa"].max() > 0
    np.testing.assert_allclose(data["vertex_force"].sum(1), data["wrench"][:, :3], atol=1e-6)
    released, _ = replay(s.robot, s.capture, Scene("release"), chunk(s, 12, 2))
    np.testing.assert_array_equal(released["q"][:12*SUB+1], trace["q"][:12*SUB+1])
    assert released["q"][-1, -1] < trace["q"][-1, -1]
    empty, _ = replay(s.robot, s.capture, scene, np.zeros_like(data["action"]))
    assert not targets(s.robot, s.capture, empty)["pressure"].any()
    with pytest.raises(ValueError):
        replay(s.robot, s.capture, scene, data["action"]+1)


def test_flow_no_future_leakage_and_reload(inputs, tmp_path):
    s, _, _ = inputs
    scene, data = s.read("turn")
    net = World(s.robot, "tiny")
    result = optimize(net, trainer(net), s.capture, scene, data, 8, 2)
    assert np.isfinite(result["loss"]) and result["gradient_norm"] > 0
    base = net.prepare(s.capture, scene, data, 8, 2)
    future = {k: x.copy() for k, x in data.items()}
    for key, x in future.items():
        if key != "action":
            x[8:] = 1e5
    rgb = s.capture.rgb.copy()
    rgb[9:] = 0
    other = net.prepare(replace(s.capture, rgb=rgb), scene, future, 8, 2)
    for x, y in zip(base, other):
        torch.testing.assert_close(x, y)
    net.save(tmp_path/"tiny.pt")
    restored = World(s.robot, "tiny")
    restored.restore(tmp_path/"tiny.pt")
    sample = restored.sample(restored.prepare(s.capture, scene, data, 8, 2), 2, 2)
    np.testing.assert_array_equal(sample["q"], net.sample(base, 2, 2)["q"])
    np.testing.assert_allclose(sample["graph_n"].sum(-1),
                               sample["pressure"]*s.robot.taxels.areas, atol=1e-6)
    assert np.all(sample["peak"] >= sample["pressure"])


@pytest.mark.parametrize("feedback", [False, True])
def test_local_cosmos_adapter_gradients(inputs, tmp_path, feedback):
    from diffusers import CosmosTransformer3DModel, AutoencoderKLWan
    s, _, _ = inputs
    transformer = CosmosTransformer3DModel(in_channels=17, out_channels=16,
        num_attention_heads=2, attention_head_dim=32, num_layers=1, mlp_ratio=2,
        text_embed_dim=64, adaln_lora_dim=16, max_size=(64, 48, 48),
        concat_padding_mask=True, extra_pos_embed_type=None)
    transformer.save_pretrained(tmp_path/"transformer")
    AutoencoderKLWan(base_dim=8, dim_mult=[1, 2, 2, 2], num_res_blocks=1).save_pretrained(tmp_path/"vae")
    (tmp_path/"scheduler").mkdir()
    (tmp_path/"scheduler/scheduler_config.json").write_text('{"sigma_data": 1.0}')
    world = World(s.robot, tmp_path)
    if feedback:
        world.enable_feedback()
    scene, data = s.read("press")
    history = world.prepare(s.capture, scene, data, 4, 2)
    world.loss(history, data, 4, 2).backward()
    query = world.core.transformer_blocks[0].attn1.to_q
    assert isinstance(query, Adapter) and query.up.weight.grad.norm() > 0
    assert query.base.weight.grad is None
    if feedback:
        assert world.sense.weight_ih_l0.grad.norm() > 0
    assert not any(p.grad is not None for p in world.vae.parameters())


def test_allegro_optional():
    path = Path("assets/urdf/allegro_hand_v4_tactile.urdf")
    if not path.exists():
        pytest.skip("optional user-supplied Allegro model")
    robot = hand_model(path)
    assert robot.num_dof == 22 and robot.taxels.num_taxels == 1024


def test_branch_swap_and_resume(inputs, tmp_path):
    from tactile_spade.hand.learning import curriculum, train
    session, _, _ = inputs
    train([session.root], tmp_path/"fit", "tiny", "cpu", 1, 4, 12)
    world = World(session.robot, "tiny")
    world.restore(tmp_path/"fit/world.pt")
    first = curriculum(session, world, tmp_path/"first", 1, 7, 1)
    second = curriculum(session, world, tmp_path/"second", 1, 7, 1, tmp_path/"first")
    assert first["development"][-1] == second["development"][0]
    assert not second["promoted"]
    invalid = tmp_path/"swapped"
    shutil.copytree(session.root, invalid)
    for ext in ("npz", "json"):
        shutil.copyfile(invalid/f"press-2.{ext}", invalid/f"press.{ext}")
    with pytest.raises(ValueError, match="branch mismatch"):
        Session(invalid).read("press")

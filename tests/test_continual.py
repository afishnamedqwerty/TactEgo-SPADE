"""Native, offline, CPU-only integration regressions. Install the continual extra."""

from dataclasses import replace
import json

import numpy as np
import pytest
import torch

pytest.importorskip("mujoco")
from contact_task_designer import Scene, proposals
from tactile_spade.continual.evaluation import evaluate
from tactile_spade.continual.fixture import HORIZON, ROBOT, STEPS, Task, approach, execute
from tactile_spade.continual.models import Forecast, command, context, frames, history, tensor
from tactile_spade.continual.run import PARENT, run, validate_prior
from tactile_spade.continual.transfer import retarget
from tactile_spade.contracts import HumanTactileEpisode
from tactile_spade.stage1.geometry_recovery import MANOCanonicalModel


def test_compiler_and_bounds():
    task = Task(PARENT, 7)
    assert task.key == Task(PARENT, 7).key != Task(PARENT, 8).key
    with pytest.raises(ValueError):
        replace(task, goal="teleport")
    with pytest.raises(ValueError):
        replace(task, scene=Scene(.12, .5, .015))
    for x in [np.nan, -.1, 2.01]:
        with pytest.raises(ValueError):
            execute(task, command(x))


def test_support_withdrawal_and_balance():
    task = Task(PARENT, 7)
    trace = execute(task, command(1.6))
    verdict = evaluate(task, trace)
    assert verdict.success and verdict.max_force_residual_n < 1e-6
    assert verdict.max_moment_residual_nm < 1e-6
    assert verdict.max_raster_moment_error_nm < 1e-6
    np.testing.assert_allclose(trace["hand_wrench"][-1], [0, 0, .12*9.81, 0, 0, 0], atol=1e-6)
    np.testing.assert_allclose(trace["pressure_pa"][-1] @ ROBOT.taxels.areas, 3.2, atol=1e-5)
    np.testing.assert_allclose(trace["vertex_force_n"][:, :8].sum(1), trace["hand_wrench"][:, :3], atol=1e-6)
    empty = execute(task, np.zeros((HORIZON, 2)))
    assert not evaluate(task, empty).success
    assert not empty["hand_wrench"].any() and not empty["pressure_pa"].any()
    assert empty["state"][-1, 4] < -.05
    assert evaluate(task, execute(task, command(1.8))).event == "mean_overload"


def test_tampering_rejected():
    task = Task(PARENT, 7)
    trace = execute(task, command(1.6))
    for key in ["pressure_pa", "hand_wrench", "support_wrench", "shaft_nm", "time_s", "state", "contact_graph_n", "edges"]:
        modified = trace[key].copy()
        modified[-1] += 1
        with pytest.raises(ValueError):
            evaluate(task, dict(trace, **{key: modified}))


def test_matched_intervention_and_causality():
    task = Task(Scene(**next(proposals(.9))["scene"]), 7)
    prefix = approach(task)
    prefix["rgb"] = frames(prefix, task)
    obs = history(prefix)
    for i, level in enumerate([1.25, 1.6]):
        trace = execute(task, command(level))
        assert evaluate(task, trace).success == bool(i)
        trace["rgb"] = frames(trace, task)
        assert torch.equal(obs, history(trace))
    net = Forecast()
    u = tensor(np.stack([command(1.25), command(1.25)])[:, 1:])
    u[1, -1] *= .85
    pred = net.decode(net(obs.expand(2, -1, -1), u, context(task).expand(2, -1)))
    assert pred["vertex_force_n"].shape == (2, (HORIZON-1)*STEPS, 16, 3)
    assert pred["hand_wrench"].shape[-1] == 6
    torch.testing.assert_close(pred["contact_graph_n"].sum(-1),
                               pred["pressure_pa"] * net.area)
    a, b = pred["hand_wrench"]
    torch.testing.assert_close(a[:-STEPS], b[:-STEPS])
    assert not torch.allclose(a[-1], b[-1])


def test_registered_contact_ik_and_missing_hand():
    template = MANOCanonicalModel()
    z = np.zeros
    obj = np.array([[-.03, 0, 0], [.03, 0, 0]])
    verts = np.ones((2, 2, 778, 3))
    for i in range(2):
        verts[0, 1, template.vertex_region_ids == i] = obj[i]
    poses = np.stack([np.eye(4)]*2)
    ep = HumanTactileEpisode("fixture", 30., 2, np.eye(3), poses,
        np.array([[False, True], [False, False]]), z((2, 2, 48)), z((2, 10)),
        z((2, 2, 3)), verts, "block", False, None, poses, np.stack([obj]*2),
        np.ones((2, 2, 128, 128)), np.ones((2, 2, 778)), z(verts.shape),
        np.ones((2, 2, 778)), np.ones((2, 2)), z((2, 2, 3)), np.ones(2))
    ref = retarget(ep, ROBOT, poses, z(2))
    np.testing.assert_array_equal(ref.object_vertex, [[0, 1], [-1, -1]])
    np.testing.assert_allclose(ref.q_ref, .0005, atol=3e-6)
    assert not ref.importance[1].any()
    np.testing.assert_array_equal(validate_prior(ref), [True, False])
    with pytest.raises(ValueError):
        validate_prior(replace(ref, pad_error_m=ref.pad_error_m+.01))
    # Change the camera origin without changing the material contacts.
    moved = poses.copy()
    moved[:, 0, 3] += 1.
    ep2 = replace(ep, object_T_cam=moved, hand_verts_cam=verts+[1, 0, 0],
                  object_verts_cam=ep.object_verts_cam+[1, 0, 0])
    ref2 = retarget(ep2, ROBOT, poses, z(2))
    np.testing.assert_allclose(ref2.q_ref, ref.q_ref)


def test_offline_loop(tmp_path):
    root = tmp_path/"trial"
    result = run(root, rounds=1, pairs=1)
    archive = [json.loads(line) for line in (root/"archive.jsonl").read_text().splitlines()]
    assert not result["promotion"]
    assert (root/"snapshot-1.pt").exists() and len(json.loads((root/"audit.json").read_text())) == 6
    pairs = [r for r in archive if r["role"] in ("hint", "blind")]
    assert len(pairs) == 4
    for a, b in zip(pairs[::2], pairs[1::2]):
        assert a["scenario"] == b["scenario"] and a["draw"] == b["draw"]
    for row in archive:
        if "development" in row["role"] or row["role"] == "audit":
            assert not row["eligible_for_forecast"]

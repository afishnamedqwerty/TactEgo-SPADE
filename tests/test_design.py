"""Integration tests of the hybrid hand learner. No local Allegro dependency."""

from dataclasses import replace
import json
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch

pytest.importorskip("mujoco")
pytest.importorskip("diffusers")
pytest.importorskip("accelerate")

from tactile_spade.hand import fixture
from tactile_spade.hand.agent import Batch, update
from tactile_spade.hand.corpus import Session
from tactile_spade.hand.cosmos import World
from tactile_spade.hand.design import design, examine, learners
from tactile_spade.hand.native import SUB, Scene, replay
from tactile_spade.hand.programs import Episode, Program, Sensor
from tactile_spade.hand.recording import hand_model, sha


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.skip("video tools unavailable")
    path = Path(fixture.__file__).with_name("probe.urdf")
    root = tmp_path_factory.mktemp("paired")
    fixture.example(hand_model(path), root/"demo")
    return Session.prepare(root/"session", root/"demo/ego.mkv", root/"demo/markers.npz",
                           path, fixture=True)


@pytest.mark.parametrize("task", ["press", "turn"])
def test_native_tree_matches_full_replay(session, task):
    program = Program(Scene(task, 38., .001, .6), True, .21)
    e = Episode(session, program)
    snapshot = e.probe.state.qpos.copy()
    leaf = e.finish((1, 2))
    assert leaf is e.finish((1, 2))
    e.finish((0, 0))
    np.testing.assert_array_equal(snapshot, e.probe.state.qpos)
    trace = leaf.trace()
    cap = replace(session.capture, q_ref=np.vstack([session.capture.q_ref[0], trace["accepted"]]))
    full, _ = replay(session.robot, cap, program.scene, trace["accepted"], trace["external"])
    for key in full:
        np.testing.assert_array_equal(trace[key], full[key], err_msg=key)
    assert np.count_nonzero(trace["external"]) == 1
    assert e.scores[1, 2]["pulse_shift_mm"] > .1
    preview = e.probe.advance(trace["accepted"][e.start:], trace["external"][e.start:],
                              travel_only=True)
    np.testing.assert_allclose(preview, trace["q"][(e.start+1)*SUB::SUB, -1], atol=1e-12)
    with pytest.raises(ValueError):
        e.probe.advance(trace["accepted"][:1], [np.nan])
    with pytest.raises(ValueError):
        Program(program.scene, False, .4)


def test_tactile_observability_and_no_privilege(session):
    twins = [Episode(session, Program(Scene("press", k, .001), False, 0.)) for k in (26., 46.)]
    b = Batch.build(twins)
    assert b.ceilings() == dict(goal=.5, scene=1., informative=[True, True])
    assert not (b.success[0]*b.success[1]).any()
    assert torch.equal(b.inputs[0][0], b.inputs[0][1])
    actors, opts = learners(session.robot)
    for key, model in actors.items():
        assert np.isfinite(update(model, opts[key], b))
    prob, _ = b.probabilities(actors["goal"])
    torch.testing.assert_close(prob[0], prob[1])
    records = b.paired(actors["touch"], torch.full((2, 2), .5))
    assert all(0 < x <= 1 for x in records["blind"]["likelihood"])
    assert all(g == int(h)-int(v) for g, h, v in zip(
        records["gap"], records["hinted"]["success"], records["blind"]["success"]))
    for e in twins:
        e.sensor = Sensor(disabled=(0,))
    masked = Batch.build(twins)
    assert not masked.informative.any()
    assert torch.equal(b.success, masked.success)
    assert update(actors["touch"], opts["touch"], masked) is None


def test_feedback_causality_and_restore(session, tmp_path):
    torch.manual_seed(8)
    world = World(session.robot, "tiny")
    world.enable_feedback()
    scene, data = session.read("press")
    history = world.prepare(session.capture, scene, data, 12, 5)
    absent = dict(data, touch_valid=np.zeros(24))
    masked = world.prepare(session.capture, scene, absent, 12, 5)
    assert not torch.equal(history[3], masked[3])
    prediction = world.sample(history, 5, 2, 7)
    modified = data["action"].copy()
    modified[15:] = 0
    changed = world.prepare(session.capture, scene, dict(data, action=modified), 12, 5)
    alternative = world.sample(changed, 5, 2, 7)
    for key in prediction:
        np.testing.assert_allclose(prediction[key][:3], alternative[key][:3], atol=1e-6)
    assert not np.array_equal(prediction["q"][3:], alternative["q"][3:])
    world.save(tmp_path/"world.pt")
    other = World(session.robot, "tiny")
    other.restore(tmp_path/"world.pt")
    assert other.version == 3
    np.testing.assert_array_equal(other.sample(other.prepare(session.capture, scene, data, 12, 5),
                                               5, 2, 7)["pressure"], prediction["pressure"])


def test_study_resume_and_separate_evaluation(session, tmp_path):
    torch.manual_seed(41)
    base = World(session.robot, "tiny")
    base.save(tmp_path/"init.pt")

    def run(name, count, resume=None):
        model = World(session.robot, "tiny")
        model.restore(tmp_path/"init.pt")
        return design(session, model, tmp_path/name, count, 9, resume=resume, stiffness=(26., 46.))

    split = tmp_path/"first"
    one = run("first", 1)
    two = run("next", 1, split)
    both = run("both", 2)
    assert two["development"] == both["development"]
    assert two["memory"] == both["memory"]
    assert one["steps_this_run"]+two["steps_this_run"] == both["steps_this_run"]
    assert not two["promoted"]
    for fname in ("world.pt", "design.pt"):
        a, b = (torch.load(tmp_path/d/fname, weights_only=True) for d in ("next", "both"))
        if fname == "world.pt":
            for field in a["params"]:
                torch.testing.assert_close(a["params"][field], b["params"][field])
        else:
            for field in a["events"]:
                torch.testing.assert_close(a["events"][field], b["events"][field])
    row = json.loads((split/"round-0/round.json").read_text())
    assert row["selected"] != row["reference"]
    assert sum(x["probability"] for x in row["candidates"]) == pytest.approx(1)
    for record in row["primary"]:
        assert len(record["outcomes"]) == 6
        for f in record["files"]:
            assert sha(split/"round-0"/f["path"]) == f["sha256"]
    from tactile_spade.hand.export import export
    m = export(session, split, 0, 0, 4, tmp_path/"export")
    assert m["commands"] == 27
    with np.load(tmp_path/"export/trajectory.npz") as clip:
        assert len(clip["q"]) == len(clip["time_s"]) == 27
        np.testing.assert_allclose(clip["observed_pressure"], clip["pressure"])
    (split/"round-0"/m["edges"][0]["path"]).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="changed branch file"):
        export(session, split, 0, 0, 4, tmp_path/"changed")
    digest = sha(split/"design.pt")
    evaluation = examine(session, split, tmp_path/"held")
    assert sha(split/"design.pt") == digest
    assert len(evaluation["outcomes"]["touch"]) == 16
    assert not evaluation["promoted"]
    shutil.copyfile(tmp_path/"init.pt", split/"world.pt")
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        run("mismatch", 1, split)


def test_sensor_response_identification(session, tmp_path):
    from tactile_spade.hand.calibration import calibrate, response
    for i, name in enumerate(("load", "held")):
        x = np.zeros((128, 64))
        x[7:68, 5+i] = 10000
        x[70:94, 9] = 15000-i*1000
        y = response(x, .005, 3)*.76
        np.savez(tmp_path/f"{name}.npz", time_s=np.arange(len(x))/960, reference_pa=x,
                 reading_pa=y, urdf=session.info["urdf"])
    train = tmp_path/"load.npz"
    r = calibrate(session, train, tmp_path/"held.npz", tmp_path/"profile", 5)
    assert r["validation_mae_pa"] < 1e-3 and r["baseline_mae_pa"] > 1
    cfg = json.loads((tmp_path/"profile/sensor.json").read_text())
    assert cfg["gain"] == pytest.approx(.76, abs=1e-5)
    assert cfg["delay_ticks"] == 3 and cfg["tau_s"] == pytest.approx(.005, abs=1e-6)
    with pytest.raises(ValueError):
        calibrate(session, train, train, tmp_path/"bad", 3)

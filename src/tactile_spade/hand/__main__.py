"""Offline hand research pipeline. See HAND_PIPELINE.md for the registration contract."""

import argparse
import json
from pathlib import Path

import torch

from .audit import audit
from .corpus import Session, write
from .cosmos import World
from .fixture import example
from .learning import curriculum, predict, train
from .native import GOALS
from .recording import hand_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    demo = cmds.add_parser("demo")
    prepare = cmds.add_parser("prepare")
    fit = cmds.add_parser("train")
    sample = cmds.add_parser("predict")
    loop = cmds.add_parser("curriculum")
    evaluate = cmds.add_parser("audit")
    adaptive = cmds.add_parser("design", help="Train the paired tactile feedback curriculum")
    trial = cmds.add_parser("study", help="Generate, train and run the paired design study")
    test = cmds.add_parser("evaluate", help="Evaluate frozen feedback policies on separate scenarios")
    calibration = cmds.add_parser("calibrate", help="Fit a pressure channel response and validate separately")
    calibration.add_argument("--session", type=Path, required=True)
    calibration.add_argument("--fit", type=Path, required=True)
    calibration.add_argument("--validation", type=Path, required=True)
    calibration.add_argument("--max-delay", type=int, default=8)
    calibration.add_argument("--out", type=Path, required=True)
    publish = cmds.add_parser("export", help="Verify and export a native branch, optionally render RGB-D")
    publish.add_argument("--session", type=Path, required=True)
    publish.add_argument("--design", type=Path, required=True)
    publish.add_argument("--round", type=int, required=True)
    publish.add_argument("--slot", type=int, choices=(0, 1), required=True)
    publish.add_argument("--path", type=int, choices=range(6), required=True)
    publish.add_argument("--camera", type=Path)
    publish.add_argument("--out", type=Path, required=True)
    fit.add_argument("--feedback", action="store_true", help="Train causal version 3 from initialization")
    trial.add_argument("--urdf", type=Path, default=Path(__file__).with_name("probe.urdf"))
    trial.add_argument("--steps", type=int, default=6)
    trial.add_argument("--base", default="tiny")
    test.add_argument("--session", type=Path, required=True)
    test.add_argument("--checkpoint", type=Path, required=True)
    from .designer import ARMS
    for p in (adaptive, trial, test):
        p.add_argument("--workers", type=int, default=1)
    for p in (adaptive, trial):
        p.add_argument("--arm", choices=ARMS, default="guided")
        p.add_argument("--stiffness", nargs=2, type=float, metavar=("SOFT", "STIFF"))
        p.add_argument("--sensor", type=Path, help="Optional JSON response profile")
        p.add_argument("--rounds", type=int, default=4)
    initial = adaptive.add_mutually_exclusive_group(required=True)
    initial.add_argument("--checkpoint", type=Path)
    initial.add_argument("--resume", type=Path)
    adaptive.add_argument("--session", type=Path, required=True)
    adaptive.add_argument("--base", required=True)
    for p in (adaptive, trial):
        p.add_argument("--seed", type=int, default=7)
        p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    for p in (prepare, demo, fit, sample, loop, evaluate, adaptive, trial, test):
        p.add_argument("--out", required=True, type=Path)
    for p in (prepare, demo):
        p.add_argument("--urdf", required=True, type=Path)
    prepare.add_argument("--video", required=True, type=Path)
    prepare.add_argument("--mocap", required=True, type=Path)
    prepare.add_argument("--frames", type=int, default=300)
    for p in (demo, fit, sample, loop, evaluate):
        p.add_argument("--seed", type=int, default=7)
        p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        if p != demo:
            p.add_argument("--base", required=True, help="local Predict2 directory or explicit tiny")
    fit.add_argument("--session", required=True, nargs="+", type=Path)
    for p in (fit, demo):
        p.add_argument("--steps", type=int, default=6)
    for p in (fit, sample):
        p.add_argument("--horizon", type=int, default=12)
    for p in (sample, loop, evaluate):
        p.add_argument("--session", required=True, type=Path)
        p.add_argument("--sampling-steps", type=int, default=8)
    for p in (loop, demo):
        p.add_argument("--rounds", type=int, default=1)
    resume = loop.add_mutually_exclusive_group(required=True)
    resume.add_argument("--checkpoint", type=Path)
    resume.add_argument("--resume", type=Path)
    sample.add_argument("--checkpoint", required=True, type=Path)
    evaluate.add_argument("--checkpoint", required=True, type=Path)
    sample.add_argument("--task", required=True, choices=GOALS)
    sample.add_argument("--start", type=int, default=4)
    sample.add_argument("--actions", type=Path)
    a = parser.parse_args()
    out = a.out
    if a.command in ("design", "study"):
        from .design import design
        from .programs import Sensor
        profile = json.loads(a.sensor.read_text()) if a.sensor else {}
        expected_hand = profile.pop("urdf", None)
        sensor = Sensor(**profile)
        if a.command == "study":
            example(hand_model(a.urdf), out)
            s = Session.prepare(out/"session", out/"ego.mkv", out/"markers.npz", a.urdf, fixture=True)
            train([s.root], out/"fit", a.base, a.device, a.steps, 12, a.seed, feedback=True)
            checkpoint, resume_dir, target = out/"fit/world.pt", None, out/"design"
        else:
            s = Session(a.session)
            checkpoint, resume_dir, target = a.checkpoint, a.resume, out
        if expected_hand is not None and expected_hand != s.info["urdf"]:
            parser.error("sensor profile belongs to a different hand")
        model = World(s.robot, a.base, a.device)
        if checkpoint:
            model.restore(checkpoint)
        stiffness = a.stiffness or ((26., 46.) if s.robot.num_dof == 1 else (38., 128.))
        report = design(s, model, target, a.rounds, a.seed, arm=a.arm, resume=resume_dir,
                        workers=a.workers, stiffness=stiffness, sensor=sensor)
    elif a.command == "calibrate":
        from .calibration import calibrate
        report = calibrate(Session(a.session), a.fit, a.validation, out, a.max_delay)
    elif a.command == "export":
        from .export import export
        report = export(Session(a.session), a.design, a.round, a.slot, a.path, out, a.camera)
    elif a.command == "evaluate":
        from .design import examine
        report = examine(Session(a.session), a.checkpoint, out, a.workers)
    elif a.command == "prepare":
        report = Session.prepare(out, a.video, a.mocap, a.urdf, a.frames).info
    elif a.command == "train":
        report = train(a.session, out, a.base, a.device, a.steps, a.horizon, a.seed, feedback=a.feedback)
    elif a.command == "demo":
        example(hand_model(a.urdf), out)
        s = Session.prepare(out/"session", out/"ego.mkv", out/"markers.npz", a.urdf, fixture=True)
        training = train([s.root], out/"fit", "tiny", a.device, a.steps, 12, a.seed)
        model = World(s.robot, "tiny", a.device)
        model.restore(out/"fit/world.pt")
        shapes = predict(model, s, "press", 4, 12, 3, a.seed, out/"sample.npz")
        result = curriculum(s, model, out/"loop", a.rounds, a.seed, 2)
        report = dict(training=training, forecast=shapes, loop=result)
        write(out/"result.json", report)
    else:
        s = Session(a.session)
        model = World(s.robot, a.base, a.device)
        if a.checkpoint:
            model.restore(a.checkpoint)
        if a.command == "audit":
            report = audit(s, model, out, a.sampling_steps, a.seed)
        elif a.command == "predict":
            report = predict(model, s, a.task, a.start, a.horizon, a.sampling_steps, a.seed, out, a.actions)
        else:
            report = curriculum(s, model, out, a.rounds, a.seed, a.sampling_steps, a.resume)
            write(out/"result.json", report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

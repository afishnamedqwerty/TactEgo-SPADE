"""Compare curriculum rules on one session with matched topology, update budgets and seeds."""

import argparse
import json
from pathlib import Path

from tactile_spade.hand.corpus import Session, write
from tactile_spade.hand.cosmos import World
from tactile_spade.hand.design import design, examine
from tactile_spade.hand.designer import ARMS
from tactile_spade.hand.recording import sha


def compare(session, checkpoint, out, base, device, seed, rounds, stiffness, arms):
    out.mkdir(exist_ok=False, parents=True)
    s = Session(session)
    runs = {}
    for arm in arms:
        world = World(s.robot, base, device)
        world.restore(checkpoint)
        folder = out/arm
        report = design(s, world, folder, rounds, seed, arm=arm, stiffness=stiffness)
        test = examine(s, folder, folder/"evaluation")
        log = [json.loads((folder/f"round-{i}/round.json").read_text()) for i in range(rounds)]
        runs[arm] = dict(risk_mae={k: sum(r["risk"][k]["absolute_error"] for r in log)/rounds
                                   for k in ("selected", "skipped")},
                         ticks=report["steps_this_run"], dev_ticks=report["development_steps"],
                         test_ticks=test["ticks"], training_seconds=report["elapsed_s"],
                         selected=[r["primary"][0]["family"] for r in log],
                         routes=[r["route"] for r in log], gains=[r["gain"] for r in log],
                         dev_totals=[{k: int(sum(v)) for k, v in row.items()}
                                     for row in report["development"]],
                         test_outcomes=test["outcomes"],
                         test_totals={k: int(sum(v)) for k, v in test["outcomes"].items()})
        print(arm, runs[arm]["test_totals"], flush=True)
        write(out/"comparison.json", dict(arms=runs, config={k: v for k, v in report["config"].items()
                                                            if k != "arm"},
                                          fit=sha(checkpoint), rounds=rounds, families=test["families"],
                                          development_ceilings=report["ceilings"],
                                          test_ceilings=test["ceilings"], promoted=False))
        del world


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--base", default="tiny")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--stiffness", nargs=2, type=float, default=(38., 128.))
    p.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    compare(**vars(p.parse_args()))

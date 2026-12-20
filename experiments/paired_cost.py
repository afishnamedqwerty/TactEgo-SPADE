"""Compare identical path ledgers with and without reuse of integrated decision states."""

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np

from tactile_spade.hand.corpus import Session, write
from tactile_spade.hand.native import SUB
from tactile_spade.hand.programs import ACTIONS, Episode, candidates


def execute(session, program, reuse):
    # Both arms compile and reset once. The baseline integrates the approach
    # from that reset for each path and recomputes the pulse control each time.
    e = Episode(session, program)
    initial = e.probe
    for i, pair in enumerate(ACTIONS):
        if i and not reuse:
            e.nodes.clear()
            e.probe = e.root.advance(initial.segments[0]["accepted"])
            e.ticks += e.start * SUB
        e.finish(pair)
    return e


def check(reference, actual):
    if reference.scores != actual.scores:
        raise ValueError("different verdicts")
    for k in ACTIONS:
        full = reference.leaves[k].trace()
        shared = actual.leaves[k].trace()
        if full.keys() != shared.keys():
            raise ValueError("different ledger fields")
        for key in full:
            np.testing.assert_array_equal(full[key], shared[key], err_msg=key)


def compare(session, program, repeats):
    samples = {k: [] for k in ("independent", "shared")}
    for i in range(repeats+1):
        trees = {}
        for key in list(samples)[::1 if i % 2 else -1]:
            start = perf_counter()
            trees[key] = execute(session, program, key == "shared")
            duration = perf_counter()-start
            if i:
                samples[key].append(1000*duration)
        check(trees["independent"], trees["shared"])
    return dict(program=asdict(program), exact_paths=len(ACTIONS), measurements={
        k: dict(ticks=trees[k].ticks, median_ms=float(np.median(v)), samples_ms=v)
        for k, v in samples.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--repeats", type=int, default=5)
    a = p.parse_args()
    if a.output.exists() or a.repeats < 1:
        p.error("provide a fresh output file and positive repeat count")
    s = Session(a.session)
    pairs = candidates(np.random.default_rng([17, 1, 0]), (38., 128.), 4)
    rows = [compare(s, prog, a.repeats) for prog in (pairs[0][0], pairs[-1][1])]
    write(a.output, dict(engine=mujoco.__version__, capture=s.info["capture"],
                         urdf=s.info["urdf"], warmups=1, rows=rows))

"""Position references shared between intervention collection and the residual policy."""

import numpy as np

from .recording import FPS


def check_rates(session, actions):
    r = session.robot
    path = np.vstack([session.capture.q_ref[0], actions])
    if (not np.isfinite(path).all() or (path < r.q_min).any() or (path > r.q_max).any()
            or (abs(np.diff(path, axis=0))*FPS > np.array([j.velocity for j in r.joints])+1e-5).any()):
        raise ValueError("inadmissible position chunk")


# Scale the registered displacement from rest and optionally execute a return stroke.
MODES = ((1., False), (1.35, False), (1., True), (1.35, True), (.65, False))


def chunk(session, start, mode):
    r, ref = session.robot, session.capture.q_ref
    u = ref[1:].copy()
    scale, release = MODES[mode]
    phase = np.linspace(0, 1, len(u)-start)
    factor = 1+(scale-1)*np.minimum(phase*4, 1)
    if release:
        factor *= np.clip((.72-phase)*4, 0, 1)
    u[start:] = ref[0]+factor[:, None]*(u[start:]-ref[0])
    rate = np.array([j.velocity/FPS for j in r.joints])
    for i in range(start, len(u)):
        u[i] = np.clip(u[i], np.maximum(u[i-1]-rate, r.q_min), np.minimum(u[i-1]+rate, r.q_max))
    check_rates(session, u)
    return u

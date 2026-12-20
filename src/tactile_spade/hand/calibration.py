"""Identify a shared first-order sensor response from independent pressure recordings."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import lfilter

from .corpus import write
from .native import SUB
from .recording import FPS, sha


def load(path, session):
    with np.load(path, allow_pickle=False) as data:
        ref, measured = (np.asarray(data[key], dtype=float) for key in ("reference_pa", "reading_pa"))
        clock = data["time_s"]
        if data["urdf"].item() != session.info["urdf"]:
            raise ValueError("calibration hand identity mismatch")
    if (ref.ndim != 2 or ref.shape != measured.shape or len(ref) < 2*SUB
            or ref.shape[1] != session.robot.taxels.num_taxels or clock.shape != (len(ref),)
            or not np.allclose(np.diff(clock), 1/(SUB*FPS), rtol=1e-5, atol=1e-9)
            or not np.isfinite(ref).all() or not np.isfinite(measured).all()
            or np.min(ref) < 0 or not np.ptp(ref, axis=0).any()):
        raise ValueError("expected synchronized, excited, finite pressure channels at solver rate")
    return ref, measured


def response(x, tau, delay):
    if tau:
        decay = np.exp(-1/(SUB*FPS*tau))
        x = lfilter([1-decay], [1, -decay], x, axis=0)
    if delay:
        x = np.pad(x, ((delay, 0), (0, 0)))[:len(x)]
    return x


def calibrate(session, fit, validation, out, max_delay):
    x, y = load(fit, session)
    u, v = load(validation, session)
    if (np.array_equal(x, u) and np.array_equal(y, v)) or not 0 <= max_delay < SUB:
        raise ValueError("use independent calibration and validation captures and delay under one command")

    def solve(tau, delay):
        pred = response(x, tau, delay)
        gain = float(np.clip((pred*y).sum()/max(1e-12, (pred**2).sum()), 0, 10))
        return float(np.mean((pred*gain-y)**2)), gain, float(tau), delay

    options = []
    for delay in range(max_delay+1):
        optimum = minimize_scalar(lambda tau: solve(tau, delay)[0], bounds=(0., 1.),
                                  method="bounded", options={"xatol": 1e-8})
        options.extend([solve(0., delay), solve(optimum.x, delay)])
    mse, gain, tau, delay = min(options)
    if not 0 < gain < 10 or not np.isfinite(mse):
        raise ValueError("unidentifiable response or saturated gain")
    error = abs(response(u, tau, delay)*gain-v)
    report = dict(urdf=session.info["urdf"], fit=sha(fit), validation=sha(validation),
                  fit_rmse_pa=mse**.5, validation_mae_pa=float(error.mean()),
                  baseline_mae_pa=float(abs(u-v).mean()), validation_max_pa=float(error.max()),
                  fit_hz=FPS*SUB, promoted=False)
    out.mkdir(parents=True, exist_ok=False)
    write(out/"sensor.json", dict(gain=gain, tau_s=tau,
                                 delay_ticks=delay, urdf=report["urdf"]))
    write(out/"validation.json", report)
    return report

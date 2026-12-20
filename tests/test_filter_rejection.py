import numpy as np
import pytest
from tactile_spade.v2 import ControlBarrierSafetyShield, SafetyStateSnapshot


def test_no_command_when_barriers_conflict():
    # RCM enforces zero lateral motion while balance requires negative motion.
    state = SafetyStateSnapshot(0., 14000., current_rcm_dev_m=.0005, max_rcm_dev_m=.0005,
                                current_zmp_x=.13)
    with pytest.raises(RuntimeError, match="no command"):
        ControlBarrierSafetyShield().filter_action(np.zeros(4), state)
    with pytest.raises(ValueError):
        ControlBarrierSafetyShield().filter_action(np.full(4, np.nan), state)

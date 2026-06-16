# Copyright (c) 2024-2026
# SPDX-License-Identifier: Apache-2.0
"""WSAD velocity gait variants. Trot (diagonal) is already the default ZsibotZSL1RoughEnvCfg
(feet_gait.weight=0.5, synced (FL,RR)/(FR,RL)). This file adds the PACE (lateral) variant."""

from isaaclab.utils import configclass

from .rough_env_cfg import ZsibotZSL1RoughEnvCfg


@configclass
class ZsibotZSL1PaceEnvCfg(ZsibotZSL1RoughEnvCfg):
    """WSAD velocity policy biased to a PACE gait (lateral / same-side foot synchronization)."""

    def __post_init__(self):
        super().__post_init__()
        # Override inherited trot (diagonal) pairs with pace (lateral / same-side) pairs.
        self.rewards.feet_gait.weight = 0.5
        self.rewards.feet_gait.params["synced_feet_pair_names"] = (
            ("FL_FOOT_LINK", "RL_FOOT_LINK"),
            ("FR_FOOT_LINK", "RR_FOOT_LINK"),
        )
        # Parent name-gates the pruning to the exact base class, so a subclass skips it.
        # Replicate the trot recipe's reward set (drop zero-weight terms).
        self.disable_zero_weight_rewards()

# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class ZsibotZSL1RoughPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 50000
    save_interval = 100
    experiment_name = "zsibot_zsl1_rough"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class ZsibotZSL1Rough500HzPPORunnerCfg(ZsibotZSL1RoughPPORunnerCfg):
    """PPO for 500 Hz env: 240 steps ≈ 0.48 s segment (matches 24×0.02 s at default 50 Hz)."""

    def __post_init__(self):
        super().__post_init__()

        self.num_steps_per_env = 240
        self.experiment_name = "zsibot_zsl1_rough_500hz"


@configclass
class ZsibotZSL1RoughTunedPPORunnerCfg(ZsibotZSL1RoughPPORunnerCfg):
    """Tuned PPO for rough: stabilize critic (normalize obs, lower value loss, LR)."""

    def __post_init__(self):
        super().__post_init__()

        # normalize observations for actor/critic to stabilize value loss
        self.policy.actor_obs_normalization = True
        self.policy.critic_obs_normalization = True

        # reduce critic dominance and step size
        self.algorithm.value_loss_coef = 0.2
        self.algorithm.learning_rate = 5.0e-4
        self.algorithm.desired_kl = 0.005
        self.algorithm.normalize_advantage_per_mini_batch = True

        self.experiment_name = "zsibot_zsl1_rough_tuned"


@configclass
class ZsibotZSL1FlatPPORunnerCfg(ZsibotZSL1RoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.max_iterations = 5000
        self.experiment_name = "zsibot_zsl1_flat"


@configclass
class ZsibotZSL1Phase1RoughPPORunnerCfg(ZsibotZSL1RoughPPORunnerCfg):
    """PPO runner for Phase 1 terrain (flat / slope / mild rough / small stairs, no box grid)."""

    def __post_init__(self):
        super().__post_init__()

        self.experiment_name = "zsibot_zsl1_phase1_rough"


@configclass
class ZsibotZSL1Phase1ScanCriticPPORunnerCfg(ZsibotZSL1Phase1RoughPPORunnerCfg):
    """Phase 1 terrain with critic height scan; separate log dir from flat-compatible Phase1."""

    def __post_init__(self):
        super().__post_init__()

        self.experiment_name = "zsibot_zsl1_phase1_scan_critic"


@configclass
class ZsibotZSL1PaceTunedPPORunnerCfg(ZsibotZSL1RoughTunedPPORunnerCfg):
    """Tuned PPO runner for the PACE gait WSAD velocity policy."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "zsibot_zsl1_pace_tuned"

"""Opt-in training profile for Go2 hardware variation. Bounds are simulation priors."""

from __future__ import annotations

import torch

from isaaclab.managers import EventTermCfg


def randomize_motor_dynamics(
    env,
    env_ids,
    strength_range: tuple[float, float],
    coulomb_range: tuple[float, float],
    viscous_range: tuple[float, float],
    armature_range: tuple[float, float],
):
    """Sample fixed hardware parameters independently for each robot and joint at startup."""
    robot = env.scene["robot"]
    motor = robot.actuators["Go2HV"]
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids if env_ids is not None else slice(None)]
    motor.randomize_dynamics(env_ids, strength_range, coulomb_range, viscous_range)
    # Absolute joint-space inertia in kg m². PhysX's baseline armature is zero.
    armature = torch.empty((len(env_ids), robot.num_joints), device=env.device).uniform_(*armature_range)
    robot.write_joint_armature_to_sim_index(armature=armature, env_ids=env_ids)


def configure_enhanced_dr(cfg):
    """Configure all three Go2 training tasks after backend preset resolution."""
    events = cfg.events
    events.randomize_rigid_body_mass_base.params["mass_distribution_params"] = (-1.5, 1.5)
    gains = events.randomize_actuator_gains.params
    gains["stiffness_distribution_params"] = (0.8, 1.2)
    gains["damping_distribution_params"] = (0.8, 1.2)

    # Use the explicit joint-output friction model alone in this profile.
    motor = cfg.scene.robot.actuators["Go2HV"]
    motor.friction = 0.0
    motor.dynamic_friction = 0.0
    motor.viscous_friction = 0.0
    events.randomize_motor_dynamics = EventTermCfg(
        func=randomize_motor_dynamics,
        mode="startup",
        params={
            "strength_range": (0.85, 1.15),
            "coulomb_range": (0.01, 0.15),  # N m
            "viscous_range": (0.0, 0.02),  # N m s/rad
            "armature_range": (0.008, 0.012),
        },
    )

    # Lag is sampled per observation term and environment, held until reset.
    for group in (cfg.observations.policy, cfg.observations.single_obs):
        for name in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"):
            term = getattr(group, name)
            term.delay_min_lag = 0
            term.delay_max_lag = 1
            term.delay_hold_prob = 1.0

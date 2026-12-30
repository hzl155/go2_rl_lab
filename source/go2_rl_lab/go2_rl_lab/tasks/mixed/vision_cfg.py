"""Terrain-only, base-mounted depth sensor for mixed-terrain training and playback."""

import torch

from isaaclab.managers import ManagerTermBase, ObservationGroupCfg, ObservationTermCfg
from isaaclab.sensors import patterns
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz

from go2_rl_lab.vision.depth import MOUNT, DepthHistory, camera_rays, nominal_rotation
from go2_rl_lab.vision.randomization import RandomizedDepthHistory
from .env_cfg import Go2HeightScannerCfg, ObservationsCfg, RobotEnvCfg, RobotPlayEnvCfg, RobotSceneCfg


def full_front_pattern(cfg, device):
    return front_pattern(cfg, device, spatial=True)


def front_pattern(cfg, device, spatial=False):
    """Generate local rays at the nominal Go2 camera mount."""
    directions = (camera_rays(spatial) @ nominal_rotation().T).to(device)
    return directions.new_tensor(MOUNT).expand_as(directions).clone(), directions


class FrontDepth(ManagerTermBase):
    """One independent depth history and fixed mount per episode."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.sensor = env.scene.sensors["front_depth"]
        history_cls = RandomizedDepthHistory if cfg.params["enhanced_dr"] else DepthHistory
        spatial = cfg.params["spatial"]
        self.history = history_cls(env.num_envs, spatial=spatial).to(env.device)
        self.rays = camera_rays(spatial).to(env.device)
        self.rotation = nominal_rotation().to(env.device)
        self.origin = self.rays.new_tensor(MOUNT)
        self.angle_limits = self.rays.new_tensor([2, 10, 2]).deg2rad()

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.history.first[ids] = -1
        enhanced = isinstance(self.history, RandomizedDepthHistory)
        if enhanced:
            rays = self.history.randomize(ids, self.rays)
        else:
            rays = self.rays
        if not self.cfg.params["randomize_mount"]:
            if enhanced:
                self.sensor.ray_directions.torch[ids] = rays @ self.rotation.T
            return
        if not enhanced:
            self.history.delay[ids] = torch.randint_like(self.history.delay[ids], 2)
        count = self.history.delay[ids].numel()
        offset = 0.02 if enhanced else 0.01
        delta = self.rays.new_empty(count, 3).uniform_(-offset, offset)
        angles = self.rays.new_empty(count, 3).uniform_(-1, 1) * self.angle_limits
        rotation = quat_from_euler_xyz(*angles.unbind(1))
        self.sensor.ray_starts.torch[ids] = (self.origin + delta @ self.rotation.T)[:, None, :]
        self.sensor.ray_directions.torch[ids] = quat_apply(rotation[:, None], rays) @ self.rotation.T

    def __call__(self, env, randomize_mount: bool, enhanced_dr: bool, spatial: bool):
        data = self.sensor.data
        origin = data.pos_w.torch + quat_apply(data.quat_w.torch, self.sensor.ray_starts.torch[:, 0])
        ranges = torch.linalg.vector_norm(data.ray_hits_w.torch - origin[:, None], dim=-1)
        return self.history(ranges, env.common_step_counter)


@configclass
class VisionSceneCfg(RobotSceneCfg):
    front_depth = Go2HeightScannerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        ray_alignment="base",
        pattern_cfg=patterns.PatternBaseCfg(func=full_front_pattern),
        mesh_prim_paths=["/World/ground"],
        max_distance=6.5,  # Include oblique rays to the 4 m optical plane.
        debug_vis=False,
    )


@configclass
class VisionObservationsCfg(ObservationsCfg):
    @configclass
    class DepthCfg(ObservationGroupCfg):
        front_depth = ObservationTermCfg(
            func=FrontDepth, params={"randomize_mount": True, "enhanced_dr": True, "spatial": True},
        )

    depth: DepthCfg = DepthCfg()


def configure_vision(cfg, checkpoint=None):
    """Match the sensor and encoder before scene construction, including legacy resumes."""
    params = cfg.observations.depth.front_depth.params
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="meta", weights_only=True)["model_state_dict"]
        params["spatial"] = "student_moe_encoder.fusion.ray_features" in state
    spatial = params["spatial"]
    cfg.scene.front_depth.pattern_cfg.func = full_front_pattern if spatial else front_pattern
    cfg.scene.front_depth.max_distance = 6.5 if spatial else 3.5
    print(f"[INFO] Depth camera: spatial={spatial}, enhanced_dr={params['enhanced_dr']}")


def _configure_camera(cfg):
    cfg.scene.front_depth.mesh_prim_paths = list(cfg.scene.height_scanner.mesh_prim_paths)
    cfg.scene.front_depth.update_period = cfg.decimation * cfg.sim.dt


@configclass
class VisionEnvCfg(RobotEnvCfg):
    scene: VisionSceneCfg = VisionSceneCfg(num_envs=1024, env_spacing=0.5)
    observations: VisionObservationsCfg = VisionObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        _configure_camera(self)


@configclass
class VisionPlayEnvCfg(RobotPlayEnvCfg):
    scene: VisionSceneCfg = VisionSceneCfg(num_envs=32, env_spacing=0.5)
    observations: VisionObservationsCfg = VisionObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        _configure_camera(self)
        self.observations.depth.front_depth.params.update(randomize_mount=False, enhanced_dr=False)

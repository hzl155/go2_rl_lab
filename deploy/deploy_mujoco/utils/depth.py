"""Read the visual student's bundled camera rays against static MuJoCo terrain."""

import mujoco
import numpy as np
import torch


class TerrainCamera:
    def __init__(self, model, policy):
        self.model = model
        self.mount = policy.camera_origin.numpy().astype(np.float64)
        self.rays = policy.camera_directions.numpy().astype(np.float64)
        self.ids = np.empty(len(self.rays), dtype=np.int32)
        self.distances = np.empty(len(self.rays), dtype=np.float64)
        self.rotation = np.empty(9)
        # In the bundled scenes the ground and the robot's collision shapes share
        # group 0. Separate them without changing contact masks or visual meshes.
        static = model.body_weldid[model.geom_bodyid] == 0
        model.geom_group[static] = 0
        model.geom_group[~static & (model.geom_group == 0)] = 1
        self.groups = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        self.has_normal_arg = "normal:" in (mujoco.mj_multiRay.__doc__ or "")

    def capture(self, data):
        """Use post-step free-joint coordinates, matching the proprioceptive frame."""
        mujoco.mju_quat2Mat(self.rotation, data.qpos[3:7])
        rotation = self.rotation.reshape(3, 3)
        origin = data.qpos[:3] + rotation @ self.mount
        directions = (self.rays @ rotation.T).reshape(-1)
        kwargs = {"normal": None} if self.has_normal_arg else {}
        # Cutoff culls by geom origin, even for an infinite floor. Clip optical Z in the policy.
        mujoco.mj_multiRay(
            self.model, data, origin, directions, self.groups, True, -1,
            self.ids, self.distances, nray=len(self.rays), cutoff=mujoco.mjMAXVAL, **kwargs,
        )
        return torch.from_numpy(self.distances.astype(np.float32)).unsqueeze(0)


def show_depth(viewer, policy):
    """Overlay the latest processed camera frame, with brighter pixels farther away."""
    if policy.tick > 0:
        history = policy.depth_history.frames
        frame = history[0, (policy.tick - 1) % history.shape[1]].numpy()
        image = np.repeat(np.repeat(frame, 8, axis=0), 8, axis=1)
        rgb = np.repeat(image[:, :, None], 3, axis=2)
        viewer.set_images((mujoco.MjrRect(15, 15, rgb.shape[1], rgb.shape[0]), rgb))

<div align="center">
  <h1>Go2 RL Lab</h1>
  <p><strong>High-speed, agile velocity locomotion control for Unitree Go2 with Isaac Lab<br><a href="https://github.com/wty-yy/go2_rl_lab/tree/gym">(original go2_rl_gym branch)</a></strong></p>
  <p>
    <a href="https://github.com/isaac-sim/IsaacLab/releases/tag/v3.0.0"><img height="20" src="https://img.shields.io/badge/Isaac%20Lab-3.0-silver.svg" alt="Isaac Lab 3.0"></a>&nbsp;
    <a href="https://swanlab.cn/@wty-yy/go2-rl-lab/v1/lxqfax/overview"><img height="20" src="https://raw.githubusercontent.com/SwanHubX/assets/main/badge1.svg" alt="SwanLab"></a>&nbsp;
    <a href="LICENSE"><img height="20" src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
  </p>
  <p><strong>🌎 English</strong>&nbsp;&nbsp;·&nbsp;&nbsp;<a href="README.zh-CN.md">🇨🇳 中文</a>&nbsp;&nbsp;|&nbsp;&nbsp;<a href="https://www.roboticsproceedings.org/rss22/p156.pdf">📄 Paper [RSS 2026]</a></p>
</div>

📢 `go2_rl_gym` has been renamed to `go2_rl_lab`, built on **Isaac Lab 3.0 / Isaac Sim 6.2** with **Newton MJWarp** as the physics backend and numerous improvements. See [from_gym_to_lab.md](docs/from_gym_to_lab.md) for the update notes

<table width="100%">
  <thead>
    <tr>
      <th width="33%" align="center"><div align="center">IsaacSim</div></th>
      <th width="33%" align="center"><div align="center">MuJoCo</div></th>
      <th width="33%" align="center"><div align="center">Real Robot</div></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><img width="100%" alt="Kit demo" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/sim/play_isaaclab_encoded.gif" /></td>
      <td align="center"><img width="100%" alt="MuJoCo demo" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/sim/python_mujoco_encoded.gif" /></td>
      <td align="center"><img width="100%" alt="Real robot stair demo" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/real/forward_stairs_DJI_20261017144009_0111_D_encoded.gif" /></td>
    </tr>
  </tbody>
</table>

<table width="100%">
  <thead>
    <tr>
      <th width="50%" align="center"><div align="center">3.5 m/s Forward and 4.4 m/s Backward</div></th>
      <th width="50%" align="center"><div align="center">Running (Top View)</div></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><img width="100%" alt="Hardware forward and backward walking" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/real/forward_backward_1x_then_0.5x.gif" /></td>
      <td align="center"><img width="100%" alt="Hardware fast running" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/real/overlook_fastrun_DJI_20261017143527_0110_D_encoded.gif" /></td>
    </tr>
  </tbody>
</table>

<table width="100%">
  <thead>
    <tr>
      <th width="50%" align="center"><div align="center">Slope</div></th>
      <th width="50%" align="center"><div align="center">Stairwell</div></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><img width="100%" alt="Hardware slope walking" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/real/slope_DJI_20261017142100_0108_D_encoded.gif" /></td>
      <td align="center"><img width="100%" alt="Hardware stairwell walking" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/real/stairwell_DJI_20261017145051_0117_D_encoded.gif" /></td>
    </tr>
  </tbody>
</table>

## 📦 Installation

Requirements: Linux, an NVIDIA GPU, Python 3.12, Isaac Sim 6.2, and Isaac Lab 3.0

Two environment installation methods are available: Docker and uv

<details>
<summary><strong>(Method 1) Docker environment</strong></summary>

The configured Docker image is [wtyyy/isaaclab:3.0.0](https://hub.docker.com/r/wtyyy/isaaclab). Use the project RSL-RL package from `source/rsl_rl`, version `3.3.0`

> If the current host user is root, follow the [container startup instructions on Docker Hub](https://hub.docker.com/repository/docker/wtyyy/isaaclab/general).

```bash
# Host: start the Isaac Lab 3.0 runtime; run subsequent project commands inside the container
mkdir -p "${HOME}/isaaclab_docker/.cache/ov" "${HOME}/isaaclab_docker/.nvidia-omniverse"
docker run -it --name go2-rl-lab-3.0 \
  -e DEFAULT_UID="$(id -u)" \
  -e DEFAULT_GID="$(id -g)" \
  -e DISPLAY \
  -v "/tmp/.X11-unix:/tmp/.X11-unix" \
  --gpus all \
  -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e "__NV_PRIME_RENDER_OFFLOAD=1" \
  -e "__GLX_VENDOR_LIBRARY_NAME=nvidia" \
  -v /etc/vulkan/icd.d/nvidia_icd.json:/etc/vulkan/icd.d/nvidia_icd.json:ro \
  --device /dev/input \
  -e EXTRA_GIDS="$(getent group input | cut -d: -f3)" \
  --net=host \
  -v /path/to/Coding:/home/user/Coding \
  -v ${HOME}/isaaclab_docker/.cache/ov:/home/user/.cache/ov \
  -v ${HOME}/isaaclab_docker/.nvidia-omniverse:/home/user/.nvidia-omniverse \
  wtyyy/isaaclab:3.0.0 zsh
```

Replace `/path/to/Coding` with the actual directory containing your code on the host

</details>

<details>
<summary><strong>(Method 2) uv environment</strong></summary>

```bash
uv venv ~/go2-rl-lab-env --python 3.12 --seed --prompt go2-rl-lab  # Create the virtual environment under ~/go2-rl-lab-env
source ~/go2-rl-lab-env/bin/activate  # Activate the virtual environment
uv pip install "torch==2.11.0" "torchvision==0.26.0" --index-url "https://download.pytorch.org/whl/cu128"  # PyTorch
uv pip install --prerelease="allow" --index-strategy unsafe-best-match "isaaclab[isaacsim,all]==3.0.0" --extra-index-url https://pypi.nvidia.com  # Isaac Lab
```

</details>

After setting up the environment, install this repository:

```bash
# Clone the branch and fetch bundled Go2 USD assets
sudo apt update && sudo apt install -y git-lfs

cd /home/user/Coding  # Container path; replace with your actual path for host installation
git clone --branch lab3.0 https://github.com/wty-yy/go2_rl_lab.git
cd go2_rl_lab
git lfs pull

# Install go2_rl_lab and local rsl_rl in editable mode, add video dependencies, and generate VS Code settings
./go2_rl_lab.sh --install

# List the registered tasks
./go2_rl_lab.sh --list
```

## 🛠️ Usage Guide

### 🚀 1. Train

```bash
# Mixed-terrain MoE-CTS; Newton MuJoCo-Warp and no visualization by default
./go2_rl_lab.sh --train --task go2-mixed-moe-cts

# Resume a checkpoint in the same task
./go2_rl_lab.sh --train --task go2-mixed-moe-cts --resume --checkpoint /path/to/model_500.pt

# Distributed training: one worker per visible GPU; num_envs is the environment count per worker
CUDA_VISIBLE_DEVICES=0,1 ./go2_rl_lab.sh --train-distributed --task go2-mixed-moe-cts --num_envs 4096
```

Common CLI arguments:

- `--task TASK`: required task ID; no default; choices are `{go2-stairs-vision, go2-mixed-moe-cts, go2-mixed, go2-flat}`
- `--physics {newton_mjwarp,isaacsim_physx}`: physics backend; defaults to Newton MuJoCo-Warp
- `--viz NAME`: select a visualizer, such as `newton_gl`, `rerun`, or `kit`; visualization is disabled by default
- `--num_envs N`, `--max_iterations N`, `--seed N`: environment count, learning iterations, and seed; the visual task defaults to 1024 environments and the others to 16384
- `--experiment_name NAME`, `--run_name NAME`: experiment directory and run suffix
- `--resume`, `--load_run RUN`, `--checkpoint PATH`: checkpoint loading controls
- `--logger {tensorboard,wandb,swanlab}`, `--log_project_name NAME`: training logger and remote project; defaults to tensorboard. Install the selected optional client
- `--robogauge`, `--robogauge_port PORT`: asynchronous evaluation and server port

Use `./go2_rl_lab.sh --train -h` for all options. Checkpoints are saved to `logs/rsl_rl/<experiment_name>/<timestamp>_<run_name>/model_<iteration>.pt`

The checkpoint index is zero-based. Resuming from `model_500.pt` starts at index 501. With `--max_iterations 100`, the final index is 600. The iteration counter restores the speed and reward schedules. Individual robot states start fresh.

For headless runs, check these TensorBoard metrics on the logging rank:

- `Tracking/linear_xy_mps` and `Tracking/yaw_radps` report the mean planar velocity error magnitude and mean absolute yaw-rate error before reset or command resampling.
- `Feet/<group>/<foot>/` separates teacher and student (plain PPO uses `all`) and FL, FR, RL, RR. At 50 Hz, net foot force above 1 N marks contact. Complete swings of at least two frames contribute to `swings`, mean `air_time_s` and mean per-swing `peak_clearance_m`. Stance samples give estimated horizontal sphere-bottom speed `slip_mps` and mean `stance_gap_m`. `contact_fraction` measures time in contact. Gaps use the nearest terrain scan point below the sphere and can be inaccurate near step edges. Means without samples are omitted.
- `Terrain/<name>/episodes` counts completed episodes by starting terrain in each logging window. The first episode for each robot is excluded because training randomizes its initial age. When the count is positive, `survival_rate` measures reaching the time limit without a fall or a numerical failure. `fall_rate` counts base contact or excessive tilt. `invalid_rate` counts non-finite observations or rewards and takes precedence over falls. Survival alone does not establish tracking accuracy.

For 8,192 environments and 12 steps per environment, add `--num_envs 8192 agent.num_steps_per_env=12` to the training command. The command schedule automatically follows the rollout length.

#### Base clearance during training

All tasks scale both velocity tracking rewards and the positive Trot and diagonal support rewards by `0.1 + 0.9 * clamp(h / H, 0, 1)^2`. Here `h` is the base origin height above the mean ground scan within ±0.20 m longitudinally and ±0.15 m laterally. Full credit starts at 0.35 m on flat ground and 0.29 m on stairs. Extra height earns no additional credit. Penalties are unchanged. TensorBoard reports the mean clearance by starting terrain under `Terrain/<name>/base_clearance_m`. The policy observation and deployment interface are unchanged.

#### Heading and lateral tracking

All tasks use 17 reward terms. On flat ground and stairs, `lateral_velocity_error_l2` penalizes squared body-frame lateral velocity error with weight -1.5. `lateral_path_error_l2` penalizes squared horizontal distance in meters to the commanded line or circle with weight -1.5. Each environment anchors the path at its first measured pose after reset, command resampling or an effective command change. Standing and turning in place incur no path penalty.

`heading_error_exp` adds up to 1.5 for tracking heading, using `exp(-(wrapped_error_rad / 0.15)^2)` before weighting. The reference starts at the first measured yaw after reset and stays fixed across consecutive zero-yaw-rate commands. Resampling into or out of a turn reanchors it to measured yaw. During a turn, the reference follows the integrated yaw rate command. This term uses simulation state only during training and adds no policy inputs.

#### Thigh posture and stance slip

The following two penalties apply both at rest and in motion.

- `thigh_posture` has weight -0.3. Sum the squared excess of each thigh’s absolute deviation from its default angle beyond 0.55 rad on flat ground or 0.75 rad on stairs.
- `feet_slip` has weight -0.2. For feet with vertical contact force above 1 N, sum squared horizontal speeds at the estimated sole contact points, capping each speed at 0.5 m/s.

#### Foot contact rewards

All tasks enable these terms by default. Weights follow the terrain under the base. The plane task and the outer border use flat weights. The forward command scales the terms from zero at or below 0.15 m/s to full weight at 0.30 m/s, with linear interpolation in between.

| Reward | Flat | Ascending | Descending |
| --- | ---: | ---: | ---: |
| `trot_gait_reward` | +0.8 | +0.4 | +0.5 |
| `diagonal_sync_reward` | +0.4 | +0.2 | +0.25 |
| `bound_penalty` | -1.0 | -0.4 | -0.6 |

The diagonal sync bonus pays 25% for three-foot support and 100% for a single diagonal pair. The same pair earns credit for up to 0.30 s. A correctly timed switch also earns the Trot bonus.

Contact requires more than 1 N of net foot force. State changes require two consecutive samples. Alternating diagonal supports 0.10–0.50 s apart earn a bonus for up to 0.30 s per switch. Front-only or rear-only paired support incurs a penalty. Each term appears under `Episode_Reward/` independently of optional AMP.

#### Adversarial gait training

All tasks support the optional `--gait_amp` flag. The discriminator compares eight frames of relative foot heights with procedural four-beat walks and diagonal trots. At 0.5 m/s the reference targets about 45 mm of lift for both front and rear feet. These are synthetic targets. No motion capture is bundled.

```bash
./go2_rl_lab.sh --train --task go2-mixed-moe-cts --viz none --logger tensorboard --gait_amp --gait_amp_weight 0.6
```

On flat ground, 35% of ordinary command samples target straight travel at 0.25–1.0 m/s within curriculum limits. Standstill and limit commands retain their probabilities. The style bonus applies only on flat ground at 0.2–1.2 m/s forward, with lateral speed up to 0.25 m/s and yaw rate up to 0.5 rad/s in magnitude. Its default maximum is 0.6 per second.

To fine-tune, add `--resume --checkpoint /path/to/model_N.pt` for the same task. Repeat the gait flags on resume. Older checkpoints start a new discriminator. Playback needs no extra flags. Check `AMP/active_fraction`, `AMP/style` and `AMP/discriminator_loss` alongside per-foot lift, slip and speed tracking at matched commands.

#### Enhanced Go2 domain randomization

All training tasks accept `--dr_profile enhanced`. Training and resume default to `enhanced` for `go2-stairs-vision` and `baseline` for other tasks. Use `--dr_profile baseline` to disable enhanced dynamics. Only newly launched training runs use the changes. Enhanced runs use the suffix `dr_enhanced` unless you supply a run name.

```bash
./go2_rl_lab.sh --train --task go2-mixed-moe-cts --num_envs 8192 --max_iterations 60000 --viz none --logger tensorboard --dr_profile enhanced
```

The ranges below are simulation priors pending hardware calibration. Edit [domain_randomization.py](source/go2_rl_lab/go2_rl_lab/tasks/mixed/domain_randomization.py) and inspect the resolved configuration in the run's `params/env.yaml`.

- At startup, base mass receives a uniform offset within ±1.5 kg. Other bodies retain independent 90–110% mass scaling with proportional inertia. Each reset samples Kp in 20–30 and Kd in 0.4–0.6.
- At startup, each joint in each environment independently samples a strength multiplier of 0.85–1.15, Coulomb friction of 0.01–0.15 N·m, viscous friction of 0–0.02 N·m·s/rad and added joint inertia of 0.008–0.012 kg·m². The motor scales saturated drive torque before subtracting friction. Engine joint friction is zeroed while surface randomization stays active.
- At reset, each angular velocity, projected gravity, joint position and joint velocity term in `policy` and `single_obs` independently samples a delay of 0 or 1 control step (0 or 20 ms by default). This adds to the existing action delay. Commands, previous actions and critic inputs retain their original settings.

#### 📋 Tasks

Use `./go2_rl_lab.sh --list` to list all registered tasks:

| Task ID | Algorithm | Terrain and commands |
| --- | --- | --- |
| `go2-mixed` | PPO | Training shifts from flat ground to stairs in five stages with terrain-specific velocity limits and command curricula. Default playback uses one column per terrain. |
| `go2-mixed-moe-cts` | MoE-CTS | Same mixed environment; privileged teacher and eight-expert student with a 3:1 teacher/student environment split |
| `go2-stairs-vision` | Visual MoE-CTS | Same terrain curriculum with a depth camera and a student that fuses vision and proprioception |
| `go2-flat` | PPO | Plane with the mixed reward set; fixed `v_x/v_y ∈ [-1, 1] m/s`, `yaw_rate ∈ [-2, 2] rad/s`, and no command-range curriculum |

#### Visual stair traversal

The [visual student](source/go2_rl_lab/go2_rl_lab/vision) adapts [Parkour MJLab](docs/licenses/parkour-mjlab-notice.txt) Go2 PIE depth processing, a CNN and two Transformer layers. They predict a correction to the 32-dimensional MoE latent from eight depth frames and ten proprioceptive frames. Training retains the shared actor, critic and 3:1 teacher/student split. The student learns from latent distillation and reconstruction of the forward 9 × 11 height scan. TensorBoard logs the latter as `Loss/vision_height_loss` including its 0.01 weight. Heights are training targets only for the student. This uses feed-forward CTS with frame stacks and requires no MJLab installation or PIE weights.

Use a full `go2-mixed-moe-cts` checkpoint for `--init_proprio`. The visual correction starts at zero, the optimizers are new and the curriculum starts at iteration zero. Omit this argument for training from scratch. To continue visual training, use `--resume --checkpoint /path/to/vision/model_N.pt`. The single-input RoboGauge evaluator does not support this task.

Optionally pass a Go2 PIE training checkpoint to `--init_pie` to import its depth CNN, depth token normalization and two attention blocks. This skips PIE's proprioceptive scaling, recurrent state, actor and critic. Omit `--init_pie` if no compatible checkpoint is available. Initialization options apply only to fresh runs.

Fresh `go2-stairs-vision` training uses the full 36 × 64 terrain image. A shared CNN processes a half-resolution view and the original 18 × 32 lower-center crop. Each of the 80 tokens carries a nominal camera ray and a view identifier. Both Transformer layers use four heads. The student retains height supervision and uses the same 17 rewards as the other tasks. The camera only queries terrain. This profile does not train obstacle avoidance.

Training defaults to `env.observations.depth.front_depth.params.enhanced_dr=true`, independent of dynamics randomization. It samples mount offsets (±2 cm per axis), horizontal FOV error (±3°), latency (0–4 ticks), scale error (±2%), invalid pixels and frame drops (0–5% each), and local holes (20% of frames). Full-view training adds vertical FOV error (±2°), principal point shifts (±1 virtual pixel per axis), a 0.15 m near cutoff, noise with standard deviation σ × (1 + 0.2 Z²) for σ in [0, 0.02] m and Z in meters, and mixed returns at depth edges. Each eligible tick has a 1% chance to repeat the previous capture for 2–4 ticks. Set `enhanced_dr=false` for basic mount and delay randomization. Playback defaults to nominal measurements.

For a fresh legacy crop run, add `env.observations.depth.front_depth.params.spatial=false`. Resume and playback select the architecture from the checkpoint. Starting from a legacy visual checkpoint retains the legacy encoder. For the spatial encoder, start a new run. Repeat any nondefault randomization settings on resume. The new camera casts four times as many rays. Reduce `--num_envs` if memory is limited.

For a trained controller, add `--vision_only` to freeze the existing teacher, actor, critic and student MoE. Only the new fusion branch receives updates, using the student environments. Keep this flag on resume to continue distillation. Remove it to enable joint PPO and student updates. Checkpoints support both modes. The following example trains only the fusion branch.

Use `--step-height-cm 15 --command 1.2 0 0 --no-joystick` in place of the XML and command options below for 16 steps each way, 30 cm treads and 3 m width. Set the height to 0 for flat ground. Omit `--terrain` and `--xml` when specifying the height.

```bash
./go2_rl_lab.sh --train --task go2-stairs-vision --viz none --vision_only \
  --init_proprio /path/to/proprio/model_29999.pt \
  --init_pie /path/to/go2_pie/model_6000.pt \
  --num_envs 1024 --max_iterations 30000 --logger tensorboard \
  env.scene.terrain.max_init_terrain_level=7 \
  'env.curriculum.terrain_levels.params.stages=[[0,0.2],[20000,0.1]]' \
  'env.commands.base_velocity.ranges.lin_vel_x=[0.2,0.6]'

CKPT=/path/to/vision/model_29999.pt
./go2_rl_lab.sh --play --task go2-stairs-vision --checkpoint "$CKPT" \
  --num_envs 30 --viz none --export_only

python deploy/deploy_mujoco/deploy_go2.py \
  --policy "$(dirname "$CKPT")/exported/policy.pt" \
  --xml deploy/deploy_mujoco/assets/stairs_15cm_16.xml \
  --command 0.5 0 0 --no-joystick --show-depth
```

For a controller that already walks stairs, the example starts at levels 0–7 with 40% ascent, 40% descent and 20% flat ground. Omit the three `env.*` arguments for the standard curriculum below. Repeat any overrides on resume.

Use `--viz newton_gl` in place of `--viz none --export_only` to watch Isaac Lab playback. The MuJoCo example has 16 steps up and 16 down, each 15 cm high. Brighter pixels in the overlay indicate farther surfaces. Omit `--show-depth` for headless runs.

The terrain camera sits at (0.345, 0, 0.07) m and pitches down 20°. Mount randomization uses ±2° roll/yaw and ±10° pitch. Basic mode uses ±1 cm translation and 0–1 ticks of latency. At 50 Hz, TorchScript takes 45 proprioceptive values and ray lengths in meters along the bundled directions. ONNX takes 450 proprioceptive values and eight optical depth frames at ages 35, 30, …, 0 ticks. Repeat the first frame until history fills. Clear both histories on reset.

- Spatial models use 2,304 rays and ONNX depth shape `[1,8,36,64]`. Use a 3 × 3 Gaussian normalized over valid optical Z samples only. Preserve invalid or out-of-range pixels as zero. Quantize valid meters with `clamp(round(Z / 4.0 * 255), 1, 255)` and divide by 255.
- Legacy models use 576 rays from rows 18–35 and columns 16–47, a 2.5 m maximum and ONNX depth shape `[1,8,18,32]`. The existing `h1228` hardware bundle expects this legacy input. A spatial export requires a matching camera adapter.

#### Stair curriculum

All mixed-terrain tasks start at levels 0–1. The eleven stair height bands have boundaries at 5, 7, 9, 11, 13, 15, 16, 17, 18, 20, 22 and 25 cm. The last band includes 25 cm at 0.5 cm resolution. Tread width is configured at 0.31 m. Flat environments keep their level.

| Starting iteration | Flat | Ascending | Descending |
| --- | ---: | ---: | ---: |
| 0 | 80% | 10% | 10% |
| 3,000 | 60% | 20% | 20% |
| 6,000 | 40% | 30% | 30% |
| 10,000 | 20% | 40% | 40% |
| 20,000 | 10% | 45% | 45% |

The terrain grid stays fixed. At the next reset, each robot receives its stage assignment, rounded to whole environments. Resumed runs use the restored iteration. Environments moving onto stairs start a new success window. TensorBoard reports current assignment shares under `Terrain_Levels/<terrain>/fraction`. Playback and the standalone flat task keep fixed assignments.

| Starting iteration | Forward (m/s) | Lateral (m/s) | Yaw (rad/s) |
| --- | --- | --- | --- |
| 0 | 0.2 to 0.4 | ±0.05 | ±0.1 |
| 2,000 | 0.2 to 0.6 | ±0.1 | ±0.2 |
| 5,000 | 0.1 to 0.8 | ±0.2 | ±0.3 |
| 10,000 | 0.1 to 1.0 | ±0.3 | ±0.5 |
| 20,000 | -0.2 to 1.0 | ±0.3 | ±0.6 |

- Ascending stairs cap yaw at ±0.5 rad/s. Descending stairs cap forward speed at 0.7 m/s, lateral speed at ±0.2 m/s and yaw at ±0.4 rad/s. Training keeps stop samples and disables limit-command samples. Playback requests 1.0 m/s forward on flat ground and ascending stairs and 0.7 m/s on descending stairs.
- Each environment skips its first episode. Success requires reaching the stair boundary (at least 4 m from the center along either horizontal axis), surviving to timeout without a failure and keeping mean absolute body-frame forward velocity error below 0.3 m/s. A win with at least four successes in the last five episodes triggers promotion. A loss with at most one success in five triggers demotion. Either decision clears the window.
- All tasks omit `lin_vel_z_l2` and `base_height_l2` and their weight schedules. Other reward terms remain active.

#### 📊 RoboGauge Evaluation

[RoboGauge](https://github.com/wty-yy/RoboGauge) evaluates exported policies asynchronously during training; evaluation results are shown below

| Model | Score | Tracking | Safety | Quality | Level | Download |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| go2_mixed_moe_cts (Lab) | **0.6930** | **0.7004** | 0.7818 | **0.7818** | **8.40** | [ckpt](https://huggingface.co/wty-yy/go2_rl_gym_data/tree/main/go2_rl_lab/2026-10-13_15-35-09_mixed1.3.2resume_82.5k_0.6929) |
| go2_moe_cts (Gym) | 0.6713 | 0.6669 | **0.7857** | 0.7392 | 7.85 | [ckpt](https://huggingface.co/wty-yy/go2_rl_gym_data/tree/main/go2_moe_cts_137000_0.6713) |
| [CTS](https://arxiv.org/pdf/2405.10830) vanilla | 0.5786 | 0.5755 | 0.7066 | 0.6624 | 6.83 | [ckpt](https://huggingface.co/wty-yy/go2_rl_gym_data/tree/main/go2_cts_vanilla2_103.5k_0.5786) |
| [HIM](https://arxiv.org/abs/2312.11460) | 0.5379 | 0.5453 | 0.6476 | 0.6050 | 6.19 | [ckpt](https://huggingface.co/wty-yy/go2_rl_gym_data/blob/main/go2_him_21k_0.5379.pt) |
| [DreamWaQ](https://arxiv.org/abs/2301.10602) | 0.5054 | 0.5105 | 0.6149 | 0.5730 | 5.74 | [ckpt](https://huggingface.co/wty-yy/go2_rl_gym_data/blob/main/go2_dwaq_119.5k_0.5054.pt) |

<details>
<summary><strong>RoboGauge installation and startup</strong></summary>

Install the client in the training environment and start the server in the RoboGauge environment:

```bash
# RoboGauge repository: install client and full evaluation runtime
git clone https://github.com/wty-yy/RoboGauge.git
cd RoboGauge
pip install -e .
./robogauge.sh --install

# Terminal 1: start the server with the specified port and process count
./robogauge.sh --server --port 9973 --num-processes 30

# Terminal 2: Go2 RL Lab repository; use the matching server port
cd go2_rl_lab
./go2_rl_lab.sh --train --task go2-mixed-moe-cts \
  --robogauge --robogauge_port 9973
```

The client connects to `127.0.0.1`, so the server and training process must share a host or network namespace. Reduce `--num-processes` when resources are limited. Evaluation files are stored in the run directory as `jit_models/policy_jit_<iteration>.pt` and `robogauge_results/results_<iteration>.yaml`; scalar scores appear under `RoboGauge/` in the training logger

</details>

### 🎬 2. Play

```bash
# Load a checkpoint, export its policy, and visualize playback
./go2_rl_lab.sh --play --task go2-mixed-moe-cts --checkpoint /path/to/model_500.pt --viz rerun

# Override ports for concurrent Rerun sessions
./go2_rl_lab.sh --play --task go2-mixed-moe-cts --checkpoint /path/to/model_500.pt --viz rerun --rerun-web-port 9091 --rerun-grpc-port 9092
```

The project CLI prioritizes this checkout for task discovery, training and playback, even if another checkout is installed. Mixed playback prints the active terrain names and defaults to one column each of `stairs_up`, `stairs_down` and `flat`. Use `--num_envs 30` to cover all ten levels.

- Without `--checkpoint`, playback loads the latest matching checkpoint in the experiment directory
- Available visualizers are `newton_gl`, `rerun`, `viser`, `kit`, `newton_rtx`, and `none`; separate multiple visualizers with commas

#### 💾 Policy Export

Playback writes these files to the checkpoint directory's `exported/` subdirectory:

- `policy.pt`: stateful TorchScript actor accepting a 45-dimensional single frame and maintaining ten-frame history internally
- `policy.onnx`: actor accepting the flattened observation history
- `config.yaml`: observation, action, command, controller, and checkpoint metadata

#### 🎥 Visualization

<table width="100%">
  <thead>
    <tr>
      <th width="33%" align="center"><div align="center">Kit</div></th>
      <th width="33%" align="center"><div align="center">Rerun</div></th>
      <th width="33%" align="center"><div align="center">Newton</div></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><img width="100%" alt="Kit visualization" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/sim/play_isaaclab_encoded.gif" /></td>
      <td align="center"><img width="100%" alt="Rerun visualization" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/sim/play_rerun_encoded.gif" /></td>
      <td align="center"><img width="100%" alt="Newton visualization" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/sim/play_newton_encoded.gif" /></td>
    </tr>
  </tbody>
</table>

### 🕹️ 3. Sim2Sim (MuJoCo)

`--deploy-mujoco` checks the current Python environment and automatically installs MuJoCo, gamepad, and video dependencies. When an available gamepad is detected, it provides command input

```bash
# Run an exported policy with a fixed velocity command
./go2_rl_lab.sh --deploy-mujoco --policy /path/to/exported/policy.pt --terrain stairs
```

Configure deployment in [`deploy/deploy_mujoco/config.yaml`](deploy/deploy_mujoco/config.yaml); available scenes are `flat`, `stairs`, `cross_slope`, `cross_stairs`, and `race_track`

<p align="center">
  <img width="50%" alt="MuJoCo deployment demo" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/sim/python_mujoco_encoded.gif" />
</p>

### 🤖 4. Sim2Real

Hardware deployment uses C++. See [unitree_cpp_deploy - go2 branch](https://github.com/wty-yy/unitree_cpp_deploy/tree/go2) for code and instructions

## 🧩 Framework

```text
.
├── go2_rl_lab.sh                # Unified CLI
├── scripts/rsl_rl/              # Training, playback, and visualization
├── source/
│   ├── go2_rl_lab/go2_rl_lab/
│   │   ├── tasks/               # Task, environment, and algorithm configs
│   │   ├── cmd_utils/           # Velocity commands and curricula
│   │   ├── assets/              # Go2 assets and motor model
│   │   └── physics/             # Newton physics extensions
│   └── rsl_rl/rsl_rl/           # PPO, MoE-CTS, and policy export
└── deploy/deploy_mujoco/        # MuJoCo inference and scenes
```

## 🎉 Acknowledgements

- [Unitree RL Lab](https://github.com/unitreerobotics/unitree_rl_lab): project foundation and robot training structure
- [Isaac Lab](https://github.com/isaac-sim/IsaacLab): simulation and environment framework
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl): reinforcement learning infrastructure
- [Go2 RL Gym](https://github.com/wty-yy/go2_rl_lab/tree/gym): velocity baseline and MuJoCo deployment reference
- [Go2 RL RobotLab](https://github.com/wertyuilife2/go2_rl_robotlab): locomotion configuration reference
- [RoboGauge](https://github.com/wty-yy/RoboGauge): policy evaluation
- [MuJoCo](https://github.com/google-deepmind/mujoco): standalone simulation

## 📄 License

Project-owned code uses the [MIT License](LICENSE), copyright 2026 Tianyang Wu. Third-party code retains its original terms:

- Unitree RL Lab-derived code uses Apache 2.0
- Isaac Lab and original RSL-RL code use BSD 3-Clause
- MuJoCo deployment retains the [Go2 RL Gym notice](docs/licenses/go2-rl-gym-license.txt)
- Go2 USD assets come from the [Unitree model dataset](https://huggingface.co/datasets/unitreerobotics/unitree_model)

See the consolidated [LICENSE](LICENSE), [vendored RSL-RL license](source/rsl_rl/LICENSE), and [license notices](docs/licenses/)

## 📚 Citation

If you find our work helpful, please cite:

```bibtex
@INPROCEEDINGS{WuT-RSS-26,
    AUTHOR    = {Tianyang Wu AND Hanwei Guo AND Yuhang Wang AND Junshu Yang AND Xinyang Sui AND Jiayi Xie AND Xingyu Chen AND Zeyang Liu AND Xuguang Lan},
    TITLE     = {{Toward Reliable Sim-to-Real Predictability for MoE-based Robust Quadrupedal Locomotion}},
    BOOKTITLE = {Proceedings of Robotics: Science and Systems},
    YEAR      = {2026},
    ADDRESS   = {Sydney, Australia},
    MONTH     = {July},
    DOI       = {10.15607/RSS.2026.XXII.156}
}
```

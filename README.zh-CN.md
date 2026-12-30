<div align="center">
  <h1>Go2 RL Lab</h1>
  <p><strong>基于 Isaac Lab 的 Unitree Go2 高速灵巧速度运动控制<br><a href="https://github.com/wty-yy/go2_rl_lab/tree/gym">（原 go2_rl_gym 分支）</a></strong></p>
  <p>
    <a href="https://github.com/isaac-sim/IsaacLab/releases/tag/v3.0.0"><img height="20" src="https://img.shields.io/badge/Isaac%20Lab-3.0-silver.svg" alt="Isaac Lab 3.0"></a>&nbsp;
    <a href="https://swanlab.cn/@wty-yy/go2-rl-lab/v1/lxqfax/overview"><img height="20" src="https://raw.githubusercontent.com/SwanHubX/assets/main/badge1.svg" alt="SwanLab"></a>&nbsp;
    <a href="LICENSE"><img height="20" src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
  </p>
  <p><a href="README.md">🌎 English</a>&nbsp;&nbsp;·&nbsp;&nbsp;<strong>🇨🇳 中文</strong>&nbsp;&nbsp;|&nbsp;&nbsp;<a href="https://www.roboticsproceedings.org/rss22/p156.pdf">📄 Paper [RSS 2026]</a></p>
</div>

📢 `go2_rl_gym` 正式更名为 `go2_rl_lab`，基于 **Isaac Lab 3.0 / Isaac Sim 6.2** 构建，物理后端切换为 **Newton MJWarp**，并做大量改进，更新说明见 [from_gym_to_lab.zh-CN.md](docs/from_gym_to_lab.zh-CN.md)

<table width="100%">
  <thead>
    <tr>
      <th width="33%" align="center"><div align="center">IsaacSim</div></th>
      <th width="33%" align="center"><div align="center">MuJoCo</div></th>
      <th width="33%" align="center"><div align="center">真机</div></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><img width="100%" alt="Kit 演示" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/sim/play_isaaclab_encoded.gif" /></td>
      <td align="center"><img width="100%" alt="MuJoCo 演示" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/sim/python_mujoco_encoded.gif" /></td>
      <td align="center"><img width="100%" alt="真机楼梯演示" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/real/forward_stairs_DJI_20261017144009_0111_D_encoded.gif" /></td>
    </tr>
  </tbody>
</table>

<table width="100%">
  <thead>
    <tr>
      <th width="50%" align="center"><div align="center">3.5m/s前进与4.4m/s后退</div></th>
      <th width="50%" align="center"><div align="center">奔跑俯视</div></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><img width="100%" alt="真机前进与后退" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/real/forward_backward_1x_then_0.5x.gif" /></td>
      <td align="center"><img width="100%" alt="真机快速奔跑" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/real/overlook_fastrun_DJI_20261017143527_0110_D_encoded.gif" /></td>
    </tr>
  </tbody>
</table>

<table width="100%">
  <thead>
    <tr>
      <th width="50%" align="center"><div align="center">斜坡</div></th>
      <th width="50%" align="center"><div align="center">楼梯间</div></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><img width="100%" alt="真机斜坡行走" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/real/slope_DJI_20261017142100_0108_D_encoded.gif" /></td>
      <td align="center"><img width="100%" alt="真机楼梯间行走" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/real/stairwell_DJI_20261017145051_0117_D_encoded.gif" /></td>
    </tr>
  </tbody>
</table>

## 📦 安装

环境要求：Linux、NVIDIA GPU、Python 3.12、Isaac Sim 6.2 和 Isaac Lab 3.0

环境安装包含两种方式：Docker容器和uv环境安装

<details>
<summary><strong>（方法一）Docker 容器环境</strong></summary>

已配置的 Docker 镜像为 [wtyyy/isaaclab:3.0.0](https://hub.docker.com/r/wtyyy/isaaclab)。使用 `source/rsl_rl` 中的项目版 RSL-RL `3.3.0`

> 如果当前宿主机用户为 root，请参考 [Docker Hub 中的容器启动方法](https://hub.docker.com/repository/docker/wtyyy/isaaclab/general)。

```bash
# 宿主机：启动 Isaac Lab 3.0 运行环境，后续项目命令均在容器内执行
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

将 `/path/to/Coding` 替换为宿主机上你的实际代码存放目录

</details>

<details>
<summary><strong>（方法二）uv 环境安装</strong></summary>

```bash
uv venv ~/go2-rl-lab-env --python 3.12 --seed --prompt go2-rl-lab  # ~/go2-rl-lab-env 下创建虚拟环境
source ~/go2-rl-lab-env/bin/activate  # 激活虚拟环境
uv pip install "torch==2.11.0" "torchvision==0.26.0" --index-url "https://download.pytorch.org/whl/cu128"  # pytorch
uv pip install --prerelease="allow" --index-strategy unsafe-best-match "isaaclab[isaacsim,all]==3.0.0" --extra-index-url https://pypi.nvidia.com  # isaaclab
```

</details>

完成环境安装后安装本仓库

```bash
# 克隆该分支并获取内置 Go2 USD 资源
sudo apt update && sudo apt install -y git-lfs

cd /home/user/Coding  # 容器路径；宿主机安装时替换为实际路径
git clone --branch lab3.0 https://github.com/wty-yy/go2_rl_lab.git
cd go2_rl_lab
git lfs pull

# 安装可编辑的 go2_rl_lab、本地 rsl_rl 及录像依赖，并自动生成 VS Code 配置
./go2_rl_lab.sh --install

# 列出已注册任务
./go2_rl_lab.sh --list
```

## 🛠️ 使用指南

### 🚀 1. 训练

```bash
# 混合地形 MoE-CTS；默认使用 Newton MuJoCo-Warp，关闭可视化
./go2_rl_lab.sh --train --task go2-mixed-moe-cts

# 从同一任务的检查点恢复训练
./go2_rl_lab.sh --train --task go2-mixed-moe-cts --resume --checkpoint /path/to/model_500.pt

# 分布式训练：每块可见 GPU 启动一个 worker，num_envs在分布式中为每个 worker 的环境数量
CUDA_VISIBLE_DEVICES=0,1 ./go2_rl_lab.sh --train-distributed --task go2-mixed-moe-cts --num_envs 4096
```

常用cli参数：

- `--task TASK`：必填任务 ID，无默认值，可选 `{go2-stairs-vision, go2-mixed-moe-cts, go2-mixed, go2-flat}`
- `--physics {newton_mjwarp,isaacsim_physx}`：物理后端，默认 Newton MuJoCo-Warp
- `--viz NAME`：选择可视化器，例如 `newton_gl`、`rerun` 或 `kit`；默认关闭可视化
- `--num_envs N`、`--max_iterations N`、`--seed N`：环境数量、学习迭代次数和随机种子；视觉任务默认使用 1024 个环境，其余任务默认使用 16384 个环境
- `--experiment_name NAME`、`--run_name NAME`：实验目录和运行名称后缀
- `--resume`、`--load_run RUN`、`--checkpoint PATH`：检查点加载选项
- `--logger {tensorboard,wandb,swanlab}`、`--log_project_name NAME`：训练日志器和远端项目，需安装对应的可选客户端（默认为tensorboard）
- `--robogauge`、`--robogauge_port PORT`：异步评估和服务端端口

使用 `./go2_rl_lab.sh --train -h` 查看全部选项。检查点路径为 `logs/rsl_rl/<experiment_name>/<timestamp>_<run_name>/model_<iteration>.pt`

检查点从 0 开始编号。从 `model_500.pt` 恢复时，下一轮编号为 501。若指定 `--max_iterations 100`，最后保存 `model_600.pt`。速度和奖励课程按已完成轮数恢复，机器人从新回合开始。

无界面训练时，可以在 TensorBoard 查看记录日志的进程所采集的指标。

- `Tracking/linear_xy_mps` 和 `Tracking/yaw_radps` 分别为水平速度误差向量模长的均值和偏航角速度绝对误差的均值，在重置和重新采样指令之前计算。
- `Feet/<组>/<脚>/` 按教师、学生（普通 PPO 为 `all`）和 FL、FR、RL、RR 分组。以 50 Hz 采样，足端合力超过 1 N 视为接触。统计完整且至少两帧的腾空次数 `swings`、平均腾空时长 `air_time_s` 和每次腾空的峰值间隙均值 `peak_clearance_m`。接触时记录球底水平滑速估计 `slip_mps` 和平均间隙 `stance_gap_m`，另记接触帧比例 `contact_fraction`。间隙取球底相对最近地形扫描点的垂直距离，台阶边缘可能有误差。无有效样本时省略对应均值。
- `Terrain/<地形名>/episodes` 按起始地形统计每个日志窗口内完成的回合数。由于训练会随机设置首回合进度，统计跳过每个机器人的第一个回合。有完整回合时，`survival_rate` 表示未摔倒且无数值异常地撑到时限的比例，`fall_rate` 表示机身碰撞或倾角超限的比例，`invalid_rate` 表示观测或奖励出现非有限值的比例。数值异常优先于摔倒归类。判断速度跟踪效果时应同时查看误差指标。

在训练命令后加上 `--num_envs 8192 agent.num_steps_per_env=12`，即可使用 8192 个环境，每个环境每轮采样 12 步。速度指令课程会自动按每轮采样步数换算进度。

#### 训练时的机身离地高度

所有任务的线速度跟踪、角速度跟踪、Trot 和对角同步奖励均乘以 `0.1 + 0.9 * clamp(h / H, 0, 1)^2`。其中 `h` 为机身原点相对前后 ±0.20 m、左右 ±0.15 m 范围内平均地面的高度。平地达到 0.35 m、楼梯达到 0.29 m 即可获得完整奖励，继续升高不会加分。各项惩罚保持原值。TensorBoard 的 `Terrain/<地形名>/base_clearance_m` 按起始地形记录平均离地高度。策略观测和部署接口保持不变。

#### 航向与横向跟踪

所有任务默认启用 17 项环境奖励。平地和上下楼梯均使用两项横向惩罚。`lateral_velocity_error_l2` 对机身坐标系下的横向速度误差平方施加 -1.5 的权重。`lateral_path_error_l2` 对机身到指令直线或圆弧的水平距离（米）的平方施加 -1.5 的权重。每个环境在重置、指令重采样或实际指令变化后，以首次测得的位姿为新路径起点。站立和原地转向时不计算路径偏移惩罚。

`heading_error_exp` 的权重为 +1.5，按 `exp(-(航向角误差 / 0.15)^2)` 计分，角度误差按最短方向折算为弧度。重置后以首次测得的航向为参考，连续零偏航角速度指令之间保持参考航向。重采样进入或退出转弯时，以当前航向重新建立参考，转弯期间按指令偏航角速度积分更新。该奖励使用仿真状态，不增加策略观测。

#### 大腿姿态与支撑脚防滑

以下两项在站立和运动时都生效。

- `thigh_posture` 的权重为 -0.3。四个大腿关节相对默认角度的绝对偏差在平地允许 0.55 rad，在楼梯允许 0.75 rad，仅对超出部分求平方和。
- `feet_slip` 的权重为 -0.2。竖直接触力超过 1 N 时，按足底接触点估算水平滑速，每足最高计 0.5 m/s，取平方后求和。

#### 足端接触步态奖励

所有任务默认启用以下三项，按机身当前位置选择权重。`go2-flat` 和地形网格外的平地使用平地权重。前进速度指令不超过 0.15 m/s 时关闭，0.15～0.30 m/s 之间线性增强，达到 0.30 m/s 后使用完整权重。

| 奖励项 | 平地 | 上楼梯 | 下楼梯 |
| --- | ---: | ---: | ---: |
| `trot_gait_reward` | +0.8 | +0.4 | +0.5 |
| `diagonal_sync_reward` | +0.4 | +0.2 | +0.25 |
| `bound_penalty` | -1.0 | -0.4 | -0.6 |

对角同步奖励按支撑状态逐步给分。三足支撑得 25%，仅一对对角足支撑得 100%，同一对最多计 0.30 秒。符合交替节奏时额外获得 Trot 奖励。

足端合力超过 1 N 视为接触，连续两帧确认状态变化。两组对角腿交替支撑的间隔在 0.10～0.50 秒之间时，当前对角支撑最多获得 0.30 秒的奖励。仅前腿或仅后腿成对支撑时受罚。训练日志在 `Episode_Reward/` 下分别记录三项，无需开启 AMP。

#### AMP 仿生步态训练

所有任务均可用 `--gait_amp` 启用对抗式动作先验。判别器将连续八帧的四足相对高度与程序生成的四拍慢走和对角小跑进行比较。0.5 m/s 时，前后足参考抬升均约为 45 毫米。该值是合成参考目标，项目未附带动捕数据。

```bash
./go2_rl_lab.sh --train --task go2-mixed-moe-cts --viz none --logger tensorboard --gait_amp --gait_amp_weight 0.6
```

启用后，平地普通指令中有 35% 用于 0.25–1.0 m/s 直行，受当前课程范围限制。站立和极限指令的采样概率保持不变。步态奖励仅用于平地前行速度指令 0.2–1.2 m/s、横向速度绝对值不超过 0.25 m/s、偏航角速度绝对值不超过 0.5 rad/s 的场景，默认上限为每秒 0.6。

微调同任务策略时追加 `--resume --checkpoint /path/to/model_N.pt`，恢复训练时再次指定步态参数。旧检查点会新建判别器。回放无需额外参数。观察 `AMP/active_fraction`、`AMP/style` 和 `AMP/discriminator_loss`，同时在相同指令下对比各足抬升、滑移和速度跟踪。

#### Go2 增强域随机化

所有训练任务均可通过 `--dr_profile enhanced` 启用增强配置。新训练和续训时，`go2-stairs-vision` 默认使用 `enhanced`，其他任务默认使用 `baseline`。可用 `--dr_profile baseline` 关闭增强动力学随机化。新配置只影响新启动的训练。未指定运行名称时，增强训练的日志目录会带有 `dr_enhanced` 后缀。

```bash
./go2_rl_lab.sh --train --task go2-mixed-moe-cts --num_envs 8192 --max_iterations 60000 --viz none --logger tensorboard --dr_profile enhanced
```

以下范围是仿真实验初值，尚未用实机数据标定。参数集中在 [domain_randomization.py](source/go2_rl_lab/go2_rl_lab/tasks/mixed/domain_randomization.py)，最终配置保存在运行目录的 `params/env.yaml`。

- 初始化时机身质量加上 ±1.5 kg 范围内的均匀扰动，其他刚体仍独立缩放至 90%～110%，惯性张量同步缩放。每次重置时 Kp 和 Kd 分别在 20～30 和 0.4～0.6 之间采样。
- 每个环境的每个关节在初始化时独立采样输出倍率 0.85～1.15、库仑摩擦 0.01～0.15 N·m、黏性摩擦系数 0～0.02 N·m·s/rad 以及关节附加惯量 0.008～0.012 kg·m²。倍率作用于限幅后的驱动力矩，再扣除摩擦。物理引擎的关节摩擦置零，保留接触材质随机化。
- 每次重置时，`policy` 和 `single_obs` 内的角速度、投影重力、关节位置和速度分别独立采样 0 或 1 个控制步的延迟，默认对应 0 或 20 ms。该延迟与原有动作延迟叠加。指令、上一动作和 Critic 观测保持原设置。

#### 📋 任务

通过 `./go2_rl_lab.sh --list` 可列出所有注册任务：

| 任务 ID | 算法 | 地形与指令 |
| --- | --- | --- |
| `go2-mixed` | PPO | 训练时分阶段调整平地和上下楼梯的环境占比，按地形限制速度，使用指令课程。默认回放每种地形各一列。 |
| `go2-mixed-moe-cts` | MoE-CTS | 同一混合地形环境；特权教师和八专家学生，教师与学生环境按 3:1 划分 |
| `go2-stairs-vision` | 视觉 MoE-CTS | 沿用混合地形课程，学生融合前视深度与本体观测 |
| `go2-flat` | PPO | 平地及完整 mixed 奖励；固定 `v_x/v_y ∈ [-1, 1] m/s`、`yaw_rate ∈ [-2, 2] rad/s`，无指令范围课程 |

#### 感控融合上下楼梯

[视觉学生网络](source/go2_rl_lab/go2_rl_lab/vision) 移植了 [Parkour MJLab](docs/licenses/parkour-mjlab-notice.txt) 的 Go2 PIE 深度处理、卷积网络和两层 Transformer。网络融合 8 帧深度和 10 帧本体观测，预测 32 维 MoE 隐变量的修正量。师生继续共享 Actor 和 Critic，环境按 3:1 划分。学生通过隐变量蒸馏和前方 9 × 11 高度图重建学习。TensorBoard 中的 `Loss/vision_height_loss` 已乘以 0.01 权重。高度图只用于监督学生训练。该实现沿用前馈式 CTS 和帧历史，无需安装 MJLab 或加载 PIE 权重。

`--init_proprio` 接收 `go2-mixed-moe-cts` 的完整训练检查点。视觉修正量初始化为零，优化器和课程从头开始。省略该参数可从零训练。续训视觉模型时改用 `--resume --checkpoint /path/to/vision/model_N.pt`。当前单输入 RoboGauge 评估器不支持视觉任务。

`--init_pie` 可从 Go2 PIE 训练检查点载入深度卷积网络、深度特征归一化层和两层注意力模块。PIE 的本体缩放、循环状态、Actor 和 Critic 不参与载入。没有兼容权重时可省略 `--init_pie`。两个初始化选项都只用于新建训练。

新训练的 `go2-stairs-vision` 默认使用 36 × 64 的完整地形深度图。共享 CNN 分别处理缩小一半的全景和原来的 18 × 32 下方中央区域。80 个视觉特征分别编码标称相机射线方向和视图来源，两层 Transformer 均使用四头注意力。保留高度图监督，与其他任务共用 17 项奖励。相机只查询地形，本配置不训练避障。

训练默认开启 `env.observations.depth.front_depth.params.enhanced_dr=true`，独立于动力学随机化。基础增强项包括安装位置偏移（各轴 ±2 cm）、水平视场角偏差（±3°）、延迟（0～4 个控制步）、深度比例误差（±2%）、无效像素与丢帧（各 0～5%）及局部空洞（每帧概率 20%）。全视野版本另加垂直视场角偏差（±2°）、主点偏移（各轴 ±1 个虚拟像素）、0.15 m 近距盲区、台阶边缘混合深度和随距离增加的噪声。噪声标准差为 σ × (1 + 0.2 Z²)，σ 在 0～0.02 m 之间，Z 以米计。正常接收时每个控制步有 1% 的概率连续复用上一帧 2～4 步。设为 `enhanced_dr=false` 可只保留基本安装误差和延迟。回放默认使用标称相机。

从头训练旧裁剪版本可追加 `env.observations.depth.front_depth.params.spatial=false`。续训和回放按检查点自动选择架构，旧视觉模型续训仍使用原编码器。启用新架构需要新建训练。续训时请重复非默认随机化参数。新相机的射线数为原来的四倍，显存不足时可降低 `--num_envs`。

已有训练好的控制器时，可加 `--vision_only` 冻结原有 Teacher、Actor、Critic 和学生 MoE，仅使用学生环境更新新加的融合分支。续训时保留该选项可继续蒸馏，去掉可切换为 PPO 和学生联合更新。两种模式共用视觉检查点。以下示例只训练融合分支。

将下方 MuJoCo 示例中的 XML 和速度选项替换为 `--step-height-cm 15 --command 1.2 0 0 --no-joystick`，可在启动时指定阶高和速度。楼梯宽 3 m，踏面深 30 cm，上下各 16 阶。阶高设为 0 可切换到平地。指定阶高时请省略 `--terrain` 和 `--xml`。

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

示例适用于已经能走楼梯的本体模型。初始难度为 0～7 级，上楼 40%、下楼 40%、平地 20%。省略三个 `env.*` 参数即可使用下方的默认课程。续训时需再次指定所需的覆盖参数。

将 `--viz none --export_only` 换成 `--viz newton_gl` 可在 Isaac Lab 中回放。MuJoCo 示例为 15 cm 台阶，上下各 16 阶。深度预览中越亮表示越远。无窗口运行时请去掉 `--show-depth`。

地形相机位于机身坐标系 (0.345, 0, 0.07) m，向下俯视 20°。安装角随机化为滚转和偏航 ±2°、俯仰 ±10°。基本模式下位置偏移为 ±1 cm，延迟为 0～1 个控制步。TorchScript 在 50 Hz 下接收 45 维本体观测和沿模型内置方向测得的射线长度（米）。ONNX 接收 450 维本体历史和距当前 35、30、…、0 个控制步的 8 帧光轴深度。历史不足时重复首帧，重置时清空两种历史。

- 全视野模型使用 2304 条射线，ONNX 深度形状为 `[1,8,36,64]`。3 × 3 高斯滤波仅使用有效光轴深度并重新归一化权重，无效或超出量程的像素保留为零。有效深度以米计，经 `clamp(round(Z / 4.0 * 255), 1, 255)` 量化后除以 255。
- 旧模型使用第 18～35 行、第 16～47 列的 576 条射线，最大光轴深度 2.5 m，ONNX 深度形状为 `[1,8,18,32]`。现有 `h1228` 实机包使用旧输入，全视野模型需要适配相机预处理。

#### 楼梯课程

混合地形任务均从 0～1 级开始。11 级台阶高度的分界值为 5、7、9、11、13、15、16、17、18、20、22、25 cm。最高级按 0.5 cm 分辨率采样，包含 25 cm。踏面宽度配置固定为 0.31 m。平地不参与升降级。

| 起始迭代 | 平地 | 上楼梯 | 下楼梯 |
| --- | ---: | ---: | ---: |
| 0 | 80% | 10% | 10% |
| 3,000 | 60% | 20% | 20% |
| 6,000 | 40% | 30% | 30% |
| 10,000 | 20% | 40% | 40% |
| 20,000 | 10% | 45% | 45% |

地形网格固定，课程在机器人下一次重置时按上表调整出生地形，实际数量取整。续训按恢复的迭代数选择阶段。转入楼梯的环境重新累计通过记录。TensorBoard 的 `Terrain_Levels/<地形名>/fraction` 记录当前分配占比。回放和独立平地任务不切换地形。

| 起始迭代 | 前后速度 (m/s) | 横向速度 (m/s) | 偏航角速度 (rad/s) |
| --- | --- | --- | --- |
| 0 | 0.2～0.4 | ±0.05 | ±0.1 |
| 2,000 | 0.2～0.6 | ±0.1 | ±0.2 |
| 5,000 | 0.1～0.8 | ±0.2 | ±0.3 |
| 10,000 | 0.1～1.0 | ±0.3 | ±0.5 |
| 20,000 | -0.2～1.0 | ±0.3 | ±0.6 |

- 上楼梯时偏航角速度限制为 ±0.5 rad/s。下楼梯时前进速度上限为 0.7 m/s，横向速度和偏航角速度分别限制为 ±0.2 m/s 和 ±0.4 rad/s。保留停车采样，关闭极限速度采样。默认回放在平地和上楼梯时以 1.0 m/s 前进，下楼梯时以 0.7 m/s 前进。
- 每个环境跳过首回合。成功要求曾到达楼梯区外缘（相对中心任一水平轴位移绝对值至少 4 m）、无失败终止地撑到时限，且全回合机身前向速度平均绝对误差低于 0.3 m/s。最近 5 回合至少成功 4 次且本次成功则升级，至多成功 1 次且本次失败则降级。每次升降判定触发后重新累计。
- 所有任务均停用 `lin_vel_z_l2` 和 `base_height_l2` 及其权重课程。其他奖励保留。

#### 📊 RoboGauge 评估

[RoboGauge](https://github.com/wty-yy/RoboGauge) 可在训练期间异步评估导出策略，评估结果如下表所示

| Model | Score | Tracking | Safety | Quality | Level | Download |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| go2_mixed_moe_cts (Lab) | **0.6930** | **0.7004** | 0.7818 | **0.7818** | **8.40** | [ckpt](https://huggingface.co/wty-yy/go2_rl_gym_data/tree/main/go2_rl_lab/2026-10-13_15-35-09_mixed1.3.2resume_82.5k_0.6929) |
| go2_moe_cts (Gym) | 0.6713 | 0.6669 | **0.7857** | 0.7392 | 7.85 | [ckpt](https://huggingface.co/wty-yy/go2_rl_gym_data/tree/main/go2_moe_cts_137000_0.6713) |
| [CTS](https://arxiv.org/pdf/2405.10830) vanilla | 0.5786 | 0.5755 | 0.7066 | 0.6624 | 6.83 | [ckpt](https://huggingface.co/wty-yy/go2_rl_gym_data/tree/main/go2_cts_vanilla2_103.5k_0.5786) |
| [HIM](https://arxiv.org/abs/2312.11460) | 0.5379 | 0.5453 | 0.6476 | 0.6050 | 6.19 | [ckpt](https://huggingface.co/wty-yy/go2_rl_gym_data/blob/main/go2_him_21k_0.5379.pt) |
| [DreamWaQ](https://arxiv.org/abs/2301.10602) | 0.5054 | 0.5105 | 0.6149 | 0.5730 | 5.74 | [ckpt](https://huggingface.co/wty-yy/go2_rl_gym_data/blob/main/go2_dwaq_119.5k_0.5054.pt) |

<details>
<summary><strong>RoboGauge 安装与启动</strong></summary>

在训练环境安装客户端，并在 RoboGauge 环境启动服务端：

```bash
# RoboGauge 仓库：安装客户端和完整评估运行环境
git clone https://github.com/wty-yy/RoboGauge.git
cd RoboGauge
pip install -e .
./robogauge.sh --install

# 终端1，启动服务端，指定端口和进程数
./robogauge.sh --server --port 9973 --num-processes 30

# 终端2，Go2 RL Lab 仓库，使用与服务端一致的端口
cd go2_rl_lab
./go2_rl_lab.sh --train --task go2-mixed-moe-cts \
  --robogauge --robogauge_port 9973
```

客户端连接 `127.0.0.1`，因此服务端和训练进程需共享主机或网络命名空间。资源有限时可减小 `--num-processes`。评估文件保存在运行目录的 `jit_models/policy_jit_<iteration>.pt` 和 `robogauge_results/results_<iteration>.yaml`，标量分数记录在训练日志的 `RoboGauge/` 下

</details>

### 🎬 2. 回放

```bash
# 加载检查点、导出策略并可视化回放
./go2_rl_lab.sh --play --task go2-mixed-moe-cts --checkpoint /path/to/model_500.pt --viz rerun

# 为并发 Rerun 会话指定独立端口
./go2_rl_lab.sh --play --task go2-mixed-moe-cts --checkpoint /path/to/model_500.pt --viz rerun --rerun-web-port 9091 --rerun-grpc-port 9092
```

项目脚本在列出任务、训练和回放时优先加载当前仓库的代码，即使环境中已安装另一个副本。混合任务回放启动时会打印地形名称，默认仅显示 `stairs_up`、`stairs_down`、`flat` 各一列。使用 `--num_envs 30` 可覆盖全部十级。

- 未指定 `--checkpoint` 时，加载实验目录中最新的匹配检查点
- 可视化选项包括 `newton_gl`、`rerun`、`viser`、`kit`、`newton_rtx` 和 `none`（多个可视化器使用逗号分隔）

#### 💾 策略导出

回放在所选检查点目录的 `exported/` 子目录中生成：

- `policy.pt`：接收 45 维单帧观测、在内部维护十帧历史的有状态 TorchScript actor
- `policy.onnx`：接收展平观测历史的 actor
- `config.yaml`：观测、动作、指令、控制器和检查点元数据

#### 🎥 可视化效果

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
      <td align="center"><img width="100%" alt="Kit 可视化效果" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/sim/play_isaaclab_encoded.gif" /></td>
      <td align="center"><img width="100%" alt="Rerun 可视化效果" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/sim/play_rerun_encoded.gif" /></td>
      <td align="center"><img width="100%" alt="Newton 可视化效果" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/sim/play_newton_encoded.gif" /></td>
    </tr>
  </tbody>
</table>

### 🕹️ 3. Sim2Sim（MuJoCo）

`--deploy-mujoco` 会检查当前 Python 环境，自动安装 MuJoCo、手柄和录像依赖。若检测到可用手柄，将使用手柄输入指令

```bash
# 使用固定速度指令运行导出策略
./go2_rl_lab.sh --deploy-mujoco --policy /path/to/exported/policy.pt --terrain stairs
```

[`deploy/deploy_mujoco/config.yaml`](deploy/deploy_mujoco/config.yaml) 中进行配置，可选场景：`flat`、`stairs`、`cross_slope`、`cross_stairs` 和 `race_track`

<p align="center">
  <img width="50%" alt="MuJoCo 部署演示" src="https://raw.githubusercontent.com/wty-yy/picture-bed/master/go2_rl_lab/sim/python_mujoco_encoded.gif" />
</p>

### 🤖 4. Sim2Real

真机部署使用 C++，代码与使用说明见 [unitree_cpp_deploy - go2 branch](https://github.com/wty-yy/unitree_cpp_deploy/tree/go2)

## 🧩 框架

```text
.
├── go2_rl_lab.sh                # 统一命令入口
├── scripts/rsl_rl/              # 训练、回放与可视化
├── source/
│   ├── go2_rl_lab/go2_rl_lab/
│   │   ├── tasks/               # 任务、环境与算法配置
│   │   ├── cmd_utils/           # 速度指令与课程
│   │   ├── assets/              # Go2 资源与电机模型
│   │   └── physics/             # Newton 物理扩展
│   └── rsl_rl/rsl_rl/           # PPO、MoE-CTS 与策略导出
└── deploy/deploy_mujoco/        # MuJoCo 推理与场景
```

## 🎉 致谢

- [Unitree RL Lab](https://github.com/unitreerobotics/unitree_rl_lab)：项目基础和机器人训练结构
- [Isaac Lab](https://github.com/isaac-sim/IsaacLab)：仿真与环境框架
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl)：强化学习基础设施
- [Go2 RL Gym](https://github.com/wty-yy/go2_rl_lab/tree/gym)：速度基线和 MuJoCo 部署参考
- [Go2 RL RobotLab](https://github.com/wertyuilife2/go2_rl_robotlab)：运动控制配置参考
- [RoboGauge](https://github.com/wty-yy/RoboGauge)：策略评估
- [MuJoCo](https://github.com/google-deepmind/mujoco)：独立仿真

## 📄 许可证

项目自有代码采用 [MIT License](LICENSE)，版权归 2026 Tianyang Wu。第三方代码保留原有条款：

- Unitree RL Lab 衍生代码采用 Apache 2.0
- Isaac Lab 及原始 RSL-RL 代码采用 BSD 3-Clause
- MuJoCo 部署保留 [Go2 RL Gym 声明](docs/licenses/go2-rl-gym-license.txt)
- Go2 USD 资源来自 [Unitree 模型数据集](https://huggingface.co/datasets/unitreerobotics/unitree_model)

完整条款见合并后的 [LICENSE](LICENSE)、[内置 RSL-RL 许可证](source/rsl_rl/LICENSE) 和 [许可证声明](docs/licenses/)

## 📚 引用

如果我们的工作对你有所帮助，请引用：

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

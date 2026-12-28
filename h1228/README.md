# Go2 楼梯视觉 Student · DR V1 · 20000 轮

本包提供离线推理和接入接口。来源为 model_19999.pt。config.yaml 为训练和导出记录，其中的原检查点路径仅供追溯。运行不需要 Isaac Lab、训练工程或 Teacher。脚本不发送电机指令，也不启动相机。

## 离线验证

解压后进入本目录，使用与目标计算平台匹配的 PyTorch。requirements.txt 列出最低限度的依赖名称。本机验证环境为 Python 3.12、PyTorch 2.11.0 CPU 推理、NumPy 2.3.1、PyYAML 6.0.3。

```bash
sha256sum -c SHA256SUMS
python adapter.py
```

reference.npz 是合成输入和预期输出，包含人为打乱的关节顺序，只用于离线检查。切勿用它驱动实机。自检用 80 帧数据重复两次，覆盖首次填充、缓存滚动与重置。

## 接入现有控制器

使用 adapter.Student(joint_names) 创建独立实例。joint_names 按实际状态数组顺序列出 interface.yaml 中的 12 个名字。先核对每个电机 ID、零位、方向和单位，适配器只负责重排。预热后以及每次重新开始前调用 student.reset()。每个 20 ms 策略周期只调用一次 step。输入均为同一时刻的数据。

```python
from adapter import Student, sample_rectified
student = Student(joint_names)
student.reset()
# 每个周期，用已校准、校时和验证有效的传感器数据
z_m = sample_rectified(depth_raw, fx, fy, cx, cy, metres_per_unit)
q_reference = student.step(gyro, quat_wxyz, command, q, dq, z_m)
```

- gyro 为机身角速度 rad/s，quat_wxyz 为机身到世界的单位四元数，世界 Z 向上。机身坐标前、左、上为正。IMU 与 base 有旋转差时须先转换。
- command 为原始机身速度 [vx, vy, yaw_rate]，单位 m/s、m/s、rad/s。仿真测试的 1.2 m/s 超出训练末段前进指令上限 1.0 m/s，包中未设置自动前进指令。
- q、dq 为 12 个关节的 rad 和 rad/s。返回值是与输入关节顺序相同的参考位置 rad。不要再次加偏置或缩放。interface.yaml 的 simulation_only 仅记录仿真参数。action_clip 不是硬件保护限值。

## 深度接入

从深度流获取已去畸变的光轴深度及当前分辨率下的内参，使用设备给出的每单位米数。sample_rectified 仅适用于相机姿态与训练一致的针孔深度图，按内参最近邻采样。训练光心在 base 的 (0.345, 0, 0.07) m，向下 20°。照片估值不能替代实测。若位姿不同，需先用标定的外参将点云重投影至虚拟相机并处理遮挡。可直接传入虚拟 36×64 光轴深度图的 [18:36,16:48] 区域（米）作为 z_m。无效像素用零。不要重复滤波或归一化。

## 模型接口

- policy.pt 接收 float32 [1,45] 和 [1,576]。前者依次为角速度 ×0.25、重力投影、指令 ×[0.5,1,1]、关节位置减默认角、关节速度 ×0.05、上一帧动作。后者为米制射线长度，负值表示无命中。adapter.py 已处理这些转换。TorchScript 内部维护历史，输出 [1,12]。参考位置为默认角加 0.25 倍动作。
- policy.onnx 为可选无状态模型，使用 obs [1,450] 和 depth [1,8,18,32]。按上述六组各自从旧到新拼接 10 帧，再串联，初始空位补零。深度无效值填 2.5 m，截断到 2.5 m，3×3 高斯模糊（sigma=1，反射边界），除以 2.5 乘 255 取整再除以 255。按 [35,30,25,20,15,10,5,0] 步取历史，不足时复制首帧。均用 float32。

## 尚需对接

本包未接入实机 SDK、相机驱动、控制权管理或急停。先禁用电机输出核验采集、时间戳、关节方向和推理时延。外部控制器须处理限位、变化率、保护停机和恢复逻辑。传感器过期、深度覆盖不足、数据异常或超时应交由保护逻辑处理。避免复用过期目标。未做实机验证。

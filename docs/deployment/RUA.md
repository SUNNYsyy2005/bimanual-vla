# Piper Fast-RUA 预览与右臂单步执行

## 统一客户端

在 `feat/rua` 工作树根目录运行 `bin/bimanual-vla collect-gui`，打开 **Model inference → Model**。切换前先停止推理、回放或 VR，断开已连接的设备并应用或重置设备草稿。切换后 **Allow execution** 自动取消勾选。

| 模式 | 使用方法 | 真机控制 |
| --- | --- | --- |
| Remote VLA | 填写原有策略服务的主机、端口和指令 | 保留原有控制和 RECAP |
| Local ACT | 在 Devices 选双臂，配置顶视和双腕相机。选择本地 `pretrained_model` 目录及 cuda 或 cpu | 使用本地关节策略，关闭模型端 RTC 和 RECAP |
| Remote RUA | 连接独立 Dashboard，实时取帧或使用静态图像 | 默认预览，可选右臂单步确认执行 |

ACT 优先使用 `BIMANUAL_VLA_ACT_PYTHON` 指定的解释器。采集环境名为 `quest_collection` 且同级有 `dual_arm/bin/python` 时，默认用它启动 ACT 子进程。其他情况使用当前解释器。推理环境需要 LeRobot、PyTorch 和真机依赖。

### Remote RUA 默认预览

1. 在可信内网确认地址为 `http://192.168.250.2:8092`。HTTP 明文传输，仅在信任的网络使用。填写独立 Dashboard 的用户名和密码，或清空 Username，在密码框填 API token。点击 **Connect / check status**。凭据仅在进程内使用，修改地址或用户名会清除认证。
2. 等待 **Ready**。若显示 Stopped，在 8092 网页的 Policy 页面启动 Fast-RUA，再检查状态。客户端不会启动或停止服务。
3. 用 **Open images…** 选 1–3 张 JPEG 或 PNG，或先在采集页配置相机，再点 **Snapshot**。快照只读取明确配置的相机，读取后立即释放。检查左侧图像及顺序。
4. 输入指令，例如“请描述画面中物体的相对位置”。需要工具建议时勾选 **Request tool proposals**。点击 **Send preview** 才会上传当前图像和指令，每次请求独立。
5. 左下显示回复及原始工具调用。模型可能返回错误的工具名或参数，默认预览不会解析成真机动作，也不会执行生成的代码。**Clear** 清除当前图像和回复。

### 实时相机与自动取帧

- 点击 **Start live** 打开已绑定的顶视和右腕相机。目标帧率为 30 FPS，实际上限还取决于采集页帧率和设备。预览保留最新一组画面，不持续向 Dashboard 上传视频。
- 输入指令后直接发送。每次请求等待各相机在发送后产生的新帧，超过 0.5 秒或相机间时间差超过 100 毫秒的帧组会被拒绝。左侧标有 Live 的画面持续更新，Sent 显示用于本次推理的第一路静态图。
- 右臂模式同时校验取帧前后的机械臂反馈。实时模式下可勾选 **Auto propose next**。只有本次动作成功且最终反馈通过检查后，才会复用指令自动取新帧、再请求一次建议。每一步仍需单独确认。若指令只需执行一次，请关闭该选项。
- 点击 **Stop live** 释放相机并撤销待确认的建议。打开文件或退出 RUA 页面也会关闭实时采集。需要单次采集时点 **Snapshot**。

### 可选本地 SAM3

**SAM3 target** 留空时不使用分割。填写英文物体名（例如 `red cup`）后发送，客户端在本机对第一张图像（优先顶视）进行一次分割，显示该帧的静态掩膜，并把原图和像素目标框发给 8092。目标框没有深度或机器人坐标信息。分割失败会中止本次请求，不会沿用旧掩膜。

客户端复用本机 `127.0.0.1:18300` 上的 Fast-RUA SAM3 服务。服务没有运行时，客户端会尝试用同级 Conda 环境 `rua_sam3` 和已获授权的本地权重启动。可通过环境变量指定路径。

```bash
export SAM3_CHECKPOINT_PATH=/path/to/sam3.pt
export FAST_RUA_HARNESS="$HOME/.cache/bimanual-vla/Fast-RUA-e1833be/harness"
export SAM3_PYTHON="$HOME/miniconda3/envs/rua_sam3/bin/python"
bin/bimanual-vla collect-gui
```

默认权重路径为 `$FAST_RUA_HARNESS/checkpoints/sam3.pt`。首次启动需要加载模型，实时模式会在加载完毕后取新帧。点击 **Clear** 或离开 RUA 页面会关闭由此客户端启动的服务，保留外部服务。权重缺失时清空目标即可继续使用普通 RUA。

### 右臂单步执行

仅用于 Linux 上已配置独立右臂 CAN 序列号的 Piper。请先关闭其他控制程序，确认右臂处于正常 CAN MOVE_J 模式，驱动和夹爪已使能。客户端不会自动使能、清故障或回零。请确认现场有可用的物理急停，并检查整条路径和夹爪区域。当前没有碰撞检测。

1. 连接 Dashboard 后勾选 **Right arm · single step**，点击 **Start live** 或 **Snapshot**。此模式读取已配置的顶视、右腕相机及右臂反馈。选择文件会退出执行模式。
2. 输入明确的单步指令，点 **Request right arm proposal**。模型仅可提出一次右臂基座坐标系 XYZ 相对平移（0.5–5 mm，保持姿态），或夹爪开度变化（0.1–5 mm，绝对开度比例按 91.9 mm 满量程换算）。所有数值、方向和工具名均需核对。
3. 核对本地计算的目标。点击 **Review right step…** 后再次检查设备、运动方向和工作空间。只有现场点击 **Yes** 才会发起执行。取消、改指令、切换模式或更换快照均需重新申请。快照有效期 30 秒，剩余时间不足以执行时也会拒绝。
4. **STOP** 只取消后续目标发送，已发出的目标可能继续运动。危险时使用现场物理急停。反馈超时、状态异常、跟踪偏差过大或 CAN 绑定变化会中断发送。停止后检查现场，再重新取帧。

右臂使用本地 IK、驱动限位和五次插值。关节单步变化不超过 0.045 rad，参考速度上限 0.04 rad/s，夹爪参考速度上限 3 mm/s。发送结束后检查最终反馈。模型文本、未知工具、多条调用或不合法参数均不会直接进入控制器。

## 离线工具预览

本模块直接使用 [Fast-RUA](https://github.com/roboterax/Fast-RUA/tree/e1833be87b76a24d3c88aa76b9a32e22a8a583f8/harness/src/rua_harness) 的 Robot 代理、姿态转换与返回类型。上游采用 Apache-2.0，独立安装。入口只接受本地数据和预定义工具，不执行模型生成的 Python，不连接 CAN、摄像头或推理服务。

### 运行

在本仓库根目录使用已安装 NumPy、SciPy 和 pytest 的 Conda 环境。本机已缓存下列版本。首次换机时，下面的命令会单独下载上游代码。

```bash
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate quest_collection
upstream="$HOME/.cache/bimanual-vla/Fast-RUA-e1833be"
if [ ! -d "$upstream/.git" ]; then
    git clone --filter=blob:none --sparse --no-checkout https://github.com/roboterax/Fast-RUA.git "$upstream"
    git -C "$upstream" sparse-checkout set harness/src/rua_harness
    git -C "$upstream" checkout --detach e1833be87b76a24d3c88aa76b9a32e22a8a583f8
fi
export PYTHONPATH="$upstream/harness/src${PYTHONPATH:+:$PYTHONPATH}"
python scripts/run_rua.py
python -m pytest -q tests/test_rua.py
```

默认示例使用合成初始观测。脚本每次读取 robot.state()，以最多 1 cm 的步长让两臂分别上升 3 cm，最后关闭左夹爪。正常输出含 7 条记录。反馈来自上一步的理想目标，任务指令仅作描述，决策由脚本完成。未安装上游时，测试模块会跳过。

## 回放自己的观测

把下例保存为 scenario.json，执行 `python scripts/run_rua.py scenario.json > preview.json`。工具回复输出到标准错误，JSON 轨迹输出到标准输出。示例中的单位矩阵仅供合成数据使用。

```json
{
  "instruction": "左臂向上移动 2 cm，右夹爪半开",
  "state": [0,0.25,0.2,1,0,0,0,1,0,1, 0,0.25,0.2,1,0,0,0,1,0,1],
  "world_from_base": [
    [[1,0,0,-0.3],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
    [[1,0,0,0.3],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
  ],
  "eef_from_tool": [
    [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
    [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
  ],
  "calls": [
    {"name":"state"},
    {"name":"goto","args":["left"],"kwargs":{"by":[0,0,0.02]}},
    {"name":"gripper","args":["right",0.5]},
    {"name":"state"}
  ]
}
```

- 所有双臂数据按左、右排列。state 为仓库 v3 双臂 EEF 20 维观测，每臂依次为基座下 XYZ（米）、旋转矩阵前两列（逐列展开）、绝对开度（0 关闭，1 全开）。宽度按数据约定换算，满开为 70 mm。
- 世界工具位姿等于 world_from_base × 基座下的 EEF 位姿 × eef_from_tool。使用实际记录时两臂均需提供标定值，包含工具偏移和轴向。采用上游 motion.pose 约定，世界 x 向右、y 向前、z 向上，工具 x 为接近方向，y 沿夹指连线。角度顺序为 pitch、yaw、roll，单位为度。
- trace 中 state20 为动作后的绝对观测。action14 每臂为相对上一步的基座位移（米）、左乘旋转向量（弧度）、绝对开度。每个 goto、gripper 或 home 计一步，wait(n) 计 n 步且只写一条记录。默认预算 200 步。
- Python 可通过 `PiperPreview(state, world_from_base, eef_from_tool, images={"head": rgb}).robot` 调用 task 属性及 state()、image()、goto()、gripper()、home()、wait()。RGB 为静态 H×W×3 uint8 快照，不随动作更新。home 恢复初始位姿及开度。关节反馈为空，持物状态未知。
- goto 支持 xyz 加 by、姿态和 grip。dry_run=True 只返回候选目标，不扣步数，reached=False 表示未执行。未实现 IK、碰撞检测、接触、路径规划、三维感知或真机控制。动作成功仅表示虚拟状态已更新，不能据此判断真机可达性或直接下发轨迹。

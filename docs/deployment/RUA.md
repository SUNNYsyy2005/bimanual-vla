# Piper 双臂 Fast-RUA 预览

## 统一客户端

在 `feat/rua` 工作树根目录运行 `bin/bimanual-vla collect-gui`，打开 **Model inference → Model**。切换前先停止推理、回放或 VR，断开已连接的设备并应用或重置设备草稿。切换后 **Allow execution** 自动取消勾选。

| 模式 | 使用方法 | 真机控制 |
| --- | --- | --- |
| Remote VLA | 填写原有策略服务的主机、端口和指令 | 保留原有控制和 RECAP |
| Local ACT | 在 Devices 选双臂，配置顶视和双腕相机。选择本地 `pretrained_model` 目录及 cuda 或 cpu | 使用本地关节策略，关闭模型端 RTC 和 RECAP |
| Remote RUA | 连接独立 Dashboard，发送单次图像和指令 | 只显示回复和工具建议 |

ACT 优先使用 `BIMANUAL_VLA_ACT_PYTHON` 指定的解释器。采集环境名为 `quest_collection` 且同级有 `dual_arm/bin/python` 时，默认用它启动 ACT 子进程。其他情况使用当前解释器。推理环境需要 LeRobot、PyTorch 和真机依赖。

### Remote RUA

1. 在可信内网确认地址为 `http://192.168.250.2:8092`。HTTP 明文传输，仅在信任的网络使用。填写独立 Dashboard 的用户名和密码，或清空 Username，在密码框填 API token。点击 **Connect / check status**。凭据仅在进程内使用，修改地址或用户名会清除认证。
2. 等待 **Ready**。若显示 Stopped，在 8092 网页的 Policy 页面启动 Fast-RUA，再检查状态。客户端不会启动或停止服务。
3. 用 **Open images…** 选 1–3 张 JPEG 或 PNG，或先在采集页配置相机，再点 **Camera snapshot**。快照只读取明确配置的相机，读取后立即释放。检查左侧图像及顺序。
4. 输入指令，例如“请描述画面中物体的相对位置”。需要工具建议时勾选 **Request tool proposals**。点击 **Send preview** 才会上传当前图像和指令，每次请求独立。
5. 左下显示回复及原始工具调用。模型可能返回错误的工具名或参数，客户端不会解析成真机动作，也不会执行生成的代码。**Clear** 清除当前图像和回复。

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

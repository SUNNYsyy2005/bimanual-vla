# Piper 双臂 Fast-RUA 离线预览

本模块直接使用 [Fast-RUA](https://github.com/roboterax/Fast-RUA/tree/e1833be87b76a24d3c88aa76b9a32e22a8a583f8/harness/src/rua_harness) 的 Robot 代理、姿态转换与返回类型。上游采用 Apache-2.0，独立安装。入口只接受本地数据和预定义工具，不执行模型生成的 Python，不连接 CAN、摄像头或推理服务。

## 运行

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

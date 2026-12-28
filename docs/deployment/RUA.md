# Piper Fast-RUA 预览、右臂单步与自主任务

## 统一客户端

在 `feat/rua` 工作树根目录运行 `bin/bimanual-vla collect-gui`，打开 **Model inference → Model**。切换前先停止推理、回放或 VR，断开已连接的设备并应用或重置设备草稿。切换后 **Allow execution** 自动取消勾选。

| 模式 | 使用方法 | 真机控制 |
| --- | --- | --- |
| Remote VLA | 填写原有策略服务的主机、端口和指令 | 保留原有控制和 RECAP |
| Local ACT | 在 Devices 选双臂，配置顶视和双腕相机。选择本地 `pretrained_model` 目录及 cuda 或 cpu | 使用本地关节策略，关闭模型端 RTC 和 RECAP |
| Remote RUA | 连接独立 Dashboard，实时取帧或使用静态图像 | 默认预览，可选右臂单步或实时自主任务 |

ACT 优先使用 `BIMANUAL_VLA_ACT_PYTHON` 指定的解释器。采集环境名为 `quest_collection` 且同级有 `dual_arm/bin/python` 时，默认用它启动 ACT 子进程。其他情况使用当前解释器。推理环境需要 LeRobot、PyTorch 和真机依赖。

### Remote RUA 默认预览

1. 在可信内网确认地址为 `http://192.168.250.2:8092`。HTTP 明文传输，仅在信任的网络使用。保留用户名 `root1`，密码留空，点击 **Connect / check status**。客户端优先复用会话或系统密钥环中的 Token。仅在此地址和用户名下，若无缓存或认证返回 401，客户端通过已配置免密登录的 `root1-usb` 读取独立 RUA Dashboard 的 Token。也可手填 Dashboard 用户名和密码，或清空 Username 后填入 API Token。验证通过后自动将 Token 保存到系统密钥环，密码不保存。**Forget token** 仅清除本机当前地址和账号的缓存，下次连接仍可通过 SSH 获取。
2. 等待 **Ready**。若显示 Stopped，在 8092 网页的 Policy 页面启动 Fast-RUA，再检查状态。客户端不会启动或停止服务。
3. 用 **Open images…** 选 1–3 张 JPEG 或 PNG，或先在采集页配置相机，再点 **Snapshot**。快照只读取明确配置的相机，读取后立即释放。检查左侧图像及顺序。
4. 输入指令，例如 `Place the black bowl onto the red-and-white plate.`。需要工具建议时勾选 **Tool proposals**。点击 **Send preview** 开始上传当前图像和指令。
5. 左下显示回复及原始工具调用。模型可能返回错误的工具名或参数，默认预览不会解析成真机动作，也不会执行生成的代码。**Clear** 清除当前图像和回复。

### 实时相机与自动取帧

- 点击 **Start live** 打开已绑定的顶视和右腕相机。目标帧率为 30 FPS，实际上限还取决于采集页帧率和设备。预览保留最新一组画面，不持续向 Dashboard 上传视频。
- 输入指令后直接发送。每次请求等待各相机在发送后产生的新帧，超过 0.5 秒或相机间时间差超过 100 毫秒的帧组会被拒绝。左侧标有 Live 的画面持续更新，Sent 显示用于本次推理的第一路静态图。
- 三路画面横向显示时，点击右侧小图可切换主画面。勾选 **Auto preview · 3 s** 并点击 **Send preview** 后，每次收到回复再等 3 秒自动取新帧并上传。取消勾选可停止后续请求，编辑指令或分割目标后需重新发送。预览不会执行动作。
- 右臂模式同时校验取帧前后的机械臂反馈。实时模式下可勾选 **Auto propose next**。只有本次动作成功且最终反馈通过检查后，才会复用指令自动取新帧、再请求一次建议。每一步仍需单独确认。若指令只需执行一次，请关闭该选项。
- 点击 **Stop live** 释放相机并撤销待确认的建议。打开文件或退出 RUA 页面也会关闭实时采集。需要单次采集时点 **Snapshot**。

离开 Remote RUA 页面或正常关闭客户端时，自动将 Instruction 和手动 SAM3 目标保存到本机 `~/.config/bimanual-vla/rua/prompts.json`。清空后退出会保存空值。重新打开只恢复文字，不恢复运动模式或启动任务。

### SAM3 多目标感知

- **Auto** 默认开启。首次发送时，Fast-RUA 根据指令和相机图像给出最多 6 个英文提示词及角色（Pick、Place、Object）。实时模式复用目标列表，每次在新帧上分割。编辑任务或切换模式后重新解析。
- **Manual** 跳过模型提取，输入英文物体名，用逗号分隔，例如 `black bowl, red and white plate`。手动目标均标为 Object。
- **Off** 跳过分割，适合普通场景问答或无具体物体的指令。Auto 未提取到对象时需要切换模式或改写指令。

自动目标检查使用第一路图像（优先顶视）。自主任务还能通过 robot.find 分别在两路图像上分割。同一张图只向本机 SAM3 注册一次，每个提示词最多取 8 个候选，最低分 0.5。颜色对应提示词，A1、A2 等标记区分同类实例，编号只在当前帧内有效。目标缺失、存在多个候选或不同提示词命中相同掩膜时，显示已有结果、暂停自动循环并取消动作建议。可在 Manual 中细化物体描述后重新发送。

第二次请求包含原图、同帧标注图、各目标角色与像素框。实时模式下，首次解析目标后会重新取帧用于分割和本次建议。预览和单步模式会附带当前任务最近的记录，不执行模型生成的 Python。

客户端复用本机 `127.0.0.1:18300` 上的 Fast-RUA SAM3 服务。服务没有运行时，客户端会尝试用同级 Conda 环境 `rua_sam3` 和已获授权的本地权重启动。可通过环境变量指定路径。

```bash
export SAM3_CHECKPOINT_PATH=/path/to/sam3.pt
export FAST_RUA_HARNESS="$HOME/.cache/bimanual-vla/Fast-RUA-e1833be/harness"
export SAM3_PYTHON="$HOME/miniconda3/envs/rua_sam3/bin/python"
bin/bimanual-vla collect-gui
```

默认权重路径为 `$FAST_RUA_HARNESS/checkpoints/sam3.pt`。未指定自定义权重且默认文件缺失时，首次填写目标并发送会从 [facebook/sam3](https://huggingface.co/facebook/sam3) 自动下载权重。请先在该页面获得访问权限，并在 `rua_sam3` 环境运行 `hf auth login` 登录。首次启动需要加载模型，实时模式会在加载完毕后取新帧。点击 **Clear** 或离开 RUA 页面会关闭由此客户端启动的服务，保留外部服务。权重缺失时选择 Off 即可继续使用普通 RUA。

### 右臂自主任务（实验性）

1. 应用设备配置，按下节要求检查右臂、工作区和物理急停。顶视和右腕均须有匹配右臂的 RGB-D 标定。保持现场监护。
2. 打开 Remote RUA，连接 Dashboard，点击 **Start live**，选择 **SAM3 → Auto**。保持 **Right arm · single step** 和 **Auto preview** 关闭。静态图、普通 RGB 或缺少腕部标定时不能自主运行。
3. 输入任务，点击 **Start autonomous right arm…**，核对设备和任务后确认一次。按钮独立于 **Send preview**。任务开始后每步无需确认，点击红色 **STOP** 可取消后续目标。已下发的目标可能继续运动。危险时使用物理急停。正在等待网络回复时，取消会使迟到的回复失效，页面可能需要等请求返回才能再次启动。
4. 自主模式使用官方 Fast-RUA Episode、Conversation、Kernel 和 Robot 代理。模型通过 `python` 工具在隔离进程中看图、测量、预检和提出目标，主进程负责验证、规划和执行。一次回复最多发起一次实际运动。动作结束后重新取帧，返回双视图、分割摘要和实测状态。报告完成时另取一组图像，只接受 `finish` 复核，模型判断可能有误。
5. 运动上限为 256 个目标、256 轮回复或 20 分钟，先达到者结束。任务中检测到目标丢失、歧义、反馈故障、路径阻挡或界面心跳超时，会停止后续动作。任何停止均需检查现场并手动重新启动。
6. 单独调用 `robot.look()` 时，场景变化会刷新双视图，并丢弃同一轮基于旧图的动作。执行前检测到场景变化会丢弃原路径，暂停发送动作并自动重采双相机。连续三组同步画面两两通过变化检查后，模型使用最新画面重新规划。单次等待窗口为 8 秒，连续最多重规划 6 次，超限停止。等待期间仍响应停止按钮。相机失联、设备变化、深度不足和碰撞检查失败仍直接拦截。最近一次沙箱 Python 异常只保留在本次任务的界面中。

#### 运行环境

按下方“运行”章节准备固定版本的上游 harness，在 `quest_collection` 安装项目环境依赖，含 `httpx==0.28.1`。自定义路径通过 `FAST_RUA_HARNESS` 指向含有 `src/rua_harness` 的 harness 目录。Linux 需支持 Landlock 和 seccomp。启动时检查上游工作进程的隔离状态，失败则禁止运行模型代码。Dashboard 的令牌只用于主进程请求。上游运行记录、图像和工作目录在本机临时目录内，正常退出任务时删除。无自动降级到旧动作协议的路径。

#### Fast-RUA 右臂接口对照

基准为 [Fast-RUA e1833be 的 Robot 代理](https://github.com/roboterax/Fast-RUA/blob/e1833be87b76a24d3c88aa76b9a32e22a8a583f8/harness/src/rua_harness/robot/proxy.py)。上游源码独立安装。以下对照只适用于 Remote RUA 自主模式。RoboDojo 的执行器向模拟器同时发送双臂指令，Franka 的控制器使用另一套硬件接口，二者均不直接连接 Piper。

| 功能 | 复用的上游实现 | 本机实现及限制 |
|---|---|---|
| 任务与工具 | Session、Episode、Conversation、Kernel、Robot、返回类型 | `official.py` 和 `piper_session.py` 负责 Dashboard、沙箱检查、一次一动作、停止和完成复核 |
| `goto` 终点 | `motion.ik` 的初值、误差、Solution、加权行程，`motion.pose` 的旋转与对称变换 | `piper_planner.py` 用 Piper FK 和有界最小二乘求解。普通目标精度为 0.5 mm、0.003 rad。按上游 20 mm 和 8° 筛出的近似解仅供建议，不能代替原命令执行 |
| 路线与替代目标 | `ik.swing_curve`、Driver 高度二分搜索、偏离与下沉阈值 | `piper_path.py` 和 `piper_planner.py` 实现直线、Swing 和分段建议。每个建议按模型实际收到的圆整参数重新规划。改变终点需要模型另发命令 |
| 方向记忆 | Driver 的角度显示、等价角与半转规则 | `piper_pose.py` 仅在反馈验证成功后记住方向。省略角度保留上次命令，首次使用实测姿态。对称抓取后闭爪，再次指定原偏航角附近的值时保持等价朝向。显式 roll 可指定实际朝向 |
| `state`、`task`、`gripper` | ArmStatus、TaskInfo、Grip、Move | 返回实测开度、目标开度、TCP 误差和剩余预算。夹爪独立运动。没有可靠的持物、滑落、接触力或释放传感，holding 为 None |
| `wait`、`home` | Robot 代理、Homing | wait 等待 1–200 个 40 ms 间隔后重取画面，无保持力指令。home 仅接受 right，已在起点时返回状态，否则只提出回到任务起始 TCP 的建议，不自动回零 |
| `find`、`measure`、`things` | DepthScene、DepthView、SAM3 提示解析、轮廓去重、主轴测量、支撑面分析与记录 | `piper_vision.py` 接入本地 SAM3，支持文本、单点、正负点和框。使用同帧标定与关节姿态排除机械臂表面。不同视角的可见中心相差超过 35 mm 时拒绝融合。旧掩码需重取，可用旧 Thing 重新测量。历史记录不等于当前观测 |
| `camera`、`to_world`、`to_pixel`、`image`、`look` | Camera.from_cv、双视角三角测量、overlay、Picture | 支持顶视和右腕，像素坐标为列、行。默认取对齐深度，指定 z 使用平面交点，指定 pair 使用两条视线。须检查 warning 和深度质量 |
| 真机执行 | 保留结果格式和任务反馈机制 | `right_arm.py` 负责 CAN 绑定、反馈、停机与执行检查。没有左臂、双臂交接、同步 grip、contact 豁免、模拟器复位及持物跟踪。不可用功能不会静默转为其他运动 |

在 Conda 环境运行 `python -m pytest -q tests/test_rua_official.py` 可核对代理接口范围、几何求解、姿态记忆、感知和模拟执行。接口枚举测试用于发现上游新增方法，实际行为由各场景测试验证。

#### Piper 后端

- 在右臂基座系下使用米和角度。支持 `robot.goto` 的绝对 xyz、相对 by、pitch/yaw/roll、dry_run 和 gentle。抓取点使用 Pika URDF 指垫内侧的近似中心，法兰局部偏移约为 [-0.5, 0, 172.7] mm。真实夹爪尺寸、负载、工具坐标和桌面高度需要现场复核。
- 每次 TCP 目标相距最多 200 mm，姿态差最多 45°。自主右臂使用与推理客户端相同的 MOVE_J 固件速度比例 100%。每条关节轨迹开始时读取客户端已保存的关节速度、加速度和加加速度，分别以 1.2 rad/s、8 rad/s²、60 rad/s³ 为上限。更低的保存值和驱动速度限制仍生效。自主模式始终启用加加速度限制，普通推理的开关不影响它。人工确认的单步模式仍使用 5% 和 0.04 rad/s。
- Ruckig 以 100 Hz 生成关节参考。开启环境检查时每段停稳并复核反馈，保留逐段点云检查。关闭时允许平滑的逆解路径连续通过中间点，关节空间转角超过 15° 时仍停稳。三次样条穿过原路径节点，按曲线导数限制速度、加速度和加加速度。发送前对量化后的关节参考重新检查限位、桌面间隙和自碰撞，TCP 偏离对应原关节线段的容差为 0.5 mm 和 0.003 rad。
- 每个执行段使用独立的 SocketCAN 接收器。首次收齐反馈后，每拍要求关节、夹爪和状态帧更新且不超过 15 ms，六个驱动状态帧各自最多保留 60 ms。接收队列溢出、状态故障、过期或意外控制帧都会中止。只匹配按顺序返回且载荷一致的单次本地发送回显。实测发送频率受总线和调度影响，迟到时不补发追赶。参考轨迹限值不能保证真机跟踪效果和制动距离。
- 自主关节运动用 CAN 内核时间戳对齐反馈和已回显的指令。以三对关节反馈中最早的时间为准，六个关节共同匹配同一条指令。允许回看本段最近 50 ms 的历史指令，当前目标在停稳时继续有效。对齐后最大误差超过 0.012 rad、明显落后的关节反向移动或连续两拍没有向目标靠近、下一指令将领先反馈超过 0.036 rad 时，暂停发送新点。
- 暂停时只对照最后已发送的目标逐关节判断。仍超出 0.012 rad 的关节需持续接近目标，每累计缩小至少 0.0001 rad 计一次有效进展。任何一个落后关节连续 3 个暂停采样没有有效进展、偏差从暂停期间的最佳值反弹超过 0.003 rad，或等待 80 ms 仍未恢复，都会中止。全部关节恢复到 0.012 rad 以内且下一点满足限制后，才从未发送的点继续。50 ms 和 80 ms 是离线模拟选取的时间窗，尚未在真机运动中验证。
- 任一关节相对最新指令的误差超过 0.036 rad 时立即停止后续发送。该值是未对齐偏差的硬上限，较此前 0.012 rad 的单拍停止条件更宽。夹爪、起点与最终到位不使用历史补偿。最终关节误差上限仍为 0.003 rad，普通目标的 TCP 位置误差上限为 0.5 mm。报错会标明所处阶段、关节编号、实测值、参考值和误差。暂停发送期间，机械臂仍可能朝最后收到的目标移动。
- TCP 误差由右臂基座坐标系下的目标关节和实测关节正解计算。普通目标要求 0.5 mm，同一轨迹内部的过渡段允许 1 mm。跨轮次的过渡点仅在原平移请求超过 200 mm、模型选择同一观测下规划器已预检的完全相同轨迹、使用 auto 且目标离起始 TCP 超过 1 mm 时允许按 1 mm 验收。刷新画面后建议失效。过渡点通过只代表这一段到位。
- 自主 `goto` 停稳等待结束时，若最后连续三组关节反馈均通过验收且稳定，TCP 误差均大于 0.5 mm 且不超过 1 mm，客户端重新读取关节和双相机。复测须通过目标关节检查，相对停稳读数各关节漂移不得超过 0.0003 rad，夹爪漂移不得超过 0.1 mm。超限、无进展、卡阻、碰撞报警或反馈异常仍停止。
- 复测仍未达到普通目标精度时，`EndpointUnverified` 表示机械臂已移动，本次不计成功。丢弃旧姿态指令，省略角度时以实测姿态为准。模型收到新双视图和实测位姿后重新规划，客户端不自动补发。同一轮不能继续动作，下一次必须按 0.5 mm 验收，通过前不能操作夹爪或确认任务完成。连续两次未达标即停止。
- 指令发送完后仅监听反馈，通常等待约 200 ms，必要时延长至约 500 ms。连续 3 组读数都须通过到位检查，窗口内各关节变化不超过 0.0003 rad，夹爪开度变化不超过 0.1 mm。等待期间仍检查 STOP、跟踪、驱动和已启用的深度监控，不追加运动或夹紧指令。
- 自主夹爪通过单独的 `robot.gripper` 控制，保持 50 Hz 参考频率和 3 mm/s 参考速度上限。开度误差容许 0.5 mm，还需确认夹爪朝目标实际移动。若开度落后已发指令超过 0.5 mm，且最近 6 组运动反馈向目标推进不足 0.05 mm，则中止并报告开合方向、开度和驱动反馈力矩。力矩只用于排查。开度到位不能证明已抓牢或已释放，模型仍需查看两路相机。单步模式的开度验收不变。
- `path='line'` 仅尝试 TCP 直线与最短旋转插值。`path='auto'` 优先直线，插值前使用 Piper 的正运动学、雅可比矩阵和关节限位求解终点，检查桌面和自碰撞，再对可用的原始和对称候选按精度及加权关节行程排序。直线逆解失败后可以使用已求出的终点关节解。自动回退的关节空间插值（Swing）允许 TCP 偏离直线最多 30 mm、低于较低端点最多 10 mm。`path='swing'` 明确请求关节空间路径，曲线可超过上述两个自动回退阈值，仍须通过运动范围、关节和整条路径的几何预检。直线碰撞拒绝不会触发 Swing。环境碰撞开关不改变路径选择、多初值逆解、夹爪对称解和绝对目标中间位姿建议。关闭后，执行期间没有环境点云保护，Swing 偏离直线时也不会检测途中的外部障碍。
- 开度达到最大值的 90%、目标俯仰角绝对值至少 85°、指定 yaw 或 pitch 且未指定 roll 时，可以选取绕夹爪指向轴旋转 180° 的对称解。需要锁定手指顺序时显式指定 roll。开度不能证明夹爪空载。指尖高度取自当前开度的 Pika 双指网格，以基座 Z=0 为桌面，保留 12 mm 间隙及 0.5 mm 计算余量。高度修正不超过 5 mm，超出时拒绝并报告最低 TCP 高度。修正和对称解均在 Move.notes 中说明。
- `auto` 遇到超限、无精确逆解或指尖过低时，可以为绝对目标、近距离大转角等请求返回一个重新做过几何预检的中间位姿。可尝试改变俯仰角、偏航角、高度或朝向基座径向的倾斜姿态。终点逆解不代表整条路径或抓取已验证。模型须在新一轮显式选择建议的位姿，执行前重新检查场景和路径。多个预览同时失败时首先处理第一个失败目标，重复目标无进展会中止。
- 自主模式的规划、`dry_run` 和候选中间点只检查整条路径的运动范围、关节限位、自碰撞和桌面间隙。预览通过不能证明环境中有足够空间。相机健康检查、目标测深和执行前场景复核仍保留。
- 默认开启环境碰撞检查。右臂和夹爪按规划节点分段执行。每段从实测姿态出发，重新获取双相机深度，只检查到当前段终点。运动中持续刷新检查。段末核对反馈后，必须用新帧判断下一段，旧帧不能跨段复用。长动作可能短暂停顿或中途停止，已执行的部分不会自动回退。段号从 1 开始，报错时需先核对实际姿态。深度检查超过 0.6 秒未更新、设备切换、跟踪异常或 STOP 都会中断后续发送。真机制动距离尚未实测，不能假定现有碰撞余量足以覆盖制动距离。采样检查不能覆盖盲区、所有动态障碍物或人员进入，不能替代物理急停。
- 仅支持已绑定的右臂。无左臂动作、自动回零、接触豁免、自动绕障或滑落检测。障碍靠近夹爪或目标被遮挡时，任务可能在抓取前中止。
- 支持 `state`、`task`、`look`、`image`、`camera`、`find`、`measure`、`to_world`、`to_pixel`、`things` 和 `wait`。视角名为 `head` 和 `right_wrist`。测量来自有效深度和可见表面，不代表抓取姿态。

离线回归使用 `python -m pytest -q tests/test_rua_official.py`。使用真实上游沙箱、模拟 Dashboard 和模拟硬件，测试不发送真机指令。

### 右臂单步执行

仅用于 Linux 上已配置独立右臂 CAN 序列号的 Piper。请先关闭其他控制程序，确认右臂处于正常 CAN MOVE_J 模式，驱动和夹爪已使能。客户端不会自动使能、清故障或回零。请确认现场有可用的物理急停，并检查整条路径和夹爪区域。采样碰撞检查不能覆盖盲区、未建模物体、传感器误差或运动中进入的障碍物。

1. 连接 Dashboard 后勾选 **Right arm · single step**，点击 **Start live** 或 **Snapshot**。此模式读取已配置的顶视、右腕相机及右臂反馈。选择文件会退出执行模式。
2. 输入明确的单步指令，点 **Request right arm proposal**。模型仅可提出一次右臂基座坐标系 XYZ 相对平移（0.5–5 mm，保持姿态），或夹爪开度变化（0.1–5 mm，绝对开度比例按 91.9 mm 满量程换算）。所有数值、方向和工具名均需核对。
3. 核对本地计算的目标。点击 **Review right step…** 后再次检查设备、运动方向和工作空间。只有现场点击 **Yes** 才会发起执行。取消、改指令、切换模式或更换快照均需重新申请。快照有效期 30 秒，剩余时间不足以执行时也会拒绝。
4. **STOP** 只取消后续目标发送，已发出的目标可能继续运动。危险时使用现场物理急停。反馈超时、状态异常、跟踪偏差过大或 CAN 绑定变化会中断发送。停止后检查现场，再重新取帧。

右臂使用本地 IK、驱动限位和五次插值。关节单步变化不超过 0.045 rad，参考速度上限 0.04 rad/s，夹爪参考速度上限 3 mm/s。发送结束后检查最终反馈。模型文本、未知工具、多条调用或不合法参数均不会直接进入控制器。

### 相机标定

在 **Devices → Cameras → Camera calibration…** 或 **Remote RUA → Observation → Camera calibration…** 打开同一个独立窗口。也可以运行 `bin/bimanual-vla rua-wrist`。先应用设备草稿，停止采集、回放和推理，断开 VR。进入标定会释放实时相机、清除旧建议。窗口只订阅 CAN 反馈，无法控制、使能或回零机械臂。

1. 选择 A4、实际大小 100%，关闭缩放，用尺复核 100 mm 校验线。顶视建议打印 [3×1 长条板](../calibration/Piper-AprilStrip-3x1-A4.pdf)，36h11 ID 10–12，单码黑边 32 mm、中心距 40 mm、黑边总宽 112 mm，沿灰线裁成 128×48 mm。腕部建议使用 [3×3 九码板](../calibration/Piper-AprilGrid-3x3-A4.pdf)，ID 1–9，单码黑边 40 mm、中心距 52 mm、整体黑边外缘 144×144 mm。也支持 [单码 ID 0](../calibration/Piper-AprilTag-ID0-50mm-A4.pdf)，黑边长 50 mm。保留白边，整板平贴硬质平面，不能弯折或剪开各码。
2. **Right wrist** 模式下将板固定在桌面，保持不动。**Overhead** 模式下保持相机和基座不动，通过 **Mount** 指定支撑标定板的刚体。右侧模型可拖动旋转、滚轮缩放、双击复位。橙色高亮是安装示意，实际偏移会通过采样拟合。每轮只选择一个位置，不能移动板相对于连杆的位置。换连杆或重新固定板时点 **Reset session** 清空样本。
3. 核对相机和右 CAN 绑定，选择板型，点 **Start camera**。长条板需至少两个不同码，九码板需至少三个不共线的码。勾选 **Auto capture** 自动记录，也可手动点 **Capture pose** 或按空格。自动采样只记录观测。按现场已验证的方式改变视角并停稳，每个姿态建议停约 1 秒，等计数增加再换姿态。保持在设备允许的工作范围内。自动采样要求 CAN 与相机接收时间相差不超过 100 ms、至少 8 帧稳定、角点平均误差不超过 0.75 px，额外停稳 0.3 秒。前 12 组自动采样时与已有姿态的方向差至少为 7°。姿态单一时按提示增加第二个旋转方向。**Undo** 撤回最近一组并暂停自动采样。
4. 前 12 组用于拟合，后 3 组另选姿态独立验证。满 15 组自动停止采样，通过验证后在相机画面查看实测坐标轴和琥珀色预测外轮廓。可再变换视角观察轮廓是否持续对齐，确认后点 **Validate & save**。工程筛查阈值为全部样本相对固定参考的最大平移偏差 8 mm、最大旋转偏差 3°，验证集平均平移偏差 5 mm。阈值不能保证末端精度。旋转不一致或残差较大时检查选定连杆、板面平整度、安装松动和角度覆盖。松动后必须重新开始整轮采样。
5. 结果按相机角色、相机序列号和右臂 CAN 选择器保存在 `~/.config/bimanual-vla/rua/`，包含样本和误差。确认替换后才写入已有文件。重新开启实时相机或拍快照后生效。移动相机、改装夹爪或更换基座后需复核，设备序列号无法识别安装变化。

九码板至少有 4 个标签可用时，程序会检查黑框边缘是否存在系统偏差。中心距固定为 52 mm。只在至少 75% 标签的边长比例与中位数相差小于 0.015、估计修正量在 ±5% 以内且重投影误差明显改善时采用统一校正。最终平均误差上限为 1 px，单点上限为 2 px，自动采样平均误差上限为 0.75 px。均匀打印缩放可能不影响重投影误差，请用尺确认第一列到第三列同一侧黑边的间距为 104 mm。

已移除腕部线缆分析入口。历史采样和 HTML 报告保留在 `~/.local/share/bimanual-vla/wrist-tracking/`，可用浏览器查看已有报告。

#### 顶视相机的安装位置

![Link 3 长条板安装区域示意](../calibration/link3-guide.png)

| Mount | 安装和采样要点 |
|---|---|
| Link 3 · Forearm（默认） | 沿小臂中段纵向固定。用 J1 和肩或肘的角度变化增加覆盖，只转手腕无法改变板位姿。 |
| Link 2 · Upper arm | 沿大臂中段固定，让 J1 和 J2 分别产生变化。 |
| Link 4 / 5 · Wrist | 用只固定在选中连杆上的刚性支架，避免遮挡或跨关节安装。 |
| Link 6 · Flange | 通过法兰支架安装，检查支架与腕部间隙。 |
| Pika · Fixed housing | 固定在夹爪外壳，避开光学窗口、滑动指爪和线束。 |

顶视拟合满足 `T_base_mount @ T_mount_tag = T_base_camera @ T_camera_tag`。实时关节角通过 Piper + Pika 联合 URDF 得到所选支撑连杆的位姿。配置中的 `frames.mount` 和 `transforms.T_mount_tag` 记录实际选取的坐标系及安装偏移。下游仍使用 `T_base_camera`。固定基座和仅有单旋转轴的 Link 1 不支持这一拟合。

顶视从 depth 工作树的 `right_arm_eye_to_hand_20261210_143241.json` 导入。17 组样本平移拟合残差均值 3.71 mm、最大 8.37 mm。原文件只有相机序列号，本机按当前右 CAN 配对，需现场复核基座和安装位置。外参方向为 `T_base_camera`，腕部直接拟合 `T_eef_camera`，在反馈验证后计算 `T_base_eef(q) @ T_eef_camera`。原始顶视变换备份在 `docs/calibration/overhead.json`。没有有效配对的机器可在窗口重新标定。

### 任务会话、深度与路径检查

- 顶视标定匹配时，实时和右臂快照使用 640×360 的 RealSense 对齐 RGB-D 和当前流内参。界面显示 RGB-D，上传彩色图、分割图和测量摘要，原始深度留在本机。SAM3 用掩膜内有效点估计可见表面中位位置，深度不足时暂停。该位置不代表抓取中心。未配对的普通 RGB 预览不输出三维坐标。只读测量和深度障碍检查使用实际完成标定的视角。
- 客户端借用上游 [Session 和 Conversation](https://github.com/roboterax/Fast-RUA/tree/e1833be87b76a24d3c88aa76b9a32e22a8a583f8/harness/src/rua_harness/runtime)，通过 Piper 适配层在右臂单步模式提供 `find`（本帧分割结果）、`measure`（9×9 像素局部表面位置）及工具反馈。每轮最多 3 次只读调用。未安装上游模块时不提供这两个工具。任务保留最近 8 条事件，区分建议、取消、执行中断和反馈验证成功。最多 24 轮或 10 分钟，编辑指令、退出实时或切换操作模式会重置。模型调用 `finish` 时展示证据并停止自动建议，仍由操作者核实结果。
- 使用 [Piper + Pika 联合 URDF](https://github.com/agilexrobotics/pika_ros/blob/1ec77880011af608f7f6af8d3c0e7c163b300984/src/pika_gripper_description/urdf/piper_pika_gripper_description.urdf) 和 Pinocchio 检查五次插值所经的关节空间线段。检查非相邻连杆自碰、基座 z=0 平面上方 12 mm 余量、可见点云障碍。点云采用 3 mm 体素，障碍余量为 6 mm。先检查最近顶点，再检查三角面距离，将当前模型表面 12 mm 内的点视作机器人，可能漏掉贴近机器人的物体。桌面高度和夹爪宽度映射需现场验证。检查失败时阻止该步，不自动绕障。RGB 模式仅检查自碰和桌面。单步模式没有动态障碍监控。左臂及未建模附件不在运动模型内。
- 模型文件安装到本机缓存，不随代码提交。在其他机器上先用 `quest_collection` 环境准备 Quest 资产和松灵网格。

```bash
python -m scripts.setup_quest_assets
base="$HOME/.cache/bimanual-vla"
git clone --filter=blob:none --sparse https://github.com/agilexrobotics/pika_ros.git "$base/pika_ros"
git -C "$base/pika_ros" sparse-checkout set src/pika_gripper_description
git -C "$base/pika_ros" checkout --detach 1ec77880011af608f7f6af8d3c0e7c163b300984
mkdir -p "$base/pika-1ec7788"
cp -rn "$base/pika_ros/src/pika_gripper_description" "$base/pika-1ec7788/"
```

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
    git -C "$upstream" sparse-checkout set harness/src/rua_harness harness/services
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

# Piper 右臂真机执行对照审计

> 以下为升级前审计快照。用户随后确认右臂为同一套 70 mm 夹爪。升级后的执行边界和恢复条件见 [RUA 部署文档](RUA.md)。

2026-12-29。对照本机 bimanual-vla 工作树（feat/safety-shield，HEAD 77d4351，含未提交改动）和 bimanual-vla-rua（feat/rua，2a3ad3d）。以下 VLA 路径从 bimanual_vla/deployment 起算，RUA 路径从 bimanual_vla/rua 起算。范围为右臂 Remote RUA，自主入口是 autonomy.run → official.run → PiperSession → right_arm.execute_route。单步另走 right_arm.execute / _stream。没有连接 SDK、下发命令或修改执行参数。

## 优先核实的两项

1. **夹爪量程不一致。** VLA 的 74cb496（2026-12-20）将 deployment/gripper_limits.py 的执行上限从 91.9 mm 改为 70 mm，注明已重新标定。RUA 仍为 91.9 mm，client.py:298 的提示还写死了旧值。按相同的 50% 请求，两版分别给出 35 和 45.95 mm。PiperSession.state、piper_path.grip、right_arm.plan、piper_planner.orientations 的对称解门槛都受影响。当前 0.6 mm 读数不能证明满量程，也没有核实该次重标定对应本机哪一套夹爪。先核对右臂设备与标定记录，核实前暂停自主抓取和满开测试。统一单步、自主、界面、协议及测试的单位换算。planning.configuration 中的 94.04 mm 是 URDF 滑块几何参考，不能直接替换成执行上限。
2. **实测起点与下发指令需要分别验证。** 上轮只读采样 40 次 J2 均为 −0.113°，CAN 发送计数增量为 0。RUA 的标称下限和本机 URDF 下限均为 0°。未主动查询本机驱动限位，未判定零偏原因。VLA hardware_safety.py:23 的 0.06 rad 是反馈容差，client.py:198 的 0.12 rad 也不能当作新增运动范围。VLA servo.py:119–185 允许实测起点拓展轨迹起始边界，目标单独按物理限位检查。RUA 在 right_arm._decode、planning.check_route、_follow_route、采样和发送处重复检查。只改入口仍会被后续拦截。

### 离线复现

取回放关节角（度）[-87.901, -0.113, -6.496, 0.797, 25.760, 3.009]，开度 0.6 mm。只将 J2 目标改到 +0.01 rad，用 100 Hz 和 1.2/8/60 的速度、加速度、加加速度设置，分别调用两套生成器，未连接硬件。VLA 使用 RuckigJointPlanner 与其起点容差，RUA 使用 piper_path.samples。两套生成器的轨迹选项不同，此例只核查起始样本。

| 检查 | 结果 |
|---|---|
| RUA check_limits / check_route | 分别报通用越界和第 0 点 joint2 越界 |
| RUA 直接生成参考 | 19 个样本中前 5 个为负，首个约 −0.11243° |
| VLA 直接生成参考 | 前 2 个为负，首个约 −0.09187° |

生成的样本不等于实际下发值。不可直接裁掉前几个点、把实测姿态改写为零或跳过预检。应先在只读状态显示具体轴、量值、上下限、来源及阶段。确认驱动边界、零偏和稳定性后，对向内恢复的整条轨迹按量化后的实际指令核验速度、加速度、加加速度、限位及几何。首条命令无法同时满足条件时保持停止，提示复核标定或按设备流程恢复。

## 执行链路与整合顺序

| 顺序 | 对照依据与差异 | 建议和验收重点 |
|---|---|---|
| 1 | VLA client._enable_robot、wait_for_return_stationary；RUA right_arm.feedback、piper_feedback.check_status | 借用连续新鲜反馈和静止确认。区分未就绪、错误模式、故障、越界。只读识别，不自动使能、清故障或回零。启动前检查与运动中检查分开。 |
| 1 | VLA hardware_safety.effective_limits、client.clip_startup_pose_to_limits；RUA piper_path.joint_limits、right_arm._follow_route | 同时报出标称、URDF 和驱动边界。驱动在执行连接后才查询，用当次绑定的有效边界复验。目标按约束交集求解，测量保留原值。覆盖 J2 下界、J3 上界、真实越界和异常开度。 |
| 1 | VLA client.make_observation_snapshot；RUA right_arm.capture、_send_segment.monitor、rgbd.Views.bind_wrist | RUA 校验双相机同步，静态取图前后也核对姿态，但腕部点云绑定取帧后的 progress，未按曝光对应的关节历史对齐。为两路画面和关节统一时基，超时或姿态不确定则丢弃重采。先用静止、运动和延迟回放核查，不能断言此前 link5 报警均为错位。 |
| 1 | VLA servo._check_planned_bounds；RUA piper_path.checked_commands 和 right_arm._follow_route | 关闭环境检测时做完整量化轨迹复验，开启时逐段生成 samples，发送前检查浮点指令，缺少相同的逐段量化复验。抽取统一检查，验证拐点、限位附近舍入、桌面、自碰撞及反馈起点。保留每段新深度检查。 |
| 1 | VLA client.MonitoringRecorder；RUA official.run 使用临时目录 | 记录脱敏的故障前后短窗口，包含阶段、设备角色、帧龄、各轴实测与命令、关节边界、TCP 误差与恢复次数。保留首个异常，避免被停止提示覆盖。默认不保存图片、密钥或模型请求。 |
| 2 | VLA client._advance_ik_recovery、_abandon_unreachable_goal；RUA piper_session.goto | 已有多初值 IK、对称解、直线和 swing。补齐明确的可恢复错误类型。已到位、过小位移先观察复核，不计动作成功。不可达或分支失败时清除旧路径和姿态缓存，只让模型根据新状态再选，限制无进展次数。 |
| 2 | VLA client._windowed_tracking_errors、_update_tracking_lag_settle；RUA right_arm.JointTracking | RUA 已有 50 ms 历史匹配、80 ms 追赶以及各轴卡阻检查。可借用停稳后丢弃旧目标并重新观测的流程。不能把 VLA 0.10 rad 滞后阈值、0.35 rad 伺服保护或 0.5 s 消息上限替换为 RUA 的正常通行条件。 |
| 2 | RUA right_arm._send_segment、piper_path.verify_tcp、piper_session.execute | 普通终点要求 0.5 mm，稳定且关节合格时现有复测上限 1 mm。1.035 mm 超过恢复范围。建议把“可复测”和“算成功”分开，对 1–2 mm 先离线评估稳定性、逐轴误差、指尖间隙和有向进展。重新规划前禁止夹爪、完成声明和旧相对动作重发。大误差或连续失败停止。VLA 3 mm IK 求解容差与实测 TCP 验收用途不同。 |
| 2 | VLA client._filter_gripper_target、_held_gripper_openings；RUA right_arm.verify_opening、_check_jaw_tracking | 区分到位、已在目标附近、可能接触、卡阻及未知夹持。复用指令与实测分离、保持当前开度和防抖思想。受阻不能自动加力或直接认定抓牢。按设备标定验证开度、力矩和视觉变化。 |
| 2 | VLA client._reject_result；RUA piper_session.observe、_measure、_stable_scene、official.Dashboard.ask | 保留已有场景稳定重采与六次重规划上限。仅对明确可重试的目标测深失败补足动作后复测，更新图像序号并废弃旧掩码。工具格式错误可在未执行前重新生成一次。相机掉线、身份变化或发送结果不明不能重放。 |
| 3 | VLA servo.ServoLoop；RUA piper_path.servo_settings、_grip_timing、right_arm._follow_route | 本机保存值 1.2 rad/s、8 rad/s²、60 rad/s³ 已生效，100 Hz，固件请求 100%，仍受驱动速度约束。原版新默认 1.5/12/60 不代表本机实际设置。RUA 逐段停稳、取帧及夹爪 3 mm/s 均会耗时。先拆分计时，再评估连续衔接；VLA 夹爪 80 mm/s 是配置上限，不能直接移植。 |
| 3 | VLA client.discard_pending_actions、servo.request_stop；RUA panel.cancel、autonomy.RunGuard | 保留 UI 心跳与人工停止。补充停止后的状态确认，区分取消发送、已停稳、反馈未知。未经确认不得恢复旧轨迹。软件 STOP 不等于硬件急停。 |

## 已复用及不宜照搬的部分

- 本地两版 hardware_safety.py、execution_defaults.py、trajectory.py 文件内容一致。RUA 通过本分支 connect_piper 安装 CAN 发送故障锁存并查询驱动限位和速度，已有控制帧冲突检查、时间戳及回环验证。保留反馈中断、驱动故障、外部控制、碰撞、卡阻和无进展停机。
- RUA 自主使用官方 Episode，单步有独立发送器。验收要覆盖两者，以及开启和关闭环境检测两条路径。不要将旧 run_segmented 路径的测试结果当作官方自主执行的覆盖。
- 原版 RTC 队列、策略动作块平滑、训练工作区和 Safety Shield 依赖特定时序、策略与数据。RUA 使用离散绝对目标和 Pika TCP，需单独验证坐标系、延迟和适用工况。不要直接复制工作区数值、自动解除故障、重放旧动作或放宽所有阈值。

## 验证边界

本轮离线运行 tests/test_rua_official.py、test_rua_feedback.py、test_rua_right_arm.py、test_rua_autonomy.py，共 246 项通过。现有测试通过不代表拟议变更已实现，亦不代表真机可运行。尚缺当前夹爪对应的满量程标定凭据、驱动实际边界、故障发生时的连续 CAN 和相机时间戳。后续应先补这些证据，再按以上顺序修改和回放验证。

import time
import socket
import struct
from unittest.mock import Mock, patch

import pytest

from bimanual_vla import piper_interface as api
from bimanual_vla.deployment.hardware_safety import install_can_send_guard
from bimanual_vla.deployment.piper_execution import MoveJCommand, publish_move_j


def test_version_from_dated_and_interleaved_replies():
    prefix = bytes(4) + b"S-V1"
    rest = b".9-12610"
    assert api.parse_firmware_frames([prefix, rest]) == "S-V1.9-1"
    assert api.parse_firmware_frames([prefix, prefix, rest, rest]) == "S-V1.9-1"
    assert api.parse_firmware_frames([prefix]) is None
    with pytest.raises(RuntimeError):
        api.parse_firmware_frames([prefix, prefix, rest, b".8-72610"])


def test_query_is_only_one_version_frame():
    bus = Mock()
    bus.recvmsg.side_effect = [(struct.pack("=IB3x8s", 0x4AF, 8, b"S-V1.8-8"), [], 0, None),
                               socket.timeout()]
    with patch.object(socket, "socket") as sock:
        sock.return_value.__enter__.return_value = bus
        assert api.probe_firmware("unused") == "S-V1.8-8"
    bus.setsockopt.assert_called_once_with(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER,
                                           struct.pack("=II", 0x4AF, 0xC00007FF))
    bus.sendall.assert_called_once_with(struct.pack("=IB3x8s", 0x4AF, 8, b"\x01"))


@pytest.mark.parametrize("version,passive,protocol", [
    ("S-V1.9-1", False, "V3"), ("S-V1.8-8", False, "V3"),
    ("S-V1.8-7", False, "V2"), (None, False, "V2"), (None, True, "V2"),
])
def test_sdk_wire_contract(version, passive, protocol):
    pytest.importorskip("piper_sdk")
    with patch("piper_sdk.interface.piper_interface_v2.C_STD_CAN") as port, \
            patch.object(api, "probe_firmware", return_value=version) as probe:
        arm = api.create_interface("mock-" + str(version) + str(passive), passive=passive)
        assert type(arm).__name__ == "Piper" + protocol
        bus = port.return_value
        bus.SendCanMessage.assert_not_called()
        if passive:
            probe.assert_not_called()
            return
        probe.assert_called_once()
        sent, expected = [], []

        def send(identifier, data):
            sent.append((identifier, bytes(data)))
            return bus.CAN_STATUS.SEND_MESSAGE_SUCCESS

        # Layer the guard over the fake transport just as on a new connection.
        bus.SendCanMessage = send
        install_can_send_guard(arm)
        publish_move_j({"right": arm}, {"right": MoveJCommand((1, 2, -3, 4, 5, 6), 35000)},
                       speed_pct=50, effort=500,
                       expect=lambda side, key, data: expected.append((key, data)))
        assert [key for key, _ in sent] == [0x151, 0x155, 0x156, 0x157, 0x159]
        assert sent == expected

        from can import Message
        from bimanual_vla.deployment.hardware_safety import query_limits

        def feedback(key, data):
            arm.ParseCANFrame(Message(timestamp=time.time(), arbitration_id=key, data=data, is_extended_id=False))

        feedback(0x2A8, struct.pack(">iHBB", 35000, 500, 1, 0))
        assert arm.GetArmGripperMsgs().gripper_state.grippers_angle == 35000
        if version:
            def motors():
                for index in range(1, 7):
                    feedback(0x473, struct.pack(">BhhHB", index, 1100 + index * 100, -1700, 300, 0))
            with patch.object(arm, "SearchAllMotorMaxAngleSpd", side_effect=motors), \
                    patch.object(arm, "GetPiperFirmwareVersion", return_value="S-V1"):
                limits, speeds = query_limits(arm, timeout=.2)
                assert limits[0, 1] == pytest.approx(2.094395, abs=.00001)
                assert limits[5, 1] == pytest.approx(2.96706, abs=.00001)
                assert speeds[5] == 3.
                assert arm._vla_speed_unit_verified
                assert arm._vla_firmware_version == version

            # A new query may not reuse the other five axes from the last one.
            with patch.object(arm, "SearchAllMotorMaxAngleSpd",
                              side_effect=lambda: feedback(0x473, struct.pack(">BhhHB", 1, 1200, -1700, 300, 0))):
                with pytest.raises(RuntimeError, match="no fresh complete reply"):
                    query_limits(arm, timeout=.05)
            with patch.object(arm, "SearchAllMotorMaxAngleSpd", side_effect=motors), \
                    patch.object(arm, "GetPiperFirmwareVersion", return_value="S-V1.5-8"):
                with pytest.raises(RuntimeError, match="firmware changed"):
                    query_limits(arm, timeout=.2)


def test_cached_arm_models_match_their_sdk_zero_conventions():
    from bimanual_vla.rua.planning import URDF, PIPER
    from bimanual_vla.deployment.piper_kinematics import PiperKinematics
    import numpy as np

    quest = PIPER / "piper_description/urdf/piper_description.urdf"
    if not URDF.exists() or not quest.exists():
        pytest.skip("Pika and Quest model caches required")
    pin = pytest.importorskip("pinocchio")
    sdk = pytest.importorskip("piper_sdk")
    for path, offset in ((URDF, 1), (quest, 0)):
        model = pin.buildModelFromUrdf(str(path))
        data = model.createData()
        fk = PiperKinematics(sdk.C_PiperForwardKinematics(offset))
        for q in (np.zeros(6), np.array([.1, 1, -1, .2, .3, -1]),
                  np.array([-.3, .6, -.8, .1, .7, -.4])):
            pin.forwardKinematics(model, data, np.r_[q, np.zeros(model.nq - 6)])
            link = data.oMi[model.getJointId("joint6")]
            position, _ = fk.evaluate(q)
            assert np.linalg.norm(position - link.translation) < .0001


@pytest.mark.parametrize("source, passive", [("quest_vr", False), ("passive", True)])
def test_collection_protocol_selection(tmp_path, source, passive):
    from bimanual_vla.collection.session import CollectionConfig, CollectionSession

    config = CollectionConfig(output_dir=tmp_path, control_source=source, can_name="can0")
    with patch("bimanual_vla.collection.output.require_can_interface_up"), \
            patch("bimanual_vla.collection.output.create_interface") as factory:
        CollectionSession(config)._robot_connect("can0")
        factory.assert_called_once_with("can0", passive=passive)
        factory.return_value.ConnectPort.assert_called_once_with(can_init=True, piper_init=False)


def test_matching_complete_versions_need_not_alternate():
    prefix, tail = bytes(4) + b"S-V1", b".9-12610"
    assert api.parse_firmware_frames([prefix, tail, b"S-V1.9-1"]) == "S-V1.9-1"
    with pytest.raises(RuntimeError, match="Conflicting"):
        api.parse_firmware_frames([prefix, tail, b"S-V1.8-7"])


@pytest.mark.parametrize("second", ["matched", "conflict", "partial", "empty"])
def test_partial_firmware_retry_uses_independent_batches(second):
    prefix, tail = bytes(4) + b"S-V1", b".9-12610"
    partial = [prefix, prefix, tail]
    retry = {"matched": [prefix, prefix, tail, tail], "conflict": [b"S-V1.8-7"],
             "partial": partial, "empty": []}[second]
    buses = [Mock(), Mock()]
    for bus, frames in zip(buses, (partial, retry)):
        bus.recvmsg.side_effect = [(api._FRAME.pack(0x4AF, 8, f), [], 0, None)
                                   for f in frames] + [socket.timeout()]
    with patch.object(socket, "socket") as sock:
        sock.return_value.__enter__.side_effect = buses
        if second == "matched":
            assert api.probe_firmware("unused") == "S-V1.9-1"
        else:
            with pytest.raises(RuntimeError, match="Conflicting" if second == "conflict" else "Incomplete"):
                api.probe_firmware("unused")
        assert sock.call_count == 2
    for bus in buses:
        bus.sendall.assert_called_once_with(api._FRAME.pack(0x4AF, 8, b"\x01"))


def test_mixed_stride_firmware_replies():
    prefix, tail = bytes(4) + b"S-V1", b".9-12610"
    assert api.parse_firmware_frames([prefix, tail, prefix, bytes(8), tail]) == "S-V1.9-1"
    assert api.parse_firmware_frames([prefix, bytes(8), tail, prefix, tail]) == "S-V1.9-1"
    with pytest.raises(RuntimeError, match="Conflicting"):
        api.parse_firmware_frames([prefix, tail, prefix, bytes(8), b".8-72610"])

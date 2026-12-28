"""Aligned color and depth capture from an Intel RealSense camera."""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np


@dataclass(frozen=True)
class AlignedDepthFrame:
    color_rgb: np.ndarray
    depth_m: np.ndarray
    points_xyz_m: np.ndarray
    timestamp_s: float
    intrinsics: tuple[float, float, float, float] | None = None


class RealSenseDepthCamera:
    """Own one RealSense pipeline and return depth aligned to its color image."""

    def __init__(
        self, serial: str, *, width: int, height: int, fps: int,
        pointcloud_stride: int = 1,
    ):
        if not str(serial).strip():
            raise ValueError("RealSense camera serial must be provided")
        if width <= 0 or height <= 0 or fps <= 0:
            raise ValueError("RealSense stream dimensions and rate must be positive")
        self.serial = str(serial).strip()
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.pointcloud_stride = int(pointcloud_stride)
        if self.pointcloud_stride <= 0:
            raise ValueError("pointcloud_stride must be positive")
        self._pipeline = None
        self._align = None
        self._depth_scale = None
        self._color_intrinsics = None
        self._rs = None
        self._pointcloud = None

    def open(self) -> dict[str, object]:
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise RuntimeError(
                "RealSense depth capture requires pyrealsense2 in the active environment"
            ) from exc

        device = next(
            (
                item
                for item in rs.context().query_devices()
                if item.get_info(rs.camera_info.serial_number) == self.serial
            ),
            None,
        )
        if device is None:
            raise RuntimeError(f"RealSense camera serial {self.serial} is not connected")

        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(self.serial)
        config.enable_stream(
            rs.stream.color, self.width, self.height, rs.format.rgb8, self.fps
        )
        config.enable_stream(
            rs.stream.depth, self.width, self.height, rs.format.z16, self.fps
        )
        profile = pipeline.start(config)
        try:
            depth_sensor = profile.get_device().first_depth_sensor()
            depth_scale = float(depth_sensor.get_depth_scale())
            if not np.isfinite(depth_scale) or depth_scale <= 0:
                raise RuntimeError("RealSense reported an invalid depth scale")
            color_intrinsics = (
                profile.get_stream(rs.stream.color)
                .as_video_stream_profile()
                .get_intrinsics()
            )
        except Exception:
            pipeline.stop()
            raise

        self._pipeline = pipeline
        self._align = rs.align(rs.stream.color)
        self._depth_scale = depth_scale
        self._color_intrinsics = color_intrinsics
        self._rs = rs
        self._pointcloud = rs.pointcloud()
        try:
            self.read(timeout_ms=3000)
        except Exception:
            self.close()
            raise
        return {
            "serial": self.serial,
            "model": profile.get_device().get_info(rs.camera_info.name),
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "depth_scale_m": depth_scale,
            "color_intrinsics": {
                "fx": float(color_intrinsics.fx),
                "fy": float(color_intrinsics.fy),
                "ppx": float(color_intrinsics.ppx),
                "ppy": float(color_intrinsics.ppy),
            },
        }

    def read(self, timeout_ms: int = 3000) -> AlignedDepthFrame:
        if self._pipeline is None or self._align is None or self._depth_scale is None:
            raise RuntimeError("RealSense depth camera is not open")
        frames = self._pipeline.wait_for_frames(timeout_ms)
        received = time.monotonic()
        aligned = self._align.process(frames)
        color = aligned.get_color_frame()
        depth = aligned.get_depth_frame()
        if not color or not depth:
            raise RuntimeError("RealSense did not return aligned color and depth frames")
        color_rgb = np.asanyarray(color.get_data())
        depth_m = np.asanyarray(depth.get_data()).astype(np.float32) * self._depth_scale
        if self.pointcloud_stride == 1:
            points = self._pointcloud.calculate(depth)
            points_xyz_m = (
                np.asanyarray(points.get_vertices())
                .view(np.float32)
                .reshape(depth_m.shape[0], depth_m.shape[1], 3)
                .copy()
            )
        else:
            # The collection UI segments at reduced resolution. Deproject only
            # those depth samples instead of allocating a full 1280x720 cloud.
            stride = self.pointcloud_stride
            sampled_depth = depth_m[::stride, ::stride]
            intrinsics = self._color_intrinsics
            u = np.arange(0, depth_m.shape[1], stride, dtype=np.float32)
            v = np.arange(0, depth_m.shape[0], stride, dtype=np.float32)
            uu, vv = np.meshgrid(u, v)
            points_xyz_m = np.stack(
                (
                    (uu - float(intrinsics.ppx)) * sampled_depth / float(intrinsics.fx),
                    (vv - float(intrinsics.ppy)) * sampled_depth / float(intrinsics.fy),
                    sampled_depth,
                ),
                axis=-1,
            ).astype(np.float32, copy=False)
        if color_rgb.ndim != 3 or color_rgb.shape[2] != 3:
            raise RuntimeError("RealSense color frame must be RGB HWC")
        if depth_m.shape != color_rgb.shape[:2]:
            raise RuntimeError("RealSense depth frame is not aligned to its color frame")
        intrinsics = self._color_intrinsics
        return AlignedDepthFrame(
            color_rgb=color_rgb.copy(),
            depth_m=depth_m.copy(),
            points_xyz_m=points_xyz_m,
            timestamp_s=received,
            intrinsics=(intrinsics.fx, intrinsics.fy, intrinsics.ppx, intrinsics.ppy) if intrinsics is not None else None,
        )

    def deproject_pixel(
        self, pixel_xy: tuple[float, float], depth_m: float
    ) -> tuple[float, float, float]:
        """Convert an aligned color pixel and Z depth to camera XYZ in meters."""
        if self._rs is None or self._color_intrinsics is None:
            raise RuntimeError("RealSense color intrinsics are unavailable")
        point = self._rs.rs2_deproject_pixel_to_point(
            self._color_intrinsics,
            [float(pixel_xy[0]), float(pixel_xy[1])],
            float(depth_m),
        )
        return float(point[0]), float(point[1]), float(point[2])

    def project_point(
        self, point_xyz_m: tuple[float, float, float]
    ) -> tuple[float, float]:
        """Project a point in camera coordinates into the color image."""
        if self._rs is None or self._color_intrinsics is None:
            raise RuntimeError("RealSense color intrinsics are unavailable")
        pixel = self._rs.rs2_project_point_to_pixel(
            self._color_intrinsics,
            [float(point_xyz_m[0]), float(point_xyz_m[1]), float(point_xyz_m[2])],
        )
        return float(pixel[0]), float(pixel[1])

    def close(self) -> None:
        pipeline, self._pipeline = self._pipeline, None
        self._align = None
        self._depth_scale = None
        self._color_intrinsics = None
        self._rs = None
        self._pointcloud = None
        if pipeline is not None:
            pipeline.stop()

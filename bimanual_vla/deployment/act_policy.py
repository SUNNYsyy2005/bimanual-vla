"""Local ACT policy using the existing robot client's observation and action contract."""
from __future__ import annotations

from importlib.metadata import version
from pathlib import Path
import time

import numpy as np

from bimanual_vla.training.act_contract import CAMERAS, DIM, checkpoint_directory, checkpoint_metadata


class LocalACTPolicy:
    def __init__(self, checkpoint: Path, device: str = "cuda"):
        if version("lerobot") != "0.3.3":
            raise RuntimeError("Local ACT requires LeRobot 0.3.3")
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.act.configuration_act import ACTConfig
        from lerobot.policies.act.modeling_act import ACTPolicy

        self.path = checkpoint_directory(checkpoint)
        self._metadata = checkpoint_metadata(self.path)
        self._torch = torch
        self._device = torch.device(device)
        if self._device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA device is unavailable for local ACT inference")
        self._size = self._metadata["image_size"]
        config = PreTrainedConfig.from_pretrained(self.path, local_files_only=True)
        if not isinstance(config, ACTConfig):
            raise ValueError("Local ACT requires an ACT checkpoint configuration")
        expected_inputs = {
            "observation.state": (DIM,),
            **{f"observation.images.{key}": (3, self._size, self._size) for key in CAMERAS},
        }
        inputs = {key: tuple(feature.shape) for key, feature in config.input_features.items()}
        outputs = {key: tuple(feature.shape) for key, feature in config.output_features.items()}
        if inputs != expected_inputs or outputs != {"action": (DIM,)}:
            raise ValueError("ACT checkpoint tensor features do not match the Piper action contract")
        if config.chunk_size != self._metadata["action_horizon"]:
            raise ValueError("ACT checkpoint chunk length does not match the Piper action contract")
        config.device = str(self._device)
        # Complete weights include the backbone and normalization buffers.
        # Construct locally without fetching an ImageNet initialization.
        config.pretrained_backbone_weights = None
        self._policy = ACTPolicy.from_pretrained(
            self.path, config=config, local_files_only=True, strict=True,
        )

    def get_server_metadata(self) -> dict:
        return dict(self._metadata, transport="local_act")

    def infer(self, observation: dict) -> dict:
        state = np.asarray(observation["state"], dtype=np.float32)
        if state.shape != (DIM,) or not np.isfinite(state).all():
            raise ValueError("ACT requires a finite 14D joint observation")
        images = observation["images"]
        if set(images) != set(CAMERAS):
            raise ValueError("ACT requires the three configured camera images")
        torch = self._torch
        batch = {
            "observation.state": torch.from_numpy(state.copy()).unsqueeze(0).to(self._device),
        }
        for camera in CAMERAS:
            image = np.asarray(images[camera])
            if image.shape != (3, self._size, self._size) or image.dtype != np.uint8:
                raise ValueError(f"ACT camera {camera} must be a CHW uint8 RGB image of size {self._size}")
            batch[f"observation.images.{camera}"] = (
                torch.from_numpy(image.copy()).unsqueeze(0).to(self._device, dtype=torch.float32) / 255.0
            )
        start = time.perf_counter()
        with torch.inference_mode():
            actions = self._policy.predict_action_chunk(batch)[0].cpu().numpy()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if actions.shape != (self._metadata["action_horizon"], DIM) or not np.isfinite(actions).all():
            raise RuntimeError("ACT produced an invalid 14D action chunk")
        return {"actions": actions, "transport_timing": {"model_inference_ms": elapsed_ms}}

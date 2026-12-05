#!/usr/bin/env python3
"""Model-side Real-Time Chunking (RTC) for the OpenPI flow-matching policy.

RTC is not a client-side action interpolation.  During flow-matching denoising,
this module guides the new chunk toward the still-unexecuted physical targets
of the previous chunk. Origin-dependent joint/EEF deltas are re-encoded around
the current observation before the guide is applied through the Jacobian of
the predicted clean action, so the model itself resolves inference latency
before the action chunk is unnormalized and sent back to the robot.

The repository's OpenPI checkout is kept external by deployment policy.  The
runtime adapter below patches its PyTorch ``PI0Pytorch`` or JAX/NNX ``Pi0``
instance without modifying that checkout, and wraps the upstream ``Policy`` to
pass a lightweight per-request RTC progress envelope over the existing
WebSocket observation payload. Prompt and RTC configuration are session state;
the full values are sent only on the first request or a client revision change.
The observation transform still consumes only image/state/prompt, so transport
timing and queue progress never become VLA input features.
"""

from __future__ import annotations

import contextvars
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import hashlib
import inspect
import logging
import math
import threading
import time
import types
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)
DEFAULT_DENOISING_STEPS = 5

# Observation.from_dict is called after JAX has batched and dispatched the
# input arrays. A context variable keeps timing attached to the current
# inference even if the server handles other requests on separate threads.
_observation_timing_owner: contextvars.ContextVar["RTCAwarePolicy | None"] = (
    contextvars.ContextVar("rtc_observation_timing_owner", default=None)
)
_observation_timing_install_lock = threading.Lock()


def _install_observation_conversion() -> None:
    """Fuse JAX image normalization while preserving OpenPI's input pixels."""
    from openpi.models.model import Observation
    import jax
    import jax.numpy as jnp

    @jax.jit
    def normalize_images(images: dict[str, Any]) -> dict[str, Any]:
        return {
            key: image.astype(jnp.float32) / 255.0 * 2.0 - 1.0
            if image.dtype == np.uint8 else image
            for key, image in images.items()
        }

    with _observation_timing_install_lock:
        original = Observation.from_dict
        if getattr(original.__func__, "_rtc_timed", False):
            return

        def timed_from_dict(cls: type, data: Any) -> Any:
            owner = _observation_timing_owner.get()
            if owner is None:
                return original(data)
            if owner._diagnostics_enabled:
                owner._last_observation_from_dict_started_at = time.monotonic()
            try:
                if owner._fused_image_normalization_enabled:
                    data["image"] = normalize_images(data["image"])
                return original(data)
            finally:
                if owner._diagnostics_enabled:
                    owner._last_observation_from_dict_finished_at = time.monotonic()

        timed_from_dict._rtc_timed = True
        Observation.from_dict = classmethod(timed_from_dict)


@dataclass(frozen=True)
class RTCConfig:
    """Runtime RTC parameters shared by the server and client handshake."""

    enabled: bool = True
    mode: str = "guided"
    training_max_delay: int = 0
    execution_horizon: int = 12
    max_guidance_weight: float = 5.0
    prefix_attention_schedule: str = "linear"
    physical_action_dim: int | None = None
    reanchor_action_mask: tuple[bool, ...] | None = None
    delivery_reanchor_arm_count: int = 0
    temporal_consistency: bool = True
    temporal_seed: int = 0
    inference_diagnostics_enabled: bool = True
    fused_image_normalization_enabled: bool = True
    parallel_image_resize_enabled: bool = True

    def __post_init__(self) -> None:
        if self.mode not in {"guided", "trained"}:
            raise ValueError("RTC mode must be guided or trained")
        if self.mode == "trained" and self.training_max_delay <= 0:
            raise ValueError("trained RTC requires a checkpoint with clean-prefix RTC training")
        if self.execution_horizon <= 0:
            raise ValueError("RTC execution_horizon must be positive")
        if self.max_guidance_weight <= 0:
            raise ValueError("RTC max_guidance_weight must be positive")
        if self.prefix_attention_schedule not in {"zeros", "ones", "linear", "exp"}:
            raise ValueError(
                "RTC prefix_attention_schedule must be one of zeros, ones, linear, exp"
            )
        if self.physical_action_dim is not None and self.physical_action_dim <= 0:
            raise ValueError("RTC physical_action_dim must be positive when provided")
        if self.delivery_reanchor_arm_count not in (0, 1, 2):
            raise ValueError("RTC delivery_reanchor_arm_count must be 0, 1 or 2")
        if self.delivery_reanchor_arm_count:
            mask = tuple(([True] * 6 + [False]) * self.delivery_reanchor_arm_count)
            if self.reanchor_action_mask is not None and tuple(self.reanchor_action_mask) != mask:
                raise ValueError("delivery RTC must reanchor XYZ/rotation and preserve absolute grippers")
            object.__setattr__(self, "reanchor_action_mask", mask)
        if self.reanchor_action_mask is not None:
            mask = tuple(bool(value) for value in self.reanchor_action_mask)
            if not mask or not any(mask):
                raise ValueError("RTC reanchor_action_mask must select at least one action dimension")
            object.__setattr__(self, "reanchor_action_mask", mask)
            if self.physical_action_dim is None:
                object.__setattr__(self, "physical_action_dim", len(mask))
            elif len(mask) != self.physical_action_dim:
                raise ValueError(
                    "RTC reanchor_action_mask length must equal physical_action_dim"
                )
        try:
            object.__setattr__(self, "temporal_seed", int(self.temporal_seed))
        except (TypeError, ValueError) as exc:
            raise ValueError("RTC temporal_seed must be an integer") from exc


def _physical_action_mask_numpy(config: RTCConfig, action_dim: int) -> np.ndarray:
    """Return the model-head mask corresponding to executable robot actions."""
    physical_action_dim = config.physical_action_dim
    if physical_action_dim is None:
        physical_action_dim = action_dim
    if physical_action_dim > action_dim:
        raise ValueError(
            f"RTC physical_action_dim={physical_action_dim} exceeds model action_dim={action_dim}"
        )
    mask = np.zeros(action_dim, dtype=np.float32)
    mask[:physical_action_dim] = 1.0
    return mask


def _action_only_reanchor_encoding(
    policy: Any, observation: dict[str, Any], actions: np.ndarray
) -> np.ndarray | None:
    """Run the known action transforms without resizing images or tokenizing text.

    The first guided request compares this result against OpenPI's complete
    input transform. Unknown transform pipelines always use the complete path.
    """
    pipeline = getattr(getattr(policy, "_input_transform", None), "transforms", None)
    if not isinstance(pipeline, (list, tuple)):
        return None
    names = [type(transform).__name__ for transform in pipeline]
    action_names = {
        "PiperInputs", "JointGripperMetersToFraction", "DeltaActions",
        "Normalize", "PadStatesAndActions", "DeliveryAbsoluteEEFToChunkOrigin",
    }
    ignored_names = {
        "RepackTransform", "InjectDefaultPrompt", "ResizeImages",
        "_ParallelResizeImages", "TokenizePrompt",
    }
    if any(name not in action_names | ignored_names for name in names):
        return None
    if any(names.count(name) != 1 for name in ("PiperInputs", "Normalize", "PadStatesAndActions")):
        return None
    if sum(names.count(name) for name in ("DeltaActions", "DeliveryAbsoluteEEFToChunkOrigin")) != 1:
        return None

    data = dict(observation)
    data["actions"] = np.asarray(actions, dtype=np.float32).copy()
    for transform, name in zip(pipeline, names):
        if name not in action_names:
            continue
        data = transform(data)
        if name == "PiperInputs":
            # Normalize only the state/actions, not the three image arrays.
            data = {"state": data["state"], "actions": data["actions"]}
    return np.asarray(data["actions"], dtype=np.float32)


def _reanchor_normalized_actions(
    policy: Any,
    observation: dict[str, Any],
    previous_normalized: np.ndarray,
    previous_absolute: np.ndarray,
    reanchor_action_mask: tuple[bool, ...],
) -> np.ndarray:
    """Re-encode absolute overlap targets around the current observation state.

    The policy input transform is the source of truth for DeltaActions,
    normalization, and model-head padding.  Only origin-dependent dimensions
    are copied from the re-encoded chunk; grippers and padded dimensions retain
    their previous normalized values.
    """
    previous_normalized = np.asarray(previous_normalized, dtype=np.float32)
    previous_absolute = np.asarray(previous_absolute, dtype=np.float32)
    if previous_normalized.ndim != 2 or previous_absolute.ndim != 2:
        raise ValueError("RTC previous action chunks must both have shape (T,A)")
    if previous_normalized.shape[0] != previous_absolute.shape[0]:
        raise ValueError(
            "RTC normalized and absolute overlap chunks must have the same length"
        )

    physical_action_dim = len(reanchor_action_mask)
    if previous_absolute.shape[1] < physical_action_dim:
        raise ValueError(
            "RTC absolute action dimension is smaller than the re-anchor mask: "
            f"absolute={previous_absolute.shape[1]} mask={physical_action_dim}"
        )
    if previous_normalized.shape[1] < physical_action_dim:
        raise ValueError(
            "RTC normalized action dimension is smaller than the re-anchor mask: "
            f"normalized={previous_normalized.shape[1]} mask={physical_action_dim}"
        )

    input_transform = getattr(policy, "_input_transform", None)
    if not callable(input_transform):
        raise TypeError("OpenPI Policy does not expose its input transform for RTC re-anchoring")

    fast_encoded = None
    try:
        fast_encoded = _action_only_reanchor_encoding(policy, observation, previous_absolute)
    except (KeyError, TypeError, ValueError, AttributeError):
        # A changed upstream transform must fall back to its complete path.
        pass
    if fast_encoded is not None and not np.all(np.isfinite(fast_encoded)):
        fast_encoded = None
    if fast_encoded is not None and getattr(policy, "_rtc_action_only_reanchor_validated", False):
        encoded = fast_encoded
    else:
        rtc_input = dict(observation)
        rtc_input["actions"] = previous_absolute.copy()
        transformed = input_transform(rtc_input)
        if not isinstance(transformed, dict) or "actions" not in transformed:
            raise ValueError("OpenPI input transform did not return encoded RTC actions")
        encoded = np.asarray(transformed["actions"], dtype=np.float32)
        if fast_encoded is not None and fast_encoded.shape == encoded.shape:
            if np.allclose(fast_encoded, encoded, rtol=0.0, atol=1e-5):
                policy._rtc_action_only_reanchor_validated = True
    if encoded.ndim != 2 or encoded.shape != previous_normalized.shape:
        raise ValueError(
            "RTC re-encoded action shape does not match normalized model actions: "
            f"encoded={encoded.shape} normalized={previous_normalized.shape}"
        )
    if not np.all(np.isfinite(encoded)):
        raise ValueError("RTC re-encoded actions contain NaN or Inf")

    model_mask = np.zeros(previous_normalized.shape[1], dtype=bool)
    model_mask[:physical_action_dim] = np.asarray(reanchor_action_mask, dtype=bool)
    reanchored = previous_normalized.copy()
    reanchored[:, model_mask] = encoded[:, model_mask]
    return reanchored


def _masked_l2(
    lhs: np.ndarray | None,
    rhs: np.ndarray | None,
    mask: tuple[bool, ...] | None,
) -> float | None:
    """Return a finite masked L2 distance for RTC boundary telemetry."""
    if lhs is None or rhs is None or mask is None:
        return None
    left = np.asarray(lhs, dtype=np.float32).reshape(-1)
    right = np.asarray(rhs, dtype=np.float32).reshape(-1)
    dims = len(mask)
    if left.size < dims or right.size < dims:
        return None
    selected = np.asarray(mask, dtype=bool)
    distance = float(np.linalg.norm(left[:dims][selected] - right[:dims][selected]))
    return distance if np.isfinite(distance) else None


def _prefix_weights(
    start: int,
    end: int,
    total: int,
    *,
    schedule: str = "linear",
    dtype: Any = None,
    device: Any = None,
):
    """Return the RTC prefix attention schedule as a 1-D Torch tensor."""
    import torch

    if total <= 0:
        raise ValueError("total must be positive")
    start = max(0, min(int(start), int(end)))
    end = max(0, min(int(end), int(total)))
    if schedule == "zeros":
        weights = torch.zeros(total, dtype=dtype, device=device)
        weights[:start] = 1.0
        return weights
    if schedule == "ones":
        weights = torch.ones(total, dtype=dtype, device=device)
        weights[end:] = 0.0
        return weights
    span = total - max(total - end, 0) - start
    if end <= start or span <= 0:
        middle = torch.empty(0, dtype=dtype, device=device)
    else:
        middle = torch.linspace(1.0, 0.0, span + 2, dtype=dtype, device=device)[1:-1]
        if schedule == "exp":
            middle = middle * torch.expm1(middle) / (np.e - 1.0)
    leading = torch.ones(start, dtype=dtype, device=device)
    trailing = torch.zeros(max(total - end, 0), dtype=dtype, device=device)
    return torch.cat((leading, middle, trailing), dim=0)


class RTCProcessor:
    """Apply Physical-Intelligence-style RTC guidance to a flow denoiser."""

    def __init__(self, config: RTCConfig):
        self.config = config

    def denoise_step(
        self,
        x_t,
        prev_chunk_left_over,
        inference_delay: int | None,
        time,
        original_denoise_step,
        execution_horizon: int | None = None,
        previous_left_over_steps: int | None = None,
    ):
        """Return a guided velocity for one reverse-flow denoising step.

        ``prev_chunk_left_over`` is already in the model's normalized action
        space.  ``inference_delay`` is the number of action-rate steps expected
        to execute while this request is in flight.  The first ``delay`` rows
        receive full prefix attention and the following rows fade according to
        the configured schedule.
        """
        import torch

        if prev_chunk_left_over is None or not self.config.enabled:
            return original_denoise_step(x_t)

        if not isinstance(prev_chunk_left_over, torch.Tensor):
            prev_chunk_left_over = torch.as_tensor(
                prev_chunk_left_over, dtype=x_t.dtype, device=x_t.device
            )
        else:
            prev_chunk_left_over = prev_chunk_left_over.to(device=x_t.device, dtype=x_t.dtype)

        squeezed = x_t.ndim == 2
        if squeezed:
            x_t = x_t.unsqueeze(0)
        if prev_chunk_left_over.ndim == 2:
            prev_chunk_left_over = prev_chunk_left_over.unsqueeze(0)
        if prev_chunk_left_over.ndim != 3 or x_t.ndim != 3:
            raise ValueError("RTC action chunks must have shape (T,A) or (B,T,A)")
        if prev_chunk_left_over.shape[0] not in {1, x_t.shape[0]}:
            raise ValueError("RTC previous chunk batch dimension does not match current batch")
        if prev_chunk_left_over.shape[0] == 1 and x_t.shape[0] != 1:
            prev_chunk_left_over = prev_chunk_left_over.expand(x_t.shape[0], -1, -1)

        action_horizon = x_t.shape[1]
        action_dim = x_t.shape[2]
        if prev_chunk_left_over.shape[2] != action_dim:
            raise ValueError(
                f"RTC action dimension mismatch: previous={prev_chunk_left_over.shape[2]} "
                f"current={action_dim}"
            )
        previous_length = int(prev_chunk_left_over.shape[1])
        if previous_left_over_steps is not None:
            previous_length = max(
                0,
                min(int(previous_left_over_steps), previous_length),
            )
        if prev_chunk_left_over.shape[1] > action_horizon:
            prev_chunk_left_over = prev_chunk_left_over[:, :action_horizon]
            previous_length = action_horizon
        if prev_chunk_left_over.shape[1] < action_horizon:
            padded = torch.zeros(
                x_t.shape[0], action_horizon, action_dim,
                dtype=x_t.dtype,
                device=x_t.device,
            )
            padded[:, : prev_chunk_left_over.shape[1]] = prev_chunk_left_over
            prev_chunk_left_over = padded

        delay = max(0, int(inference_delay or 0))
        horizon = int(execution_horizon or self.config.execution_horizon)
        horizon = max(1, min(horizon, action_horizon, previous_length))
        weights = _prefix_weights(
            delay,
            horizon,
            action_horizon,
            schedule=self.config.prefix_attention_schedule,
            dtype=x_t.dtype,
            device=x_t.device,
        ).view(1, action_horizon, 1)
        action_mask = torch.as_tensor(
            _physical_action_mask_numpy(self.config, action_dim),
            dtype=x_t.dtype,
            device=x_t.device,
        ).view(1, 1, action_dim)

        # This is the key RTC operation.  We need the Jacobian of the predicted
        # clean action x_1(t) with respect to the current noisy sample x_t.
        x_t = x_t.detach().requires_grad_(True)
        with torch.enable_grad():
            velocity = original_denoise_step(x_t)
            x1_t = x_t - time * velocity
            error = (prev_chunk_left_over - x1_t) * weights * action_mask
            correction = torch.autograd.grad(
                outputs=x1_t,
                inputs=x_t,
                grad_outputs=error.detach(),
                retain_graph=False,
                create_graph=False,
                allow_unused=False,
            )[0]

        tau = 1.0 - time
        tau_tensor = torch.as_tensor(tau, dtype=x_t.dtype, device=x_t.device)
        eps = torch.finfo(x_t.dtype).eps
        tau_safe = tau_tensor.clamp_min(eps)
        one_minus_tau_sq = (1.0 - tau_tensor) ** 2
        inv_r2 = (one_minus_tau_sq + tau_tensor**2) / one_minus_tau_sq.clamp_min(eps)
        guidance_weight = ((1.0 - tau_tensor) / tau_safe) * inv_r2
        guidance_weight = torch.nan_to_num(
            guidance_weight,
            nan=self.config.max_guidance_weight,
            posinf=self.config.max_guidance_weight,
            neginf=0.0,
        ).clamp(min=0.0, max=self.config.max_guidance_weight)
        guided = velocity - guidance_weight * correction
        return guided.squeeze(0) if squeezed else guided


def _rtc_sample_actions_pytorch(
    self,
    device,
    observation,
    noise=None,
    num_steps=DEFAULT_DENOISING_STEPS,
    **kwargs,
):
    """Patched ``PI0Pytorch.sample_actions`` with the RTC denoising hook."""
    import torch

    # Keep the adapter independent from the external checkout at import time,
    # but use its exact attention-mask helper once a live OpenPI model is running.
    try:
        from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
    except ImportError as exc:  # pragma: no cover - exercised only in a broken deployment env
        raise RuntimeError("RTC PyTorch adapter requires OpenPI's make_att_2d_masks") from exc

    rtc_processor: RTCProcessor | None = getattr(self, "_rtc_processor", None)
    prev_chunk_left_over = kwargs.get("prev_chunk_left_over")
    inference_delay = kwargs.get("inference_delay")
    execution_horizon = kwargs.get("execution_horizon")
    previous_left_over_steps = kwargs.get("previous_left_over_steps")
    bsize = observation.state.shape[0]
    if noise is None:
        actions_shape = (bsize, self.config.action_horizon, self.config.action_dim)
        noise = self.sample_noise(actions_shape, device)
    if not isinstance(noise, torch.Tensor):
        noise = torch.as_tensor(noise, device=device)
    noise = noise.to(device=device)

    images, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(
        observation, train=False
    )
    with torch.no_grad():
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"
        _, past_key_values = self.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )

    dt = torch.tensor(-1.0 / int(num_steps), dtype=torch.float32, device=device)
    x_t = noise
    time = torch.tensor(1.0, dtype=torch.float32, device=device)
    for _ in range(int(num_steps)):
        expanded_time = time.expand(bsize)

        def denoise(input_x_t):
            return self.denoise_step(
                state,
                prefix_pad_masks,
                past_key_values,
                input_x_t,
                expanded_time,
            )

        if rtc_processor is not None and prev_chunk_left_over is not None:
            v_t = rtc_processor.denoise_step(
                x_t=x_t,
                prev_chunk_left_over=prev_chunk_left_over,
                inference_delay=inference_delay,
                time=time,
                original_denoise_step=denoise,
                execution_horizon=execution_horizon,
                previous_left_over_steps=previous_left_over_steps,
            )
        else:
            with torch.no_grad():
                v_t = denoise(x_t)
        x_t = (x_t + dt * v_t).detach()
        time = time + dt

    # Policy.infer applies the unnormalize transform afterwards.  Keep the
    # normalized model output for the next request's RTC prefix.
    self._rtc_last_normalized_actions = x_t.detach().float().cpu().numpy()
    return x_t


def patch_pytorch_model(model: Any, config: RTCConfig) -> None:
    """Install RTC sampling on one OpenPI PyTorch model instance."""
    if not hasattr(model, "denoise_step") or not hasattr(model, "_preprocess_observation"):
        raise TypeError("RTC requires an OpenPI PyTorch flow-matching model")
    if config.mode == "trained":
        if not bool(getattr(model, "_rtc_trained_sampling", False)):
            raise ValueError("trained RTC requires an installed clean-prefix PyTorch sampler")
        if int(getattr(model, "rtc_training_max_delay", 0)) != config.training_max_delay:
            raise ValueError("trained RTC delay does not match the loaded model")
        return
    model._rtc_processor = RTCProcessor(config)
    model._rtc_original_sample_actions = getattr(model, "sample_actions", None)
    # Assigning a bound function on the instance avoids changing unrelated
    # policies in a process that may host more than one model.
    model.sample_actions = types.MethodType(_rtc_sample_actions_pytorch, model)


def _jax_prefix_weights(start: Any, end: Any, total: int, schedule: Any):
    """Build RTC prefix weights with tracer-safe scalar operations."""
    import jax.numpy as jnp

    start = jnp.asarray(start, dtype=jnp.int32)
    end = jnp.asarray(end, dtype=jnp.int32)
    if not isinstance(schedule, str):
        # Keep the schedule selectable per request without passing a Python
        # string through a jitted JAX call.  0/1/2/3 map to zeros/ones/linear/exp.
        schedule_id = jnp.asarray(schedule, dtype=jnp.int32)
        positions = jnp.arange(total)
        zeros = (positions < start).astype(jnp.float32)
        ones = (positions < end).astype(jnp.float32)
        span = jnp.maximum(jnp.asarray(1, dtype=jnp.int32), end - start)
        middle = (end.astype(jnp.float32) - positions.astype(jnp.float32)) / (
            span.astype(jnp.float32) + 1.0
        )
        middle = jnp.clip(middle, 0.0, 1.0)
        exp_middle = middle * jnp.expm1(middle) / (np.e - 1.0)
        linear = jnp.where(positions < start, 1.0, jnp.where(positions < end, middle, 0.0))
        exponential = jnp.where(
            positions < start, 1.0, jnp.where(positions < end, exp_middle, 0.0)
        )
        return jnp.where(
            schedule_id == 0,
            zeros,
            jnp.where(schedule_id == 1, ones, jnp.where(schedule_id == 2, linear, exponential)),
        )

    total_value = jnp.asarray(total, dtype=jnp.int32)
    end = jnp.clip(end, 0, total_value)
    start = jnp.clip(start, 0, end)
    positions = jnp.arange(total)
    if schedule == "zeros":
        return (positions < start).astype(jnp.float32)
    if schedule == "ones":
        return (positions < end).astype(jnp.float32)
    span = jnp.maximum(jnp.asarray(1, dtype=jnp.int32), end - start)
    # Match the PyTorch implementation's open interval linspace(1, 0).
    middle = (end.astype(jnp.float32) - positions.astype(jnp.float32)) / (
        span.astype(jnp.float32) + 1.0
    )
    middle = jnp.clip(middle, 0.0, 1.0)
    if schedule == "exp":
        middle = middle * jnp.expm1(middle) / (np.e - 1.0)
    return jnp.where(positions < start, 1.0, jnp.where(positions < end, middle, 0.0))


def _rtc_sample_actions_jax(
    self,
    rng,
    observation,
    *,
    num_steps=DEFAULT_DENOISING_STEPS,
    noise=None,
    prev_chunk_left_over=None,
    inference_delay=None,
    execution_horizon=None,
    previous_left_over_steps=None,
    rtc_max_guidance_weight=None,
    rtc_prefix_attention_schedule_id=None,
):
    """JAX counterpart of the RTC flow-matching denoiser hook.

    The deployed OpenPI checkout is commonly JAX/Orbax based.  Keeping this
    implementation here means the same model-side RTC path works for both
    checkpoint formats instead of silently falling back to client blending.
    """
    import jax
    import jax.numpy as jnp

    from openpi.models import model as _model
    from openpi.models.pi0 import make_attn_mask

    observation = _model.preprocess_observation(None, observation, train=False)
    dt = -1.0 / int(num_steps)
    batch_size = observation.state.shape[0]
    if noise is None:
        noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))
    padding_start = self.loss_action_dim if getattr(self, "match_action_padding", False) else self.action_dim

    prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
    prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
    prefix_positions = jnp.cumsum(prefix_mask, axis=1) - 1
    _, kv_cache = self.PaliGemma.llm(
        [prefix_tokens, None], mask=prefix_attn_mask, positions=prefix_positions
    )

    rtc_active = prev_chunk_left_over is not None
    if rtc_active:
        previous = jnp.asarray(prev_chunk_left_over, dtype=noise.dtype)
        if previous.ndim == 2:
            previous = previous[None, ...]
        if previous.ndim != 3:
            raise ValueError("RTC previous chunk must have shape (T,A) or (B,T,A)")
        if previous.shape[-1] != self.action_dim:
            raise ValueError(
                f"RTC action dimension mismatch: previous={previous.shape[-1]} "
                f"current={self.action_dim}"
            )
        if previous.shape[0] == 1 and batch_size != 1:
            previous = jnp.broadcast_to(previous, (batch_size, previous.shape[1], previous.shape[2]))
        elif previous.shape[0] != batch_size:
            raise ValueError("RTC previous chunk batch dimension does not match current batch")
        previous_length = int(previous.shape[1])
        if previous_left_over_steps is not None:
            previous_steps = jnp.clip(
                jnp.asarray(previous_left_over_steps, dtype=jnp.int32),
                0,
                min(self.action_horizon, previous_length),
            )
        else:
            previous_steps = jnp.asarray(
                min(self.action_horizon, previous_length), dtype=jnp.int32
            )
        if previous.shape[1] > self.action_horizon:
            previous = previous[:, : self.action_horizon]
            previous_length = self.action_horizon
        elif previous.shape[1] < self.action_horizon:
            previous = jnp.pad(
                previous,
                ((0, 0), (0, self.action_horizon - previous.shape[1]), (0, 0)),
            )
        delay = jnp.asarray(
            0 if inference_delay is None else inference_delay,
            dtype=jnp.int32,
        )
        delay = jnp.maximum(delay, 0)
        requested_horizon = jnp.asarray(
            self.action_horizon if execution_horizon is None else execution_horizon,
            dtype=jnp.int32,
        )
        horizon = jnp.clip(
            requested_horizon,
            1,
            min(self.action_horizon, previous_length),
        )
        horizon = jnp.maximum(1, jnp.minimum(horizon, previous_steps))
        weights = _jax_prefix_weights(
            delay,
            horizon,
            self.action_horizon,
            rtc_prefix_attention_schedule_id
            if rtc_prefix_attention_schedule_id is not None
            else 2,
        ).reshape(1, self.action_horizon, 1).astype(noise.dtype)
        physical_action_dim = getattr(self, "_rtc_physical_action_dim", None)
        if physical_action_dim is None:
            physical_action_dim = self.action_dim
        if physical_action_dim > self.action_dim:
            raise ValueError(
                f"RTC physical_action_dim={physical_action_dim} exceeds "
                f"model action_dim={self.action_dim}"
            )
        action_mask = (
            jnp.arange(self.action_dim) < min(int(physical_action_dim), padding_start)
        ).reshape(1, 1, self.action_dim).astype(noise.dtype)
    else:
        previous = None
        weights = None
        action_mask = None

    def denoise(x_t, time):
        if padding_start < self.action_dim:
            x_t = x_t.at[..., padding_start:].set(time * noise[..., padding_start:])
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
            observation, x_t, jnp.broadcast_to(time, batch_size)
        )
        suffix_len = suffix_tokens.shape[1]
        prefix_len = prefix_tokens.shape[1]
        prefix_attn = jnp.broadcast_to(prefix_mask[:, None, :], (batch_size, suffix_len, prefix_len))
        suffix_attn = make_attn_mask(suffix_mask, suffix_ar_mask)
        full_attn = jnp.concatenate([prefix_attn, suffix_attn], axis=-1)
        positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
        (_, suffix_out), _ = self.PaliGemma.llm(
            [None, suffix_tokens],
            mask=full_attn,
            positions=positions,
            kv_cache=kv_cache,
            adarms_cond=[None, adarms_cond],
        )
        return self.action_out_proj(suffix_out[:, -self.action_horizon :])

    def step(carry):
        x_t, time = carry
        if rtc_active:
            # ``has_aux=True`` returns the denoiser velocity as an auxiliary
            # value from the same forward pass used to build x1_t.  The old
            # implementation evaluated denoise() once for v_t and once again
            # inside jax.vjp(), needlessly doubling the forward cost of every
            # RTC denoising step.
            def clean_action(x):
                velocity = denoise(x, time)
                return x - time * velocity, velocity

            x1_t, pullback, v_t = jax.vjp(clean_action, x_t, has_aux=True)
            error = (previous - x1_t) * weights * action_mask
            correction = pullback(error)[0]
            tau = 1.0 - time
            eps = jnp.finfo(x_t.dtype).eps
            tau_safe = jnp.maximum(tau, eps)
            denominator = jnp.maximum((1.0 - tau) ** 2, eps)
            guidance_weight = ((1.0 - tau) / tau_safe) * (
                ((1.0 - tau) ** 2 + tau**2) / denominator
            )
            max_guidance_weight = (
                self._rtc_max_guidance_weight
                if rtc_max_guidance_weight is None
                else rtc_max_guidance_weight
            )
            guidance_weight = jnp.nan_to_num(
                guidance_weight,
                nan=max_guidance_weight,
                posinf=max_guidance_weight,
                neginf=0.0,
            )
            guidance_weight = jnp.clip(guidance_weight, 0.0, max_guidance_weight)
            v_t = v_t - guidance_weight * correction
        else:
            v_t = denoise(x_t, time)
        return x_t + dt * v_t, time + dt

    def cond(carry):
        _, time = carry
        return time >= -dt / 2

    x_0, _ = jax.lax.while_loop(cond, step, (noise, jnp.asarray(1.0, dtype=noise.dtype)))
    if padding_start < self.action_dim:
        x_0 = x_0.at[..., padding_start:].set(0.0)
    return x_0


def patch_jax_model(model: Any, config: RTCConfig) -> None:
    """Install the RTC sampler on an OpenPI JAX/NNX model instance."""
    required = ("embed_prefix", "embed_suffix", "PaliGemma", "action_out_proj")
    if not all(hasattr(model, name) for name in required):
        raise TypeError("RTC requires an OpenPI Pi0 JAX/NNX flow-matching model")
    if config.mode == "trained":
        if int(getattr(model, "rtc_training_max_delay", 0)) != config.training_max_delay:
            raise ValueError("trained RTC delay does not match the loaded model")
        return
    model._rtc_max_guidance_weight = float(config.max_guidance_weight)
    model._rtc_prefix_attention_schedule = str(config.prefix_attention_schedule)
    model._rtc_physical_action_dim = config.physical_action_dim
    model._rtc_original_sample_actions = getattr(model, "sample_actions", None)
    model.sample_actions = types.MethodType(_rtc_sample_actions_jax, model)


@dataclass
class _RTCSession:
    normalized_actions: np.ndarray | None = None
    absolute_actions: np.ndarray | None = None
    origin_state: np.ndarray | None = None
    generation: int | None = None
    # Prompt and runtime RTC settings are session state. The client sends the
    # full values only on the first request or when their revision changes.
    prompt: str | None = None
    prompt_revision: int | None = None
    rtc_config: dict[str, Any] | None = None
    rtc_config_revision: int | None = None
    temporal_rng: Any | None = None


class _TimedInputTransform:
    """Time OpenPI's input pipeline without changing its transform members."""

    def __init__(self, transform: Any, owner: "RTCAwarePolicy") -> None:
        self._transform = transform
        self._owner = owner
        # The action-only RTC reanchor inspects these original members to
        # avoid a second image resize/tokenization pass.
        self.transforms = getattr(transform, "transforms", None)

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        try:
            if (
                type(self._transform).__module__ == "openpi.transforms"
                and type(self._transform).__name__ == "CompositeTransform"
                and isinstance(self.transforms, (list, tuple))
            ):
                step_ms: dict[str, float] = {}
                for index, transform in enumerate(self.transforms):
                    step_started = time.monotonic()
                    data = transform(data)
                    step_ms[f"{index}:{type(transform).__name__}"] = (
                        time.monotonic() - step_started
                    ) * 1000.0
                self._owner._last_input_transform_step_ms = step_ms
                return data
            return self._transform(data)
        finally:
            finished = time.monotonic()
            self._owner._last_input_transform_finished_at = finished
            self._owner._last_input_transform_ms = (finished - started) * 1000.0


class _ParallelResizeImages:
    """Apply the same OpenPI Client PIL resize to independent views in parallel."""

    def __init__(self, original: Any) -> None:
        from openpi_client import image_tools

        self._original = original
        self._height = int(original.height)
        self._width = int(original.width)
        self._resize_with_pad = image_tools.resize_with_pad
        self._executor = ThreadPoolExecutor(
            max_workers=3, thread_name_prefix="policy-image-resize"
        )

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        images = data.get("image")
        if not isinstance(images, dict) or len(images) < 2:
            return self._original(data)
        if all(image.shape[-3:-1] == (self._height, self._width) for image in images.values()):
            return data

        def resize_item(item: tuple[str, Any]) -> tuple[str, Any]:
            key, image = item
            return key, self._resize_with_pad(image, self._height, self._width)

        data["image"] = dict(self._executor.map(resize_item, images.items()))
        return data


class RTCAwarePolicy:
    """Adapter that feeds per-client RTC state into an upstream OpenPI Policy."""

    def __init__(self, policy: Any, config: RTCConfig):
        self.policy = policy
        self.config = config
        self._diagnostics_enabled = bool(config.inference_diagnostics_enabled)
        self._is_pytorch = bool(getattr(policy, "_is_pytorch_model", False))
        self._fused_image_normalization_enabled = bool(
            config.fused_image_normalization_enabled and not self._is_pytorch
        )
        self._sessions: dict[str, _RTCSession] = {}
        self._lock = threading.Lock()
        self._last_normalized_actions: np.ndarray | None = None
        self._last_denoising_steps: int | None = None
        self._last_denoising_steps_source = "unknown"
        self._last_sampler_wall_ms: float | None = None
        self._last_sampler_started_at: float | None = None
        self._last_sampler_finished_at: float | None = None
        self._last_input_transform_ms: float | None = None
        self._last_input_transform_step_ms: dict[str, float] | None = None
        self._last_input_transform_finished_at: float | None = None
        self._last_observation_from_dict_started_at: float | None = None
        self._last_observation_from_dict_finished_at: float | None = None
        if (
            config.parallel_image_resize_enabled
            and type(policy).__module__.startswith("openpi.")
        ):
            from openpi import transforms as openpi_transforms

            input_transform = getattr(policy, "_input_transform", None)
            if isinstance(input_transform, openpi_transforms.CompositeTransform):
                steps = list(input_transform.transforms)
                resize_indices = [
                    index for index, step in enumerate(steps)
                    if isinstance(step, openpi_transforms.ResizeImages)
                ]
                if len(resize_indices) == 1:
                    index = resize_indices[0]
                    steps[index] = _ParallelResizeImages(steps[index])
                    policy._input_transform = replace(
                        input_transform, transforms=tuple(steps)
                    )
        if self._diagnostics_enabled:
            input_transform = getattr(policy, "_input_transform", None)
            if callable(input_transform):
                policy._input_transform = _TimedInputTransform(input_transform, self)
        if (
            type(policy).__module__.startswith("openpi.")
            and (self._diagnostics_enabled or self._fused_image_normalization_enabled)
        ):
            _install_observation_conversion()
        model = getattr(policy, "_model", None)
        if model is None:
            raise TypeError("OpenPI Policy does not expose its model")
        if self._is_pytorch:
            patch_pytorch_model(model, config)
            sample_actions = model.sample_actions
        else:
            patch_jax_model(model, config)
            # JAX policies cache nnx_utils.module_jit(model.sample_actions) in
            # their constructor. Rebuild that wrapper after patching the
            # bound method, then keep a Python-side normalized-action copy for
            # the next request's per-session RTC prefix.
            try:
                from openpi.shared import nnx_utils

                sample_actions = nnx_utils.module_jit(model.sample_actions)
            except ImportError as exc:  # pragma: no cover - deployment-only path
                raise RuntimeError("RTC JAX adapter requires OpenPI's nnx_utils") from exc
        jax_step_samplers: dict[int, Any] = {}

        def sampler_for_steps(steps: int) -> Any:
            """Bind JAX's Python step count before tracing the model method."""
            sampler = jax_step_samplers.pop(steps, None)
            if sampler is None:
                original_method = model.sample_actions.__func__

                def fixed_steps(module: Any, *args: Any, **kwargs: Any) -> Any:
                    return original_method(module, *args, num_steps=steps, **kwargs)

                sampler = nnx_utils.module_jit(
                    types.MethodType(fixed_steps, model)
                )
            jax_step_samplers[steps] = sampler
            if len(jax_step_samplers) > 4:
                jax_step_samplers.pop(next(iter(jax_step_samplers)))
            return sampler

        # Inspect the patched Python sampler, not the JAX jit wrapper, so an
        # upstream explicit num_steps override is visible in each result.
        sampler_signature = (
            inspect.signature(model.sample_actions) if self._diagnostics_enabled else None
        )
        steps_parameter = (
            sampler_signature.parameters.get("num_steps")
            if sampler_signature is not None else None
        )

        def capture_normalized_actions(*args: Any, **kwargs: Any):
            self._last_normalized_actions = None
            if self._diagnostics_enabled and steps_parameter is not None:
                try:
                    bound = sampler_signature.bind_partial(*args, **kwargs)
                    explicit = "num_steps" in bound.arguments
                    raw_steps = (
                        bound.arguments["num_steps"]
                        if explicit
                        else steps_parameter.default
                    )
                    if raw_steps is not inspect.Parameter.empty:
                        self._last_denoising_steps = int(raw_steps)
                        self._last_denoising_steps_source = (
                            "explicit" if explicit else "sampler_default"
                        )
                except (TypeError, ValueError, OverflowError):
                    # Diagnostics must never prevent an otherwise valid infer.
                    pass
            sampler_started = time.monotonic() if self._diagnostics_enabled else None
            if sampler_started is not None:
                self._last_sampler_started_at = sampler_started
            selected_sampler = sample_actions
            if not self._is_pytorch and "num_steps" in kwargs:
                steps = int(kwargs.pop("num_steps"))
                if not 1 <= steps <= 50:
                    raise ValueError("denoising steps must be in [1, 50]")
                # Only the trained clean-prefix sampler accepts a traced step
                # count; guided RTC patches a sampler that needs a Python int.
                if (self.config.mode == "trained"
                        and getattr(model, "supports_dynamic_denoising_steps", False) is True):
                    # Fixed scalar shape/dtype across startup warmup and live
                    # updates: changing 5 -> 2 must not compile another model.
                    kwargs["num_steps"] = np.asarray(steps, dtype=np.int32)
                else:
                    # Stock samplers still use Python validation/loop bounds.
                    selected_sampler = sampler_for_steps(steps)
            output = selected_sampler(*args, **kwargs)
            raw_output = output
            if hasattr(raw_output, "detach"):
                raw_output = raw_output.detach().float().cpu().numpy()
            self._last_normalized_actions = np.asarray(raw_output, dtype=np.float32)
            # The existing host conversion above already waits for JAX/PyTorch
            # output. This timer adds no GPU synchronization of its own.
            if sampler_started is not None:
                self._last_sampler_finished_at = time.monotonic()
                self._last_sampler_wall_ms = (
                    self._last_sampler_finished_at - sampler_started
                ) * 1000.0
            return output

        # Policy.__init__ cached the old bound method in _sample_actions.
        policy._sample_actions = capture_normalized_actions

    def _session_temporal_rng(self, session_id: str, session: _RTCSession) -> Any | None:
        """Return a stable per-session JAX key for adjacent chunk consistency."""
        if self._is_pytorch or not bool(self.config.temporal_consistency):
            return None
        if session.temporal_rng is not None:
            return session.temporal_rng
        try:
            import jax
        except ImportError:  # pragma: no cover - only relevant on non-JAX hosts
            return None
        digest = hashlib.blake2s(
            f"{int(self.config.temporal_seed)}:{session_id}".encode("utf-8"),
            digest_size=4,
        ).digest()
        seed = int.from_bytes(digest, "little", signed=False)
        # ``jax.random.key`` is the typed-key API used by current OpenPI
        # releases.  Keep a legacy fallback for older JAX installations that
        # only expose ``PRNGKey``.
        key_factory = getattr(jax.random, "key", None)
        session.temporal_rng = (
            key_factory(seed) if callable(key_factory) else jax.random.PRNGKey(seed)
        )
        return session.temporal_rng

    @property
    def metadata(self) -> dict[str, Any]:
        return getattr(self.policy, "metadata", {})

    def _normalize_rtc_config(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Use client-owned RTC configuration; model dimensions remain authoritative."""
        enabled = bool(raw.get("enabled", False)) and bool(self.config.enabled)
        try:
            requested_horizon = int(raw.get("execution_horizon", self.config.execution_horizon))
        except (TypeError, ValueError):
            requested_horizon = self.config.execution_horizon
        try:
            requested_weight = float(
                raw.get("max_guidance_weight", self.config.max_guidance_weight)
            )
        except (TypeError, ValueError):
            requested_weight = self.config.max_guidance_weight
        if not math.isfinite(requested_weight) or requested_weight <= 0:
            requested_weight = self.config.max_guidance_weight
        schedule = str(
            raw.get("prefix_attention_schedule", self.config.prefix_attention_schedule)
            or self.config.prefix_attention_schedule
        ).strip().lower()
        if schedule not in {"zeros", "ones", "linear", "exp"}:
            schedule = self.config.prefix_attention_schedule
        return {
            "enabled": enabled,
            "execution_horizon": max(1, requested_horizon),
            # The client owns runtime RTC strength.  The server-side value is
            # only the default used when the client omits a config; silently
            # clamping an explicitly requested weight makes the handshake lie
            # and prevents per-client tuning.  Keep only the finite positive
            # domain check here; the sampler itself still bounds NaN/Inf.
            "max_guidance_weight": max(0.001, requested_weight),
            "prefix_attention_schedule": schedule,
        }

    def _apply_model_runtime_config(self, config: dict[str, Any]) -> None:
        """Apply client-owned guidance knobs while the inference lock is held."""
        model = getattr(self.policy, "_model", None)
        if model is None:
            return
        if bool(getattr(self.policy, "_is_pytorch_model", False)):
            processor = getattr(model, "_rtc_processor", None)
            if processor is not None:
                processor.config = replace(
                    processor.config,
                    max_guidance_weight=float(config["max_guidance_weight"]),
                    prefix_attention_schedule=str(config["prefix_attention_schedule"]),
                )
        else:
            model._rtc_max_guidance_weight = float(config["max_guidance_weight"])
            model._rtc_prefix_attention_schedule = str(config["prefix_attention_schedule"])

    def infer(self, observation: dict[str, Any]) -> dict[str, Any]:
        adapter_started = time.monotonic() if self._diagnostics_enabled else None
        client = observation.get("client_metadata")
        client = client if isinstance(client, dict) else {}
        rtc = client.get("rtc")
        rtc = rtc if isinstance(rtc, dict) else {}
        session_id = str(rtc.get("session_id") or client.get("source_name") or "default")
        delay = max(0, int(rtc.get("inference_delay_steps", 0) or 0))
        offset = max(0, int(rtc.get("previous_chunk_offset_steps", 0) or 0))
        client_previous_generation = rtc.get("previous_chunk_generation")
        try:
            client_previous_generation = (
                None
                if client_previous_generation is None
                else int(client_previous_generation)
            )
        except (TypeError, ValueError):
            client_previous_generation = None

        requested_generation = rtc.get("inference_generation")
        try:
            requested_generation = (
                None if requested_generation is None else int(requested_generation)
            )
        except (TypeError, ValueError):
            requested_generation = None

        old_generation = None
        old_origin_state = None
        current_origin_state = None
        expected_absolute_first = None
        reanchored_first = None
        reanchored = False
        reanchor_error = None
        prefix_fallback_reason = None
        prefix_source = str(rtc.get("prefix_source", "server_previous_chunk"))
        client_plan_id = None
        if prefix_source not in {"server_previous_chunk", "client_planner"}:
            raise ValueError("unsupported RTC prefix source")

        lock_requested = time.monotonic() if self._diagnostics_enabled else None
        with self._lock:
            lock_acquired = time.monotonic() if self._diagnostics_enabled else None
            session = self._sessions.setdefault(session_id, _RTCSession())
            raw_rtc_config = rtc.get("config")
            if isinstance(raw_rtc_config, dict):
                raw_revision = rtc.get("config_revision", raw_rtc_config.get("revision"))
                try:
                    config_revision = None if raw_revision is None else int(raw_revision)
                except (TypeError, ValueError):
                    config_revision = None
                if session.rtc_config is None or config_revision != session.rtc_config_revision:
                    session.rtc_config = self._normalize_rtc_config(raw_rtc_config)
                    session.rtc_config_revision = config_revision
            elif session.rtc_config is None:
                # Backward-compatible path for clients that predate the
                # session-level config envelope.
                session.rtc_config = self._normalize_rtc_config(rtc)
                session.rtc_config_revision = None
            rtc_config = session.rtc_config or self._normalize_rtc_config({})
            enabled = bool(rtc_config["enabled"])
            execution_horizon = int(rtc_config["execution_horizon"])
            # A trained joint checkpoint is conditioned on the executable
            # prefix. Reusing the server's previous raw model chunk mixes a
            # different origin and can make the policy chase an unexecuted
            # trajectory. Fail closed instead of silently accepting that
            # legacy prefix source.
            if (enabled and self.config.mode == "trained"
                    and self.config.reanchor_action_mask is not None
                    and not self.config.delivery_reanchor_arm_count
                    and prefix_source != "client_planner"):
                raise ValueError(
                    "trained joint RTC requires prefix_source=client_planner; "
                    "server_previous_chunk is unsafe"
                )
            model_horizon = getattr(getattr(self.policy, "_model", None), "action_horizon", None)
            if model_horizon is not None and execution_horizon > int(model_horizon):
                raise ValueError("RTC execution horizon exceeds model action chunk")
            if enabled and self.config.mode == "trained":
                model_horizon = int(getattr(self.policy._model, "action_horizon"))
                maximum = self.config.training_max_delay
                if maximum >= model_horizon or execution_horizon > model_horizon:
                    raise ValueError("trained RTC prefix/horizon must fit the model action chunk")
                if delay > maximum or delay < 0:
                    raise ValueError(f"RTC inference delay {delay} exceeds trained maximum {maximum}")
                if delay > execution_horizon:
                    raise ValueError("RTC inference delay exceeds the configured execution horizon")
            self._apply_model_runtime_config(rtc_config)

            prompt = observation.get("prompt")
            if prompt is not None and str(prompt).strip():
                session.prompt = str(prompt).strip()[:500]
                raw_prompt_revision = client.get("prompt_revision")
                try:
                    session.prompt_revision = (
                        None if raw_prompt_revision is None else int(raw_prompt_revision)
                    )
                except (TypeError, ValueError):
                    session.prompt_revision = None
            elif session.prompt:
                observation = dict(observation)
                observation["prompt"] = session.prompt

            # RTC and transport metadata are consumed above. OpenPI's input
            # transform walks every observation leaf twice (once for prefix
            # re-anchoring and once for inference), although client_metadata
            # is not a model feature. Keep the image/state/prompt payload intact
            # while excluding that potentially large telemetry tree.
            model_observation = dict(observation)
            model_observation.pop("client_metadata", None)

            previous = session.normalized_actions
            previous_absolute = session.absolute_actions
            old_generation = session.generation
            if session.origin_state is not None:
                old_origin_state = session.origin_state.copy()
            previous_left_over = None
            generation_matches = (
                previous is not None
                and session.generation is not None
                and client_previous_generation == session.generation
            )
            if enabled and prefix_source == "client_planner":
                if (self.config.mode != "trained" or self.config.reanchor_action_mask is None
                        or self.config.delivery_reanchor_arm_count):
                    raise ValueError("client planner prefixes require trained joint RTC")
                supplied = rtc.get("planned_prefix")
                # Explicitly absent means startup/hold: never fall back to the
                # server's unexecuted model output in this protocol.
                if supplied is not None:
                    if not isinstance(supplied, dict):
                        raise ValueError("invalid client planner prefix envelope")
                    absolute_prefix = np.asarray(supplied.get("actions"), dtype=np.float32)
                    dim = len(self.config.reanchor_action_mask)
                    if (delay <= 0 or absolute_prefix.shape != (delay, dim)
                            or not np.isfinite(absolute_prefix).all()):
                        raise ValueError("client planner prefix must be finite delay_steps x physical_action_dim")
                    hz = float(supplied.get("action_hz", 0))
                    offsets = np.asarray(supplied.get("sample_offsets_s"), dtype=float)
                    policy_hz = float(getattr(self.policy, "metadata", {}).get("action_hz", hz))
                    if (not np.isfinite(hz) or hz <= 0 or abs(hz-policy_hz) > 1e-6
                            or offsets.shape != (delay,)
                            or not np.allclose(offsets, (np.arange(delay)+1)/hz, rtol=0, atol=1e-7)):
                        raise ValueError("client planner prefix has an incompatible action time grid")
                    client_plan_id = supplied.get("plan_id")
                    if not isinstance(client_plan_id, str) or not client_plan_id:
                        raise ValueError("client planner prefix requires a plan_id")
                    model_dim = int(getattr(self.policy._model, "action_dim",
                                           previous.shape[1] if previous is not None else dim))
                    # Encode ALL supplied dimensions, including the newly
                    # planned gripper. This is not joint-only re-anchoring of
                    # the old server chunk's normalized values.
                    previous_left_over = _reanchor_normalized_actions(
                        self.policy, model_observation,
                        np.zeros((delay, model_dim), dtype=np.float32),
                        absolute_prefix, tuple(True for _ in range(dim)))
                    expected_absolute_first = absolute_prefix[0].copy()
                    reanchored = True
            elif enabled and generation_matches:
                offset = min(offset, len(previous))
                previous_left_over = previous[offset:].copy()
                if previous_left_over.size and self.config.reanchor_action_mask is not None:
                    try:
                        if previous_absolute is None:
                            raise ValueError("previous absolute action chunk is unavailable")
                        if len(previous_absolute) != len(previous):
                            raise ValueError(
                                "previous normalized and absolute action chunks have different lengths"
                            )
                        remaining_absolute = previous_absolute[offset:].copy()
                        if len(remaining_absolute) != len(previous_left_over):
                            raise ValueError("previous absolute overlap does not match RTC offset")
                        previous_left_over = _reanchor_normalized_actions(
                            self.policy,
                            model_observation,
                            previous_left_over,
                            remaining_absolute,
                            self.config.reanchor_action_mask,
                        )
                        reanchored = True
                        expected_absolute_first = remaining_absolute[0].copy()
                        reanchored_first = previous_left_over[0].copy()
                    except Exception as exc:
                        # Reusing the old-origin normalized prefix is unsafe for
                        # chunk-origin actions.  Fail this request open (normal
                        # inference without RTC guidance) instead.
                        reanchor_error = f"{type(exc).__name__}: {exc}"
                        logger.warning(
                            "RTC re-anchoring disabled for session %s generation %s: %s",
                            session_id,
                            client_previous_generation,
                            reanchor_error,
                        )
                        previous_left_over = None
            previous_steps = 0 if previous_left_over is None else len(previous_left_over)
            if previous_left_over is not None and previous_steps:
                # Keep the JAX sampler's input shape fixed.  Passing a sliced
                # chunk directly would trigger a new jit compilation whenever
                # the client offset changes.  The explicit step count keeps
                # padded rows out of RTC guidance.
                horizon = int(getattr(self.policy._model, "action_horizon",
                                      len(previous) if previous is not None else previous_steps))
                padded_previous = np.zeros((horizon, previous_left_over.shape[1]), dtype=np.float32)
                padded_previous[:previous_steps] = previous_left_over
                previous_left_over = padded_previous

            sample_kwargs = dict(getattr(self.policy, "_sample_kwargs", {}) or {})
            if enabled and previous_left_over is not None and previous_steps:
                if self.config.mode == "trained" and previous_steps < delay:
                    # A request can arrive after the robot has consumed more
                    # of the previous chunk than the client could report in
                    # its prefix.  Rejecting the whole RPC causes a reconnect
                    # and leaves the actuator without a fresh target.  Drop
                    # RTC guidance for this sample instead; the freshly
                    # inferred chunk is still a valid ordinary policy output
                    # and the next request can resume RTC once a full prefix
                    # is available.  Never fabricate or pad an executed
                    # prefix to satisfy the trained sampler.
                    prefix_fallback_reason = (
                        "previous action prefix is shorter than the measured RTC delay"
                    )
                    logger.warning(
                        "RTC prefix unavailable for session %s generation %s: "
                        "have %s steps, measured delay %s; running unguided inference",
                        session_id,
                        requested_generation,
                        previous_steps,
                        delay,
                    )
                    for key in (
                        "prev_chunk_left_over",
                        "previous_left_over_steps",
                        "inference_delay",
                        "execution_horizon",
                        "rtc_max_guidance_weight",
                        "rtc_prefix_attention_schedule_id",
                    ):
                        sample_kwargs.pop(key, None)
                else:
                    sample_kwargs.update(
                        {
                            "prev_chunk_left_over": previous_left_over,
                            "previous_left_over_steps": previous_steps,
                            "inference_delay": delay,
                            "execution_horizon": execution_horizon,
                            "rtc_max_guidance_weight": float(rtc_config["max_guidance_weight"]),
                            "rtc_prefix_attention_schedule_id": {
                                "zeros": 0,
                                "ones": 1,
                                "linear": 2,
                                "exp": 3,
                            }[str(rtc_config["prefix_attention_schedule"])],
                        }
                    )
            else:
                sample_kwargs.pop("prev_chunk_left_over", None)
                sample_kwargs.pop("previous_left_over_steps", None)
                sample_kwargs.pop("inference_delay", None)
                sample_kwargs.pop("execution_horizon", None)
                sample_kwargs.pop("rtc_max_guidance_weight", None)
                sample_kwargs.pop("rtc_prefix_attention_schedule_id", None)
            old_kwargs = getattr(self.policy, "_sample_kwargs", {})
            self.policy._sample_kwargs = sample_kwargs
            temporal_rng = self._session_temporal_rng(session_id, session)
            if temporal_rng is not None:
                # The upstream JAX Policy advances its private RNG during
                # inference.  Reassigning the same session key before each
                # receding-horizon request mirrors piper-pi05-client's
                # temporal-consistency wrapper without sharing keys between
                # independent robot sessions.
                self.policy._rng = temporal_rng
            self._last_denoising_steps = None
            self._last_denoising_steps_source = "unknown"
            self._last_sampler_wall_ms = None
            self._last_sampler_started_at = None
            self._last_sampler_finished_at = None
            self._last_input_transform_ms = None
            self._last_input_transform_step_ms = None
            self._last_input_transform_finished_at = None
            self._last_observation_from_dict_started_at = None
            self._last_observation_from_dict_finished_at = None
            openpi_started = time.monotonic() if self._diagnostics_enabled else None
            timing_token = _observation_timing_owner.set(self) if (
                self._diagnostics_enabled or self._fused_image_normalization_enabled
            ) else None
            try:
                result = dict(self.policy.infer(model_observation))
            finally:
                if timing_token is not None:
                    _observation_timing_owner.reset(timing_token)
                self.policy._sample_kwargs = old_kwargs
            openpi_finished = time.monotonic() if self._diagnostics_enabled else None
            denoising_steps = self._last_denoising_steps
            denoising_steps_source = self._last_denoising_steps_source
            sampler_wall_ms = self._last_sampler_wall_ms
            sampler_started = self._last_sampler_started_at
            sampler_finished = self._last_sampler_finished_at
            input_transform_ms = self._last_input_transform_ms
            input_transform_step_ms = self._last_input_transform_step_ms
            input_transform_finished = self._last_input_transform_finished_at
            observation_started = self._last_observation_from_dict_started_at
            observation_finished = self._last_observation_from_dict_finished_at

            normalized = self._last_normalized_actions
            if normalized is None:
                raise RuntimeError("RTC model did not expose its normalized action chunk")
            normalized = np.asarray(normalized, dtype=np.float32)
            if normalized.ndim == 3 and normalized.shape[0] == 1:
                normalized = normalized[0]
            if normalized.ndim != 2 or not np.all(np.isfinite(normalized)):
                raise RuntimeError(f"RTC normalized action chunk is invalid: {normalized.shape}")

            absolute = np.asarray(result.get("actions"), dtype=np.float32)
            if absolute.ndim == 3 and absolute.shape[0] == 1:
                absolute = absolute[0]
            absolute_valid = (
                absolute.ndim == 2
                and absolute.shape[0] == normalized.shape[0]
                and np.all(np.isfinite(absolute))
            )
            if self.config.reanchor_action_mask is not None:
                required_dim = len(self.config.reanchor_action_mask)
                absolute_valid = absolute_valid and absolute.shape[1] >= required_dim
                if not absolute_valid:
                    raise RuntimeError(
                        "RTC absolute action chunk is invalid for re-anchoring: "
                        f"absolute={absolute.shape} normalized={normalized.shape} "
                        f"required_dim={required_dim}"
                    )

            raw_origin_state = observation.get("state")
            if raw_origin_state is not None:
                candidate_origin = np.asarray(raw_origin_state, dtype=np.float32)
                if candidate_origin.ndim == 1 and np.all(np.isfinite(candidate_origin)):
                    current_origin_state = candidate_origin.copy()

            if self.config.delivery_reanchor_arm_count:
                # Delivery wire output is 7D per arm, relative to this request's
                # origin. Cache physical 10D EEF targets, not these deltas, so
                # the next request can run the normal input transforms around
                # its NEW origin. SO(3) composition is handled by the contract.
                from bimanual_vla.data.action_conventions import chunk_origin_deltas_to_absolute_eef_targets
                absolute = chunk_origin_deltas_to_absolute_eef_targets(
                    current_origin_state, absolute,
                    arm_count=self.config.delivery_reanchor_arm_count)
                absolute_valid = True

            session.normalized_actions = normalized.copy()
            session.absolute_actions = absolute.copy() if absolute_valid else None
            session.origin_state = (
                current_origin_state.copy() if current_origin_state is not None else None
            )

            # Keep the local RTC generation contract backward compatible.  The
            # robot client normally sends ``inference_generation`` in the
            # request, but older/alternate policy wrappers may return the
            # generation in the inference result instead.  Losing that value
            # silently disables prefix reuse on the next request.
            result_generation = result.get("inference_generation")
            result_rtc = result.get("rtc")
            if result_generation is None and isinstance(result_rtc, dict):
                result_generation = result_rtc.get("inference_generation")
            if result_generation is None:
                result_generation = requested_generation
            try:
                session.generation = (
                    None if result_generation is None else int(result_generation)
                )
            except (TypeError, ValueError):
                session.generation = requested_generation

        new_absolute_first = None
        result_actions = np.asarray(absolute if self.config.delivery_reanchor_arm_count
                                    else result.get("actions"), dtype=np.float32)
        if result_actions.ndim == 3 and result_actions.shape[0] == 1:
            result_actions = result_actions[0]
        if result_actions.ndim == 2 and len(result_actions):
            new_absolute_first = result_actions[0].copy()

        diagnostic_mask = self.config.reanchor_action_mask
        if self.config.delivery_reanchor_arm_count:
            # Absolute EEF states are 10D per arm; the model mask is 7D.
            # These distance diagnostics use XYZ only, not rotation6d entries.
            diagnostic_mask = tuple(([True] * 3 + [False] * 7) * self.config.delivery_reanchor_arm_count)
        origin_shift_l2 = _masked_l2(
            old_origin_state,
            current_origin_state,
            diagnostic_mask,
        )
        position_boundary_jump_l2 = _masked_l2(
            expected_absolute_first,
            new_absolute_first,
            diagnostic_mask,
        )

        result["rtc"] = {
            "enabled": bool(
                enabled and previous_left_over is not None and previous_steps
                and prefix_fallback_reason is None
            ),
            "mode": self.config.mode,
            "prefix_source": prefix_source,
            "client_plan_id": client_plan_id,
            "training_max_delay": self.config.training_max_delay,
            "algorithm": ("real_time_chunking_clean_prefix" if self.config.mode == "trained" else
                          "real_time_chunking_prefix_guidance"),
            "reanchored": reanchored,
            "reanchor_representation": ("absolute_eef_target" if self.config.delivery_reanchor_arm_count
                                        else "absolute_joint_target" if self.config.reanchor_action_mask else None),
            "reanchor_error": reanchor_error,
            "fallback_reason": prefix_fallback_reason,
            "physical_action_dim": self.config.physical_action_dim,
            "old_generation": old_generation,
            "new_generation": requested_generation,
            "inference_delay_steps": delay,
            "previous_chunk_offset_steps": offset,
            "previous_chunk_left_over_steps": previous_steps,
            "execution_horizon": execution_horizon,
            "prefix_attention_schedule": rtc_config["prefix_attention_schedule"],
            "max_guidance_weight": rtc_config["max_guidance_weight"],
            "client_config": dict(rtc_config),
            "client_config_revision": session.rtc_config_revision,
            "server_limits": {
                # These are structural/model limits, not runtime values.  The
                # client config above is intentionally reported separately.
                "model_execution_horizon": (
                    int(getattr(getattr(self.policy, "_model", None), "action_horizon", 0))
                    or None
                ),
                "training_max_delay": self.config.training_max_delay,
            },
            "old_origin_state": (
                old_origin_state.tolist() if old_origin_state is not None else None
            ),
            "new_origin_state": (
                current_origin_state.tolist() if current_origin_state is not None else None
            ),
            "origin_shift_l2": origin_shift_l2,
            "old_absolute_overlap_target": (
                expected_absolute_first.tolist()
                if expected_absolute_first is not None
                else None
            ),
            "reanchored_normalized_first_target": (
                reanchored_first.tolist() if reanchored_first is not None else None
            ),
            "new_absolute_first_target": (
                new_absolute_first.tolist() if new_absolute_first is not None else None
            ),
            "position_boundary_jump_l2": position_boundary_jump_l2,
            "temporal_consistency": {
                "enabled": bool(
                    self.config.temporal_consistency and not self._is_pytorch
                ),
                "backend": "pytorch" if self._is_pytorch else "jax",
                "session_scoped": True,
                "seed": int(self.config.temporal_seed),
            },
        }
        if self._diagnostics_enabled:
            result["rtc"].update(
                denoising_steps=denoising_steps,
                denoising_steps_source=denoising_steps_source,
                sampler_wall_ms=sampler_wall_ms,
            )
        result["prompt"] = session.prompt
        result["prompt_revision"] = session.prompt_revision
        if self._diagnostics_enabled:
            finalized = time.monotonic()
            result["model_phase_timing"] = {
                "rtc_request_parse_ms": (lock_requested - adapter_started) * 1000.0,
                "rtc_lock_wait_ms": (lock_acquired - lock_requested) * 1000.0,
                "rtc_prepare_ms": (openpi_started - lock_acquired) * 1000.0,
                "openpi_infer_ms": (openpi_finished - openpi_started) * 1000.0,
                "openpi_pre_sampler_ms": (
                    (sampler_started - openpi_started) * 1000.0
                    if sampler_started is not None else None
                ),
                "sampler_wall_ms": sampler_wall_ms,
                "openpi_post_sampler_ms": (
                    (openpi_finished - sampler_finished) * 1000.0
                    if sampler_finished is not None else None
                ),
                "rtc_finalize_ms": (finalized - openpi_finished) * 1000.0,
                "rtc_total_ms": (finalized - adapter_started) * 1000.0,
            }
            if input_transform_ms is not None:
                result["model_phase_timing"]["openpi_input_transform_ms"] = input_transform_ms
            if input_transform_step_ms is not None:
                result["model_phase_timing"]["openpi_input_transform_steps_ms"] = (
                    input_transform_step_ms
                )
            if input_transform_finished is not None and observation_started is not None:
                # JAX device transfer can finish asynchronously; this is the
                # host-side batching and transfer dispatch time, not a GPU sync.
                result["model_phase_timing"]["openpi_batch_dispatch_ms"] = (
                    observation_started - input_transform_finished
                ) * 1000.0
            if observation_started is not None and observation_finished is not None:
                result["model_phase_timing"]["openpi_observation_from_dict_ms"] = (
                    observation_finished - observation_started
                ) * 1000.0
            if observation_finished is not None and sampler_started is not None:
                result["model_phase_timing"]["openpi_sampler_setup_ms"] = (
                    sampler_started - observation_finished
                ) * 1000.0
        return result

    def reset(self) -> None:
        with self._lock:
            self._sessions.clear()
        reset = getattr(self.policy, "reset", None)
        if reset is not None:
            reset()


def build_rtc_policy(policy: Any, config: RTCConfig) -> RTCAwarePolicy:
    """Build the RTC adapter and fail loudly for unsupported model backends."""
    return RTCAwarePolicy(policy, config)

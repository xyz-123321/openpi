from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


def _pad_or_trim_rtc_actions(actions: np.ndarray, action_horizon: int, action_dim: int) -> np.ndarray:
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim == 2:
        actions = actions[None, ...]
    if actions.ndim != 3:
        raise ValueError(f"Expected RTC actions with 2 or 3 dimensions, got shape {actions.shape}")

    padded = np.zeros((actions.shape[0], action_horizon, action_dim), dtype=np.float32)
    steps = min(actions.shape[1], action_horizon)
    dims = min(actions.shape[2], action_dim)
    padded[:, :steps, :dims] = actions[:, :steps, :dims]
    return padded


def _copy_tree(tree: dict) -> dict:
    return jax.tree.map(lambda x: x, tree)


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            self._sample_actions = model.sample_actions
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._rng = rng or jax.random.key(0)

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:  # type: ignore[misc]
        rtc_prev_chunk_left_over = obs.get("rtc/prev_chunk_left_over")
        rtc_prev_chunk_left_over_actions = obs.get("rtc/prev_chunk_left_over_actions")
        rtc_prev_chunk_left_over_length = obs.get("rtc/prev_chunk_left_over_length")
        rtc_inference_delay = obs.get("rtc/inference_delay")
        rtc_execution_horizon = obs.get("rtc/execution_horizon")
        rtc_max_guidance_weight = obs.get("rtc/max_guidance_weight")

        # Make a copy since transformations may modify the inputs in place.
        inputs = _copy_tree(obs)
        inputs = self._input_transform(inputs)

        rtc_model_actions = rtc_prev_chunk_left_over
        if rtc_prev_chunk_left_over_actions is not None:
            # SO101 is trained with DeltaActions, so raw model actions are relative
            # to the *current* observation state. Convert the previous absolute
            # robot-space targets through the normal input transform so the RTC
            # prefix is expressed in the current model coordinate frame.
            rtc_inputs = _copy_tree(obs)
            rtc_inputs["actions"] = np.array(rtc_prev_chunk_left_over_actions, dtype=np.float32, copy=True)
            rtc_inputs = self._input_transform(rtc_inputs)
            rtc_model_actions = rtc_inputs["actions"]
            if rtc_prev_chunk_left_over_length is None:
                rtc_prev_chunk_left_over_length = len(np.asarray(rtc_prev_chunk_left_over_actions))

        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise

        if rtc_model_actions is not None:
            if self._is_pytorch_model:
                raise NotImplementedError("RTC websocket kwargs are only wired for JAX OpenPI policies.")
            sample_kwargs["rtc_prev_chunk_left_over"] = jnp.asarray(
                _pad_or_trim_rtc_actions(
                    rtc_model_actions,
                    self._model.action_horizon,
                    self._model.action_dim,
                )
            )
            sample_kwargs["rtc_prev_chunk_left_over_length"] = jnp.asarray(
                0 if rtc_prev_chunk_left_over_length is None else rtc_prev_chunk_left_over_length,
                dtype=jnp.int32,
            )
            sample_kwargs["rtc_inference_delay"] = jnp.asarray(
                0 if rtc_inference_delay is None else rtc_inference_delay,
                dtype=jnp.int32,
            )
            if rtc_execution_horizon is not None:
                sample_kwargs["rtc_execution_horizon"] = jnp.asarray(rtc_execution_horizon, dtype=jnp.int32)
            if rtc_max_guidance_weight is not None:
                sample_kwargs["rtc_max_guidance_weight"] = jnp.asarray(rtc_max_guidance_weight, dtype=jnp.float32)

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs),
        }
        model_time = time.monotonic() - start_time
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        raw_actions = outputs["actions"].copy()
        outputs = self._output_transform(outputs)
        outputs["raw_actions"] = raw_actions
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results

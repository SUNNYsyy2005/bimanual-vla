"""Exercise the real trained sampler control flow with a tiny identity network."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pytest

jax = pytest.importorskip("jax", reason="requires the OpenPI JAX training environment")
pytest.importorskip("openpi", reason="requires the OpenPI training environment")
import jax.numpy as jnp
import numpy as np

from bimanual_vla.deployment.rtc_policy import _rtc_sample_actions_jax
from bimanual_vla.training.openpi_model import PiperPi0


class NonRtcTrainingPaddingTest(unittest.TestCase):
    def setUp(self):
        def embed_suffix(obs, actions, time):
            self.assertEqual(time.shape, (1,))
            return actions, jnp.ones((1, 8), dtype=bool), jnp.arange(8) == 0, None

        def predict_velocity(actions):
            tail = actions[..., 14:]
            physical = jnp.broadcast_to(tail.mean(axis=-1, keepdims=True), actions[..., :14].shape)
            padding = jnp.ones_like(tail) * (3 + 0.5 * actions[..., :1])
            return jnp.concatenate((physical, padding), axis=-1)

        self.model = SimpleNamespace(
            rtc_training_max_delay=0, action_horizon=8, action_dim=32,
            loss_action_dim=14, match_action_padding=True,
            embed_prefix=lambda obs: (jnp.zeros((1, 1, 32)),
                jnp.ones((1, 1), dtype=bool), jnp.zeros((1,), dtype=bool)),
            embed_suffix=embed_suffix,
            PaliGemma=SimpleNamespace(llm=lambda embeddings, **kwargs: (embeddings, {})),
            action_out_proj=predict_velocity,
            _rtc_physical_action_dim=None, _rtc_max_guidance_weight=0.1,
        )
        self.observation = SimpleNamespace(state=jnp.zeros((1, 32)))
        self.noise = jnp.ones((1, 8, 32))
        preprocess = patch(
            "bimanual_vla.training.openpi_model.model_lib.preprocess_observation",
            side_effect=lambda rng, obs, train: obs,
        )
        preprocess.start()
        self.addCleanup(preprocess.stop)

    def sample(self, sampler, **kwargs):
        return np.asarray(sampler(
            self.model, jax.random.key(0), self.observation,
            num_steps=5, noise=self.noise, **kwargs,
        ))

    def test_both_samplers_use_training_padding_at_every_step(self):
        for sampler in (PiperPi0.sample_actions, _rtc_sample_actions_jax):
            with self.subTest(sampler=sampler.__name__):
                result = self.sample(sampler)
                # The physical velocity reads the padding, which follows
                # 1, .8, .6, .4, .2 even when its predicted velocity differs.
                np.testing.assert_allclose(result[..., :14], 0.4, atol=1e-6)
                np.testing.assert_array_equal(result[..., 14:], 0.0)

    def test_guidance_uses_only_supervised_targets(self):
        previous = np.zeros((8, 32), dtype=np.float32)
        clean = self.sample(_rtc_sample_actions_jax, prev_chunk_left_over=previous)
        previous[..., 14:] = 7.0
        dirty = self.sample(_rtc_sample_actions_jax, prev_chunk_left_over=previous)
        np.testing.assert_array_equal(clean, dirty)
        self.assertGreater(float(np.max(np.abs(clean[..., :14] - 0.4))), 0.01)


class TrainedPrefixPaddingTest(unittest.TestCase):
    @staticmethod
    def sample(previous, delay, physical_dim=14):
        model = SimpleNamespace(
            rtc_training_max_delay=10, action_horizon=8, action_dim=32,
            loss_action_dim=physical_dim,
            embed_prefix=lambda obs: (jnp.zeros((1, 1, 32)),
                jnp.ones((1, 1), dtype=bool), jnp.zeros((1,), dtype=bool)),
            embed_suffix=lambda obs, actions, time: (actions,
                jnp.ones((1, 8), dtype=bool), jnp.arange(8) == 0, None),
            PaliGemma=SimpleNamespace(llm=lambda embeddings, **kwargs: (embeddings, {})),
            action_out_proj=lambda values: values,
        )
        with patch("bimanual_vla.training.openpi_model.model_lib.preprocess_observation",
                   side_effect=lambda rng, obs, train: obs):
            return np.asarray(PiperPi0.sample_actions(model, jax.random.key(0),
                SimpleNamespace(state=jnp.zeros((1, 32))), num_steps=5,
                noise=jnp.ones((1, 8, 32)), prev_chunk_left_over=previous,
                inference_delay=delay))

    def test_nonzero_padding_cannot_contaminate_clean_prefix(self):
        previous = np.full((8, 32), 0.3, dtype=np.float32)
        previous[:, 14:] = 7.0
        result = self.sample(previous, 3)
        np.testing.assert_array_equal(result[0, :3, :14], previous[:3, :14])
        np.testing.assert_array_equal(result[0, :3, 14:], np.zeros((3, 18)))
        # Physical postfix actions retain their noise/flow distribution. The
        # trained sampler explicitly zeros nonphysical output dimensions.
        np.testing.assert_allclose(result[0, 3:, :14], 0.8 ** 5, atol=1e-6)
        np.testing.assert_array_equal(result[0, 3:, 14:], np.zeros((5, 18)))
        np.testing.assert_array_equal(previous[:, 14:], np.full((8, 18), 7.0))

    def test_no_prefix_output_is_unchanged(self):
        dirty = np.full((8, 32), 9.0, dtype=np.float32)
        np.testing.assert_array_equal(self.sample(dirty, 0), self.sample(None, 0))

    def test_full_width_physical_actions_are_preserved(self):
        previous = np.full((8, 32), 0.7, dtype=np.float32)
        result = self.sample(previous, 3, physical_dim=32)
        np.testing.assert_array_equal(result[0, :3], previous[:3])

    def test_dynamic_step_counts_reuse_one_trace_and_preserve_sampler_math(self):
        model = SimpleNamespace(
            rtc_training_max_delay=10, action_horizon=8, action_dim=32, loss_action_dim=14,
            embed_prefix=lambda obs: (jnp.zeros((1, 1, 32)),
                jnp.ones((1, 1), dtype=bool), jnp.zeros((1,), dtype=bool)),
            embed_suffix=lambda obs, actions, time: (actions,
                jnp.ones((1, 8), dtype=bool), jnp.arange(8) == 0, None),
            PaliGemma=SimpleNamespace(llm=lambda embeddings, **kwargs: (embeddings, {})),
            action_out_proj=lambda values: values)
        traces = []
        def sample(steps):
            traces.append(True)
            return PiperPi0.sample_actions(model, jax.random.key(0),
                SimpleNamespace(state=jnp.zeros((1, 32))), num_steps=steps,
                noise=jnp.ones((1, 8, 32)))
        compiled = jax.jit(sample)
        with patch('bimanual_vla.training.openpi_model.model_lib.preprocess_observation',
                   side_effect=lambda rng, obs, train: obs):
            for steps in (5, 2, 7, 2):
                result = np.asarray(compiled(np.asarray(steps, dtype=np.int32)))
                np.testing.assert_allclose(result[..., :14], (1.-1./steps)**steps, atol=1e-6)
                np.testing.assert_array_equal(result[..., 14:], 0.)
        self.assertEqual(len(traces), 1)


if __name__ == "__main__":
    unittest.main()

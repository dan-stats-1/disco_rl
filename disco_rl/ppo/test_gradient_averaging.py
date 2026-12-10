"""Verify whole-tree normalisation, cancellation and controlled comparison arms."""

import ast
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from disco_rl.ppo import gradient_averaging
from disco_rl.ppo import PPOConfig, train_ppo
from disco_rl.ppo.meta_training import _aggregate_meta_gradients
from disco_rl.ppo.meta_training import MetaTrainingConfig, train_meta
from disco_rl.ppo.test_imitation import small_agent_settings
from disco_rl.ppo.test_ppo import get_env


class GradientAggregationTest(unittest.TestCase):

  def test_whole_tree_norms_and_cancellation_without_renormalising_mean(self):
    gradients = [
        {'a': jnp.array([3.0]), 'b': jnp.array([4.0])},
        {'a': jnp.array([-30.0]), 'b': jnp.array([-40.0])},
    ]
    raw, norms = _aggregate_meta_gradients(gradients, 'raw', 1e-8)
    balanced, _ = _aggregate_meta_gradients(gradients, 'normalised', 1e-8)
    np.testing.assert_array_equal(norms, [5, 50])
    np.testing.assert_allclose(raw['a'], [-13.5])
    np.testing.assert_allclose(raw['b'], [-18])
    for leaf in jax.tree.leaves(balanced):
      np.testing.assert_array_equal(leaf, [0])
    average, _ = _aggregate_meta_gradients([
        {'x': jnp.array([1.0, 0.0])}, {'x': jnp.array([0.0, 20.0])},
    ], 'normalised', 1e-8)
    np.testing.assert_allclose(average['x'], [0.5, 0.5])

  def test_zero_tiny_and_nonfinite_gradients(self):
    averaged, norms = _aggregate_meta_gradients([
        {'x': jnp.array([0.0])}, {'x': jnp.array([1e-12])},
    ], 'normalised', 1e-8)
    np.testing.assert_allclose(averaged['x'], [5e-5], rtol=1e-6)
    self.assertEqual(norms[0], 0)
    with self.assertRaises(FloatingPointError):
      _aggregate_meta_gradients([{'x': jnp.array([np.nan])}], 'normalised', 1e-8)
    for mode, floor in (('other', 1e-8), ('raw', 0), ('raw', np.inf)):
      with self.subTest(mode=mode, floor=floor), self.assertRaises(ValueError):
        _aggregate_meta_gradients([{'x': jnp.zeros(1)}], mode, floor)
    with self.assertRaisesRegex(ValueError, 'raw averaging only'):
      train_meta(None, None, contribution_every=1, gradient_aggregation='normalised')


class GradientAveragingComparisonTest(unittest.TestCase):

  def tearDown(self):
    plt.close('all')

  def test_real_arms_match_initialisation_and_notebook_exports(self):
    with redirect_stdout(StringIO()):
      teacher = train_ppo(get_env, PPOConfig(
          seeds=(302,), num_updates=1, num_envs=1, horizon=8,
          epochs=1, num_minibatches=1, eval_every=1, eval_num_envs=1,
          eval_steps=7, checkpoint_steps=(),
      ))
    settings = small_agent_settings()
    settings.learning_rate = 0.0005
    config = MetaTrainingConfig(
        seeds=(511, 512), num_updates=2, num_inner_steps=1, num_envs=1,
        rollout_len=8, eval_every=1, eval_num_envs=1, eval_steps=7,
        fresh_seeds=(521,), fresh_updates=1,
    )
    before_teacher = jax.tree.map(lambda x: np.array(x, copy=True), teacher.final_params)
    with tempfile.TemporaryDirectory() as directory:
      output = Path(directory) / 'comparison'
      with redirect_stdout(StringIO()):
        comparison = gradient_averaging.compare_gradient_averaging(
            teacher, settings, config, output,
        )
        baseline = train_meta(teacher, settings, config)
      raw, normalised = comparison.runs['raw'], comparison.runs['normalised']
      pd.testing.assert_frame_equal(raw.training, baseline.training, check_exact=True)
      for a, b in zip(jax.tree.leaves(raw.final_meta_params), jax.tree.leaves(baseline.final_meta_params)):
        np.testing.assert_array_equal(a, b)
      pd.testing.assert_frame_equal(
          raw.evaluation[raw.evaluation['update'] == 0],
          normalised.evaluation[normalised.evaluation['update'] == 0],
      )
      for a, b in zip(jax.tree.leaves(before_teacher), jax.tree.leaves(teacher.final_params)):
        np.testing.assert_array_equal(a, b)
      self.assertEqual(settings.hyper_params.y_cost, 1)
      self.assertIsNot(raw.trainer, normalised.trainer)
      table = normalised.aggregation_diagnostics
      self.assertEqual(len(table), 4)
      self.assertEqual(set(table['mode']), {'normalised'})
      np.testing.assert_allclose(
          table.contribution_norm,
          table.raw_gradient_norm / np.maximum(table.raw_gradient_norm, table.norm_floor),
      )
      np.testing.assert_allclose(
          table[~table.below_floor].contribution_norm, 1,
      )
      self.assertTrue(np.isfinite(normalised.training.select_dtypes('number')).all().all())
      self.assertEqual(len(comparison.summary), 12)
      for mode in ('raw', 'normalised'):
        metadata = pd.read_csv(output / mode / 'configuration.csv').iloc[0]
        self.assertEqual(metadata.gradient_aggregation, mode)
        self.assertEqual(metadata.outer_learning_rate if 'outer_learning_rate' in metadata
                         else metadata.meta_learning_rate, config.meta_learning_rate)
        for name in ('training.csv', 'gradient_aggregation.csv', 'learning_curves.png'):
          self.assertGreater((output / mode / name).stat().st_size, 0)
      for name in ('comparison.csv', 'comparison.png'):
        self.assertGreater((output / name).stat().st_size, 0)

      notebook = json.loads((
          Path(__file__).resolve().parents[2] / 'colabs' / 'meta_train.ipynb'
      ).read_text(encoding='utf-8'))
      self.assertTrue(''.join(notebook['cells'][-2]['source']).startswith('## Experiment 7:'))
      source = ''.join(notebook['cells'][-1]['source'])
      namespace = dict(
          ppo_result=teacher, ppo_meta_result=baseline, contribution_result=raw,
          repo_root=directory,
      )
      with (
          patch('importlib.reload', side_effect=lambda module: module),
          patch.object(
              gradient_averaging, 'compare_gradient_averaging', return_value=comparison,
          ) as run,
          patch('IPython.display.display'), patch.object(plt, 'show'),
          redirect_stdout(StringIO()),
      ):
        exec(compile(ast.parse(source), '<averaging-notebook>', 'exec'), namespace)
      self.assertEqual(run.call_args.args[2], config)
      self.assertEqual(run.call_args.kwargs['norm_floor'], 1e-8)
      self.assertIsNot(run.call_args.args[1], raw.trainer.agent.settings)
      self.assertEqual(
          run.call_args.args[3],
          Path(directory) / 'results' / 'continuous_catch_gradient_averaging',
      )


if __name__ == '__main__':
  unittest.main()

"""Verify gradient influence, historical Adam branches and training isolation."""

import ast
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import jax
import jax.numpy as jnp
from matplotlib import pyplot as plt
import numpy as np
import optax
import pandas as pd

from disco_rl.ppo import meta_training
from disco_rl.ppo import PPOConfig, train_ppo
from disco_rl.ppo.agent_contributions import measure_agent_contributions
from disco_rl.ppo.agent_contributions import save_agent_contributions
from disco_rl.ppo.meta_training import MetaTrainingConfig, train_meta
from disco_rl.ppo.test_imitation import small_agent_settings
from disco_rl.ppo.test_ppo import get_env


class AgentContributionTest(unittest.TestCase):

  def tearDown(self):
    plt.close('all')

  def test_conflict_projection_and_paired_historical_adam_proposals(self):
    params = {'x': jnp.zeros(1)}
    targets = {11: 1.0, 12: -3.0, 13: 0.0}
    seeds = tuple(targets)
    gradients = [{'x': jnp.array([-targets[s]])} for s in seeds]
    optimizer = optax.chain(optax.clip_by_global_norm(1), optax.adam(0.1))
    _, state = optimizer.update({'x': jnp.array([0.2])}, optimizer.init(params), params)
    frozen = jax.tree.map(lambda x: np.array(x, copy=True), (params, state, gradients))
    evaluated = []

    def evaluate(p, seed):
      evaluated.append((seed, float(p['x'][0])))
      return 0.5 * ((p['x'] - targets[seed])**2).sum()

    tables = measure_agent_contributions(
        params, gradients, seeds, [0.5 * targets[s]**2 for s in seeds],
        optimizer, state, evaluate, update=2,
    )
    students = pd.DataFrame(tables['students'])
    np.testing.assert_allclose(students.norm_share, [0.25, 0.75, 0])
    np.testing.assert_allclose(students.projection_share, [-0.5, 1.5, 0])
    self.assertEqual(students.gradient_status.tolist(), ['nonzero', 'nonzero', 'zero'])
    self.assertEqual(tables['pairs'][0]['cosine'], -1)
    self.assertTrue(np.isnan(tables['pairs'][1]['cosine']))
    self.assertEqual(len(evaluated), 3 + 3 * 4)
    trials = pd.DataFrame(tables['trials'])
    updates = pd.DataFrame(tables['updates'])
    np.testing.assert_allclose(updates.cancellation_ratio, 0.5)
    self.assertEqual(len(trials), 12)
    for excluded in (None, *seeds):
      name = 'all' if excluded is None else f'without_{excluded}'
      selected = [g for s, g in zip(seeds, gradients) if s != excluded]
      mean = jax.tree.map(lambda *xs: jnp.stack(xs).mean(0), *selected)
      delta, _ = optimizer.update(mean, state, params)
      group = trials[trials.proposal == name]
      expected = [float(evaluate(optax.apply_updates(params, delta), s)) for s in seeds]
      np.testing.assert_allclose(group.loss_after, expected)
      np.testing.assert_allclose(group.predicted_change, [
          -targets[s] * float(delta['x'][0]) for s in seeds
      ])
      np.testing.assert_allclose(
          group.loss_change - group.predicted_change, 0.5 * float(delta['x'][0])**2,
          atol=5e-7,
      )
    all_losses = trials[trials.proposal == 'all'].set_index('seed').loss_after
    for _, row in trials.iterrows():
      self.assertAlmostEqual(row.loss_difference_from_all, row.loss_after - all_losses.loc[row.seed])
    self.assertGreater(trials[(trials.proposal == 'all') & (trials.seed == 11)].loss_change.iloc[0], 0)
    self.assertLess(trials[(trials.proposal == 'without_12') & (trials.seed == 11)].loss_change.iloc[0], 0)
    for before, after in zip(
        jax.tree.leaves(frozen), jax.tree.leaves((params, state, gradients))
    ):
      np.testing.assert_array_equal(before, after)
    with tempfile.TemporaryDirectory() as directory:
      frames = {name: pd.DataFrame(rows) for name, rows in tables.items()}
      fig = save_agent_contributions(frames, Path(directory))
      fig.canvas.draw()
      self.assertEqual(len(fig.axes), 6)
      for name in ('students.csv', 'pairs.csv', 'updates.csv', 'trials.csv', 'agent_contributions.png'):
        self.assertGreater((Path(directory) / name).stat().st_size, 0)

  def test_zero_and_cancelling_gradients_and_replay_guards(self):
    params = {'x': jnp.zeros(1)}
    optimizer = optax.adam(0.1)
    state = optimizer.init(params)
    for values in ((0.0, 0.0), (1.0, -1.0)):
      with self.subTest(values=values):
        tables = measure_agent_contributions(
            params, [{'x': jnp.array([v])} for v in values], (11, 12),
            [0.0, 0.0], optimizer, state, lambda p, _s: (p['x']**2).sum(),
            update=1,
        )
        self.assertTrue(np.isnan(tables['students'][0]['cosine_to_mean']))
        self.assertTrue(np.isnan(tables['students'][0]['projection_share']))
        self.assertEqual(tables['updates'][0]['actual_step_norm'], 0)
        ratio = tables['updates'][0]['cancellation_ratio']
        self.assertTrue(np.isnan(ratio) if values[0] == 0 else ratio == 0)
    with self.assertRaisesRegex(RuntimeError, 'does not match'):
      measure_agent_contributions(
          params, [params, params], (11, 12), [1.0, 0.0],
          optimizer, state, lambda p, _s: (p['x']**2).sum(), update=1,
      )
    with self.assertRaises(FloatingPointError):
      measure_agent_contributions(
          params, [{'x': jnp.array([np.nan])}, params], (11, 12), [0.0, 0.0],
          optimizer, state, lambda p, _s: (p['x']**2).sum(), update=1,
      )
    for interval in (0, -1, True):
      with self.subTest(interval=interval), self.assertRaises(ValueError):
        train_meta(None, None, contribution_every=interval)


class RealContributionTrainingTest(unittest.TestCase):

  def tearDown(self):
    plt.close('all')

  def test_probes_leave_real_training_unchanged_and_notebook_is_wired(self):
    with redirect_stdout(StringIO()):
      teacher = train_ppo(get_env, PPOConfig(
          seeds=(302,), num_updates=1, num_envs=1, horizon=8,
          epochs=1, num_minibatches=1, eval_every=1, eval_num_envs=1,
          eval_steps=7, checkpoint_steps=(),
      ))
    settings = small_agent_settings()
    settings.learning_rate = 0.0005
    config = MetaTrainingConfig(
        seeds=(511, 512), num_updates=3, num_inner_steps=1, num_envs=1,
        rollout_len=8, eval_every=2, eval_num_envs=1, eval_steps=7,
        fresh_seeds=(521,), fresh_updates=1,
    )
    before_teacher = jax.tree.map(lambda x: np.array(x, copy=True), teacher.final_params)
    with redirect_stdout(StringIO()):
      baseline = train_meta(teacher, settings, config)
    trainers = []
    trainer_class = meta_training.MetaTrainingTrainer

    def instrument_trainer(*args):
      trainer = trainer_class(*args)
      trainer.gradient = Mock(wraps=trainer.gradient)
      trainers.append(trainer)
      return trainer

    with (
        patch.object(meta_training, 'MetaTrainingTrainer', side_effect=instrument_trainer),
        redirect_stdout(StringIO()),
    ):
      monitored = train_meta(teacher, settings, config, contribution_every=2)
    # Each checkpoint reuses the actual differentiated training executable for
    # every baseline and candidate, not an independently compiled forward pass.
    self.assertEqual(trainers[0].gradient.call_count, 3 * (2 + 2 + 3 * 2))
    self.assertEqual(baseline.contribution_diagnostics, {})
    for original, measured in (
        (baseline.training, monitored.training),
        (baseline.evaluation, monitored.evaluation),
        (baseline.fresh_evaluation, monitored.fresh_evaluation),
        (baseline.adam_diagnostics, monitored.adam_diagnostics),
    ):
      pd.testing.assert_frame_equal(original, measured, check_exact=True)
    for original, measured in zip(
        jax.tree.leaves((baseline.final_meta_params, baseline.final_params, before_teacher)),
        jax.tree.leaves((monitored.final_meta_params, monitored.final_params, teacher.final_params)),
    ):
      np.testing.assert_array_equal(original, measured)
    tables = monitored.contribution_diagnostics
    self.assertEqual(set(tables['students']['update']), {1, 2, 3})
    self.assertEqual(set(tables['students'].seed), {511, 512})
    self.assertEqual(len(tables['trials']), 3 * 3 * 2)
    self.assertTrue((tables['students'].replay_error < 1e-6).all())
    self.assertEqual(settings.hyper_params.y_cost, 1)

    notebook = json.loads((
        Path(__file__).resolve().parents[2] / 'colabs' / 'meta_train.ipynb'
    ).read_text(encoding='utf-8'))
    index = next(
        i for i, cell in enumerate(notebook['cells'])
        if ''.join(cell['source']).startswith(
            '# @title Measure individual agent contributions during PPO-guided meta-training.'
        )
    )
    self.assertIn('## Experiment 6: Investigating agent contributions',
                  ''.join(notebook['cells'][index - 1]['source']))
    source = ''.join(notebook['cells'][index]['source'])
    with tempfile.TemporaryDirectory() as directory:
      namespace = dict(ppo_result=teacher, ppo_meta_result=baseline, repo_root=directory)
      with (
          patch('importlib.reload', side_effect=lambda module: module),
          patch.object(meta_training, 'train_meta', return_value=monitored) as run,
          patch('IPython.display.display'), patch.object(plt, 'show'),
          redirect_stdout(StringIO()),
      ):
        exec(compile(ast.parse(source), '<contribution-notebook>', 'exec'), namespace)
      self.assertEqual(run.call_args.args[2], config)
      self.assertEqual(run.call_args.kwargs['contribution_every'], 2)
      self.assertIsNot(run.call_args.args[1], baseline.trainer.agent.settings)
      output = Path(directory) / 'results' / 'continuous_catch_agent_contributions'
      for name in (
          'configuration.csv', 'students.csv', 'pairs.csv', 'updates.csv',
          'trials.csv', 'agent_contributions.png', 'learning_curves.png',
      ):
        self.assertGreater((output / name).stat().st_size, 0)


if __name__ == '__main__':
  unittest.main()

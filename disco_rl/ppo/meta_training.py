"""Discover Disco targets using a frozen PPO outer objective."""

from dataclasses import dataclass, field
import math
from pathlib import Path

import haiku as hk
import jax
import jax.numpy as jnp
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from ml_collections import config_dict
import numpy as np
import optax
import pandas as pd

from disco_rl import agent as agent_lib
from disco_rl import types
from disco_rl import utils
from disco_rl.ppo.agent_contributions import measure_agent_contributions
from disco_rl.ppo.imitation import ImitationConfig
from disco_rl.ppo.imitation import ImitationTrainer
from disco_rl.ppo.training import PPOResult
from disco_rl.ppo.training import _finite_metrics


_META_ADAM_B1 = 0.9
_META_ADAM_B2 = 0.999


@dataclass(frozen=True)
class MetaTrainingConfig:
  teacher_seed: int = 302
  meta_seed: int = 501
  seeds: tuple[int, ...] = (511, 512)
  num_updates: int = 500
  num_inner_steps: int = 4
  num_envs: int = 2
  rollout_len: int = 8
  meta_learning_rate: float = 1e-3
  eval_every: int = 50
  eval_num_envs: int = 16
  eval_steps: int = 140
  fresh_seeds: tuple[int, ...] = (521, 522, 523)
  fresh_updates: int = 100
  use_auxiliary_losses: bool = False

  def __post_init__(self) -> None:
    sizes = (
        self.num_updates, self.num_inner_steps, self.num_envs,
        self.rollout_len, self.eval_every, self.eval_num_envs,
        self.eval_steps, self.fresh_updates,
    )
    if (
        not self.seeds or not self.fresh_seeds
        or len(set(self.seeds)) != len(self.seeds)
        or len(set(self.fresh_seeds)) != len(self.fresh_seeds)
        or set(self.seeds) & set(self.fresh_seeds)
        or any(not isinstance(n, int) or n < 1 for n in sizes)
        or self.rollout_len < 2
    ):
      raise ValueError('Use positive sizes and distinct training/fresh seeds.')
    if not math.isfinite(self.meta_learning_rate) or self.meta_learning_rate <= 0:
      raise ValueError('meta_learning_rate must be finite and positive.')

  @property
  def transitions_per_update(self) -> int:
    # Validation collection is twice as long as each inner-training rollout.
    return len(self.seeds) * (self.num_inner_steps + 2) * self.rollout_len * self.num_envs


class MetaTrainingTrainer:
  """PPO judges updated students; only Disco supplies their inner targets."""

  def __init__(
      self, teacher: PPOResult, agent_settings: config_dict.ConfigDict,
      config: MetaTrainingConfig,
  ):
    self.config = config
    self.student = ImitationTrainer(teacher, agent_settings, ImitationConfig(
        teacher_seed=config.teacher_seed, seeds=config.seeds,
        num_updates=config.num_updates, num_envs=config.num_envs,
        rollout_len=config.rollout_len, eval_every=config.eval_every,
        eval_num_envs=config.eval_num_envs, eval_steps=config.eval_steps,
    ))
    self.agent = self.student.agent
    if config.use_auxiliary_losses:
      for cost in ('y_cost', 'z_cost', 'aux_policy_cost', 'value_cost'):
        weight = agent_settings.hyper_params[cost]
        if not math.isfinite(weight) or weight <= 0:
          raise ValueError(f'{cost} must be finite and positive for full inner learning.')
        # Restore only this trainer's copy, before any learner is traced.
        self.agent.settings.hyper_params[cost] = weight
    self.collect = self.student.collect
    self.collect_validation = jax.jit(
        lambda params, state, ts, env_state, key:
        self._collect_validation(params, state, ts, env_state, key)
    )
    self.meta_optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adam(config.meta_learning_rate, b1=_META_ADAM_B1, b2=_META_ADAM_B2),
    )
    self.gradient = jax.jit(jax.value_and_grad(self.outer_loss, has_aux=True))
    self.apply_rule = jax.jit(self._apply_rule)

  def _collect_validation(self, params, state, ts, env_state, key):
    from disco_rl.environments.rollouts import unroll_jittable_actor

    return unroll_jittable_actor(
        params, state, ts, env_state, key, self.student.env,
        2 * self.config.rollout_len, self.agent.actor_step,
    )

  def _apply_rule(self, meta_params, learner, actor_start, rollout, key):
    return self.agent.learner_step(
        key, rollout, learner, actor_start, meta_params, is_meta_training=False
    )

  def outer_loss(
      self, meta_params: types.MetaParams, learner: agent_lib.LearnerState,
      train_rollouts: types.ActorRollout, validation: types.ActorRollout,
      key: jax.Array,
  ):
    """Differentiate validation policy distance through K agent updates."""
    def inner_step(carry, inputs):
      current, actor_state = carry
      rollout, step_key = inputs
      updated, actor_state, metrics = self.agent.learner_step(
          step_key, rollout, current, actor_state, meta_params,
          is_meta_training=True,
      )
      return (updated, actor_state), {
          name: metrics[name] for name in (
              'total_loss', 'global_gradient_norm', 'global_update_norm',
              'pi_loss', 'y_loss', 'z_loss', 'aux_kl_loss', 'q_loss',
          )
      }

    first_rollout = jax.tree.map(lambda x: x[0], train_rollouts)
    (updated, _), inner_metrics = jax.lax.scan(
        inner_step, (learner, first_rollout.first_state(time_axis=0)),
        (train_rollouts, jax.random.split(key, self.config.num_inner_steps)),
    )
    targets = self.student.teacher_samples(
        validation.observations['observation'][:-1]
    )
    loss, (_, metrics) = self.student.policy_loss(
        updated.params, validation.first_state(time_axis=0),
        validation, targets,
    )
    # pi_cost scales the inner objective only, not the outer comparison.
    loss = metrics['pi_loss']
    logs = dict(
        meta_loss=loss, valid_transitions=metrics['valid_transitions'],
        inner_loss=inner_metrics['total_loss'].mean(),
        agent_gradient_norm=inner_metrics['global_gradient_norm'].mean(),
        agent_update_norm=inner_metrics['global_update_norm'].mean(),
    )
    for name in ('pi_loss', 'y_loss', 'z_loss', 'aux_kl_loss', 'q_loss'):
      logs['inner_' + name] = inner_metrics[name].mean()
    return loss, (updated, logs)

  def evaluation_rows(self, params, seed, update, env_steps, stage):
    rows = []
    for mean_action in (False, True):
      row = self.student.evaluation_row(
          params, jax.random.PRNGKey(seed + 10000), seed, update, mean_action
      )
      row.update(env_steps=env_steps, stage=stage)
      rows.append(row)
    return rows


@dataclass
class MetaTrainingResult:
  trainer: MetaTrainingTrainer
  training: pd.DataFrame
  evaluation: pd.DataFrame
  fresh_evaluation: pd.DataFrame
  initial_meta_params: hk.Params
  final_meta_params: hk.Params
  final_params: dict[int, hk.Params]
  adam_diagnostics: pd.DataFrame = field(default_factory=pd.DataFrame)
  contribution_diagnostics: dict[str, pd.DataFrame] = field(default_factory=dict)
  aggregation_diagnostics: pd.DataFrame = field(default_factory=pd.DataFrame)


def _aggregate_meta_gradients(gradients, mode, norm_floor):
  """Balance whole student gradient trees; never renormalise the resulting mean."""
  if mode not in ('raw', 'normalised') or not np.isfinite(norm_floor) or norm_floor <= 0:
    raise ValueError('Use raw/normalised aggregation and a positive finite norm floor.')
  norms = [
      float(np.sqrt(sum(
          np.square(np.asarray(leaf, dtype=np.float64)).sum()
          for leaf in jax.tree.leaves(gradient)
      )))
      for gradient in gradients
  ]
  if not np.isfinite(norms).all():
    raise FloatingPointError('Non-finite per-agent meta-gradient norm.')
  contributions = (
      [jax.tree.map(lambda g: g / max(norm, norm_floor), gradient)
       for gradient, norm in zip(gradients, norms)]
      if mode == 'normalised' else gradients
  )
  average = jax.tree.map(lambda *xs: jnp.stack(xs).mean(0), *contributions)
  return average, norms


def _adam_moment_diagnostics(opt_state, updates, learning_rate, update):
  """Summarise post-update Adam buffers without retaining parameter-sized history."""
  first = optax.tree_utils.tree_get(opt_state, 'mu')
  second = optax.tree_utils.tree_get(opt_state, 'nu')
  count = optax.tree_utils.tree_get(opt_state, 'count')
  if first is None or second is None or count is None:
    raise RuntimeError('Expected one outer Adam state with mu, nu and count.')
  if int(count) != update:
    raise RuntimeError('Outer Adam count does not match the recorded meta-update.')
  corrected_first = optax.tree.bias_correction(first, _META_ADAM_B1, count)
  corrected_second = optax.tree.bias_correction(second, _META_ADAM_B2, count)
  quantities = {
      'u': first,
      'sqrt_v': jax.tree.map(jnp.sqrt, second),
      'u_hat': corrected_first,
      'sqrt_v_hat': jax.tree.map(jnp.sqrt, corrected_second),
      # Use the actual optimiser output, including its epsilon and sign convention.
      'effective_ratio': jax.tree.map(lambda delta: -delta / learning_rate, updates),
  }
  rows = []

  def record(quantity, tensor, values):
    if not np.isfinite(values).all():
      raise FloatingPointError(f'Non-finite outer Adam {quantity} at update {update}.')
    rows.append(dict(
        update=update, adam_count=int(count), quantity=quantity, tensor=tensor,
        coordinates=values.size, mean=float(values.mean()),
        rms=float(np.sqrt(np.mean(values**2))),
        minimum=float(values.min()), p05=float(np.quantile(values, 0.05)),
        median=float(np.median(values)), p95=float(np.quantile(values, 0.95)),
        maximum=float(values.max()),
    ))

  for quantity, tree in quantities.items():
    arrays = []
    for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]:
      values = np.asarray(leaf, dtype=np.float64).ravel()
      record(quantity, jax.tree_util.keystr(path), values)
      arrays.append(values)
    record(quantity, '__all__', np.concatenate(arrays))
  return rows


def plot_meta_adam_diagnostics(result: MetaTrainingResult) -> Figure:
  """Plot coordinate summaries, not a misleading single signed moment average."""
  if result.adam_diagnostics.empty:
    raise ValueError(
        'No Adam history was recorded. Reload meta_training and rerun train_meta; '
        'old training.csv files cannot reconstruct optimiser moments.'
    )
  history = result.adam_diagnostics
  global_history = history[history.tensor == '__all__']
  fig, axes = plt.subplots(2, 3, figsize=(18, 8))
  for axis, quantity, title in zip(
      axes[0], ('u', 'sqrt_v', 'effective_ratio'),
      ('First moment u (signed)', 'Square-root second moment sqrt(v)',
       'Actual bias-corrected ratio: -eta update / outer rate'),
  ):
    group = global_history[global_history.quantity == quantity]
    axis.plot(group['update'], group['median'], label='Coordinate median')
    axis.fill_between(group['update'], group.p05, group.p95, alpha=0.2, label='5th-95th percentiles')
    axis.plot(group['update'], group['mean'], label='Coordinate mean', linestyle='--')
    axis.set(title=title, xlabel='Meta-update')
    axis.set_yscale('symlog', linthresh=1e-10)
    axis.legend(fontsize=8)
  for quantity in ('u', 'sqrt_v', 'u_hat', 'sqrt_v_hat'):
    group = global_history[global_history.quantity == quantity]
    axes[1, 0].plot(group['update'], group.rms, label=quantity)
  axes[1, 0].set(title='Raw vs bias-corrected RMS', xlabel='Meta-update')
  axes[1, 0].set_yscale('symlog', linthresh=1e-10)
  axes[1, 0].legend(fontsize=8)
  axes[1, 1].plot(result.training['update'], result.training.meta_loss)
  axes[1, 1].set(title='Outer PPO distance (before eta update)', xlabel='Meta-update')
  for quantity, label in (
      ('meta_gradient_norm', 'Raw meta-gradient L2'),
      ('meta_update_norm', 'Applied eta-update L2'),
  ):
    axes[1, 2].plot(result.training['update'], result.training[quantity], label=label)
  axes[1, 2].set(title='Gradient and update norms', xlabel='Meta-update')
  axes[1, 2].set_yscale('symlog', linthresh=1e-10)
  axes[1, 2].legend(fontsize=8)
  fig.tight_layout()
  return fig


def _initial_student(trainer, seed):
  learner_key, actor_key, reset_key, key = jax.random.split(
      jax.random.PRNGKey(seed), 4
  )
  learner = trainer.agent.initial_learner_state(learner_key)
  actor = trainer.agent.initial_actor_state(actor_key)
  env_state, ts = trainer.student.env.reset(reset_key)
  return learner, actor, ts, env_state, key


def train_meta(
    teacher: PPOResult, agent_settings: config_dict.ConfigDict,
    config: MetaTrainingConfig = MetaTrainingConfig(),
    *, contribution_every: int | None = None,
    gradient_aggregation: str = 'raw', gradient_norm_floor: float = 1e-8,
) -> MetaTrainingResult:
  """Train with truncated meta-gradients and optional non-committing influence probes.

  ``contribution_every`` probes update 1, interval multiples and the last update.
  Probes replay exact student/data/RNG snapshots and never change committed steps.
  Normalised aggregation gives each nonzero above-floor student gradient unit
  whole-tree norm before averaging. Clipping and Adam are otherwise unchanged.
  """
  if (
      gradient_aggregation not in ('raw', 'normalised')
      or not math.isfinite(gradient_norm_floor) or gradient_norm_floor <= 0
  ):
    raise ValueError('Use raw/normalised aggregation and a positive finite norm floor.')
  if contribution_every is not None and gradient_aggregation != 'raw':
    raise ValueError('Leave-one-out contribution probes currently describe raw averaging only.')
  if contribution_every is not None and (
      isinstance(contribution_every, bool) or not isinstance(contribution_every, int)
      or contribution_every < 1 or len(config.seeds) < 2
  ):
    raise ValueError('Contribution diagnostics require a positive interval and at least two students.')
  trainer = MetaTrainingTrainer(teacher, agent_settings, config)
  meta_params, _ = trainer.agent.update_rule.init_params(
      jax.random.PRNGKey(config.meta_seed)
  )
  initial_meta_params = meta_params
  opt_state = trainer.meta_optimizer.init(meta_params)
  states = [_initial_student(trainer, seed) for seed in config.seeds]
  train_rows, eval_rows, adam_rows = [], [], []
  aggregation_rows = []
  contribution_rows = {name: [] for name in ('students', 'pairs', 'updates', 'trials')}
  for seed, state in zip(config.seeds, states):
    eval_rows.extend(trainer.evaluation_rows(state[0].params, seed, 0, 0, 'meta_train'))

  for update in range(1, config.num_updates + 1):
    probe_contributions = contribution_every is not None and (
        update == 1 or update % contribution_every == 0 or update == config.num_updates
    )
    gradients, logs = [], []
    problems = {}
    for index, (learner, actor, ts, env_state, key) in enumerate(states):
      rollouts = []
      for _ in range(config.num_inner_steps):
        key, collect_key = jax.random.split(key)
        rollout, actor, ts, env_state = trainer.collect(
            learner.params, actor, ts, env_state, collect_key
        )
        rollouts.append(rollout)
      key, valid_key, gradient_key = jax.random.split(key, 3)
      validation, actor, ts, env_state = trainer.collect_validation(
          learner.params, actor, ts, env_state, valid_key
      )
      train_rollouts = utils.tree_stack(rollouts)
      if probe_contributions:
        problems[config.seeds[index]] = (learner, train_rollouts, validation, gradient_key)
      (_, (learner, log)), grad = trainer.gradient(
          meta_params, learner, train_rollouts, validation,
          gradient_key,
      )
      gradients.append(grad)
      logs.append(log)
      # Truncate history between outer iterations, including optimiser/RNN state.
      states[index] = jax.tree.map(
          jax.lax.stop_gradient, (learner, actor, ts, env_state, key)
      )
    grad, raw_norms = _aggregate_meta_gradients(
        gradients, gradient_aggregation, gradient_norm_floor
    )
    for seed, norm in zip(config.seeds, raw_norms):
      aggregation_rows.append(dict(
          update=update, seed=seed, mode=gradient_aggregation,
          raw_gradient_norm=norm, norm_floor=gradient_norm_floor,
          below_floor=norm < gradient_norm_floor,
          contribution_norm=norm / max(norm, gradient_norm_floor)
          if gradient_aggregation == 'normalised' else norm,
      ))
    if probe_contributions:
      def evaluate_contribution(eta, seed):
        # Reuse the training executable: a separately compiled forward pass can
        # round differently through sensitive multi-step learner updates.
        (loss, _), _ = trainer.gradient(eta, *problems[seed])
        return loss

      measured = measure_agent_contributions(
          meta_params, gradients, config.seeds,
          [float(log['meta_loss']) for log in logs],
          trainer.meta_optimizer, opt_state, evaluate_contribution, update=update,
      )
      for name, rows in measured.items():
        contribution_rows[name].extend(rows)
      print(f'Agent contribution probe complete at outer update {update}.')
    updates, opt_state = trainer.meta_optimizer.update(grad, opt_state, meta_params)
    adam_summary = _adam_moment_diagnostics(
        opt_state, updates, config.meta_learning_rate, update
    )
    adam_rows.extend(adam_summary)
    metrics = jax.tree.map(lambda *xs: jnp.stack(xs).mean(0), *logs)
    metrics.update(
        meta_gradient_norm=optax.global_norm(grad),
        meta_update_norm=optax.global_norm(updates),
    )
    metrics.update({
        f"adam_{row['quantity']}_rms": row['rms']
        for row in adam_summary if row['tensor'] == '__all__'
    })
    scalars = _finite_metrics(metrics, f'PPO outer meta-update {update}')
    if scalars['valid_transitions'] == 0:
      raise RuntimeError('No valid outer-loss positions; increase rollout_len.')
    meta_params = optax.apply_updates(meta_params, updates)
    env_steps = update * config.transitions_per_update
    train_rows.append(dict(update=update, env_steps=env_steps, **scalars))
    if update % config.eval_every == 0 or update == config.num_updates:
      for seed, state in zip(config.seeds, states):
        eval_rows.extend(trainer.evaluation_rows(
            state[0].params, seed, update, env_steps, 'meta_train'
        ))
      print(
          f"meta-update={update} transitions={env_steps:,} "
          f"outer W={scalars['meta_loss']:.6f} "
          f"meta-gradient={scalars['meta_gradient_norm']:.6g} "
          f"Adam u RMS={scalars['adam_u_rms']:.3g} "
          f"sqrt(v) RMS={scalars['adam_sqrt_v_rms']:.3g} "
          f"ratio RMS={scalars['adam_effective_ratio_rms']:.3g}"
      )

  fresh_rows = []
  # PPO is used only for evaluation here, never for these students' updates.
  for seed in config.fresh_seeds:
    learner, actor, ts, env_state, key = _initial_student(trainer, seed)
    fresh_rows.extend(trainer.evaluation_rows(
        learner.params, seed, 0, 0, 'fresh_rule'
    ))
    for step in range(1, config.fresh_updates + 1):
      key, collect_key, learn_key = jax.random.split(key, 3)
      actor_start = actor
      rollout, actor, ts, env_state = trainer.collect(
          learner.params, actor, ts, env_state, collect_key
      )
      learner, _, metrics = trainer.apply_rule(
          meta_params, learner, actor_start, rollout, learn_key
      )
      _finite_metrics({
          name: metrics[name] for name in (
              'total_loss', 'global_gradient_norm', 'global_update_norm'
          )
      }, f'fresh rule seed={seed}, update={step}')
      if step % config.eval_every == 0 or step == config.fresh_updates:
        fresh_rows.extend(trainer.evaluation_rows(
            learner.params, seed, step,
            step * config.num_envs * config.rollout_len, 'fresh_rule',
        ))
  return MetaTrainingResult(
      trainer, pd.DataFrame(train_rows), pd.DataFrame(eval_rows),
      pd.DataFrame(fresh_rows), initial_meta_params, meta_params,
      {seed: state[0].params for seed, state in zip(config.seeds, states)},
      pd.DataFrame(adam_rows),
      {name: pd.DataFrame(rows) for name, rows in contribution_rows.items()}
      if contribution_every is not None else {},
      pd.DataFrame(aggregation_rows),
  )


def save_meta_results(result: MetaTrainingResult, output_dir: Path) -> Figure:
  """Save outer loss and individual/mean Catch curves for each action mode."""
  fig, axes = plt.subplots(1, 3, figsize=(17, 4))
  axes[0].plot(result.training.env_steps, result.training.meta_loss)
  axes[0].set(
      title='Outer PPO policy distance', xlabel='Meta-training transitions',
      ylabel='Smooth Wasserstein',
  )
  for ax, frame, title in (
      (axes[1], result.evaluation, 'Meta-training students'),
      (axes[2], result.fresh_evaluation, 'Fresh students: frozen learned rule'),
  ):
    for mode, group in frame.groupby('mode'):
      summary = group.groupby('env_steps').catch_rate.agg(['mean', 'std'])
      spread = summary['std'].fillna(0)
      linestyle = '--' if mode == 'student_mean_action' else '-'
      for index, (seed, student) in enumerate(group.groupby('seed')):
        student = student.sort_values('env_steps')
        ax.plot(
            student.env_steps, student.catch_rate,
            color=plt.get_cmap('tab10')(index % 10), linestyle=linestyle,
            linewidth=1, alpha=0.7, label=f'Agent {seed}: {mode}',
        )
      ax.plot(
          summary.index, summary['mean'], color='black', linestyle=linestyle,
          linewidth=2.5, label=f'Mean: {mode}',
      )
      ax.fill_between(
          summary.index, summary['mean'] - spread,
          summary['mean'] + spread, color='black', alpha=0.10,
      )
    ax.set(title=title, xlabel='Environment transitions', ylabel='Catch rate', ylim=(0, 1))
    ax.legend(fontsize=6, ncol=2)
  fig.tight_layout()
  output_dir.mkdir(parents=True, exist_ok=True)
  result.training.to_csv(output_dir / 'training.csv', index=False)
  result.evaluation.to_csv(output_dir / 'evaluation.csv', index=False)
  result.fresh_evaluation.to_csv(output_dir / 'fresh_evaluation.csv', index=False)
  if not result.aggregation_diagnostics.empty:
    result.aggregation_diagnostics.to_csv(output_dir / 'gradient_aggregation.csv', index=False)
  fig.savefig(output_dir / 'learning_curves.png', dpi=150)
  if not result.adam_diagnostics.empty:
    result.adam_diagnostics.to_csv(output_dir / 'adam_diagnostics.csv', index=False)
    adam_fig = plot_meta_adam_diagnostics(result)
    adam_fig.savefig(output_dir / 'adam_diagnostics.png', dpi=150)
  print(f'PPO-guided meta-training results saved to {output_dir}')
  return fig

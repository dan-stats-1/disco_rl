"""Controlled raw versus whole-agent normalised meta-gradient training runs."""

from dataclasses import asdict, dataclass
from pathlib import Path

import jax
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from ml_collections import config_dict
import numpy as np
import pandas as pd

from disco_rl.ppo.meta_training import MetaTrainingConfig, MetaTrainingResult
from disco_rl.ppo.meta_training import save_meta_results, train_meta
from disco_rl.ppo.training import PPOResult


@dataclass
class GradientAveragingComparison:
  runs: dict[str, MetaTrainingResult]
  summary: pd.DataFrame
  figure: Figure


def compare_gradient_averaging(
    teacher: PPOResult, agent_settings: config_dict.ConfigDict,
    config: MetaTrainingConfig, output_dir: Path, *,
    norm_floor: float = 1e-8,
) -> GradientAveragingComparison:
  """Start both arms from the same seeds and fresh optimiser/student states."""
  if len(config.seeds) < 2 or not np.isfinite(norm_floor) or norm_floor <= 0:
    raise ValueError('Use at least two training agents and a positive finite norm floor.')
  output_dir.mkdir(parents=True, exist_ok=True)
  runs = {}
  for mode in ('raw', 'normalised'):
    print(f'Gradient averaging comparison: starting {mode} from scratch.')
    settings = config_dict.ConfigDict(agent_settings.to_dict())
    result = train_meta(
        teacher, settings, config, gradient_aggregation=mode,
        gradient_norm_floor=norm_floor,
    )
    if runs:
      reference = runs['raw']
      for left, right in zip(
          jax.tree.leaves(reference.initial_meta_params),
          jax.tree.leaves(result.initial_meta_params),
      ):
        np.testing.assert_array_equal(left, right)
      for name in ('evaluation', 'fresh_evaluation'):
        left, right = getattr(reference, name), getattr(result, name)
        pd.testing.assert_frame_equal(
            left[left['update'] == 0].reset_index(drop=True),
            right[right['update'] == 0].reset_index(drop=True), check_exact=True,
        )
    runs[mode] = result
    arm_dir = output_dir / mode
    figure_numbers = set(plt.get_fignums())
    save_meta_results(result, arm_dir)
    for number in set(plt.get_fignums()) - figure_numbers:
      plt.close(number)
    metadata = asdict(config)
    metadata.update(
        gradient_aggregation=mode, gradient_norm_floor=norm_floor,
        inner_learning_rate=settings.learning_rate,
        num_samples=settings.update_rule.num_samples,
    )
    pd.DataFrame([metadata]).to_csv(arm_dir / 'configuration.csv', index=False)

  rows = []
  fig, axes = plt.subplots(1, 3, figsize=(18, 5))
  for mode, result in runs.items():
    axes[0].plot(
        result.training['update'], result.training.meta_loss,
        alpha=0.7, label=mode,
    )
    for axis, cohort, frame in (
        (axes[1], 'training', result.evaluation),
        (axes[2], 'fresh', result.fresh_evaluation),
    ):
      for action_mode, group in frame.groupby('mode'):
        linestyle = '--' if action_mode == 'student_mean_action' else '-'
        mean = group.groupby('update').catch_rate.mean()
        line, = axis.plot(
            mean.index, mean, linewidth=2.5, linestyle=linestyle,
            label=f'{mode}: {action_mode}',
        )
        for seed, agent in group.groupby('seed'):
          agent = agent.sort_values('update')
          axis.plot(
              agent['update'], agent.catch_rate, linewidth=0.8, alpha=0.35,
              linestyle=linestyle, color=line.get_color(),
          )
          peak_index = agent.catch_rate.idxmax()
          rows.append(dict(
              aggregation=mode, cohort=cohort, action_mode=action_mode, seed=seed,
              initial_catch_rate=agent.catch_rate.iloc[0],
              final_catch_rate=agent.catch_rate.iloc[-1],
              peak_catch_rate=agent.catch_rate.max(),
              peak_update=agent.loc[peak_index, 'update'],
              peak_to_final_drop=agent.catch_rate.max() - agent.catch_rate.iloc[-1],
              initial_policy_distance=agent.pi_loss.iloc[0],
              final_policy_distance=agent.pi_loss.iloc[-1],
          ))
  axes[0].set(title='Outer PPO distance (changing observations)', xlabel='Outer updates', ylabel='Distance')
  axes[0].legend()
  for axis, title, xlabel in (
      (axes[1], 'Training students: mean + individual traces', 'Outer updates'),
      (axes[2], 'Fresh students: frozen final rule', 'Student updates'),
  ):
    axis.set(title=title, xlabel=xlabel, ylabel='Catch rate', ylim=(0, 1))
    axis.legend(fontsize=7)
  fig.tight_layout()
  summary = pd.DataFrame(rows)
  summary.to_csv(output_dir / 'comparison.csv', index=False)
  fig.savefig(output_dir / 'comparison.png', dpi=150)
  return GradientAveragingComparison(runs, summary, fig)

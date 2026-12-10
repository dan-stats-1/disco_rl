"""Paired, non-committing probes of students' influence on a shared meta-update."""

from pathlib import Path
from typing import Callable

import haiku as hk
import jax
import jax.numpy as jnp
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import optax
import pandas as pd


def _vector(tree) -> np.ndarray:
  vector = np.concatenate([
      np.asarray(x, dtype=np.float64).ravel() for x in jax.tree.leaves(tree)
  ])
  if not np.isfinite(vector).all():
    raise FloatingPointError('Non-finite parameters, gradients or updates in contribution probe.')
  return vector


def measure_agent_contributions(
    params: hk.Params, gradients: list[hk.Params], seeds: tuple[int, ...],
    baseline_losses: list[float], optimizer: optax.GradientTransformation,
    opt_state: optax.OptState,
    evaluate: Callable[[hk.Params, int], jax.Array],
    *, update: int, tolerance: float = 1e-6,
) -> dict[str, list[dict]]:
  """Replay every proposal from identical student/data/RNG and pre-update Adam state."""
  if (
      len(seeds) < 2 or len(set(seeds)) != len(seeds)
      or len(gradients) != len(seeds) or len(baseline_losses) != len(seeds)
      or not np.isfinite(tolerance) or tolerance <= 0
  ):
    raise ValueError('Use at least two unique students, one gradient/loss each, and a positive tolerance.')
  _vector(params)
  vectors = [_vector(g) for g in gradients]
  norms = np.array([np.linalg.norm(g) for g in vectors])
  mean = np.mean(vectors, axis=0)
  mean_norm = np.linalg.norm(mean)
  norm_sum = norms.sum()
  tables = {name: [] for name in ('students', 'pairs', 'updates', 'trials')}
  baselines = []
  for seed, reference in zip(seeds, baseline_losses):
    observed = float(evaluate(params, seed))
    if not np.isfinite((reference, observed)).all():
      raise FloatingPointError(f'Non-finite baseline for contribution student {seed}.')
    if abs(observed - reference) > tolerance:
      raise RuntimeError(
          f'Student {seed} contribution replay does not match its training loss '
          f'at outer update {update}: training={reference:.9g}, '
          f'replay={observed:.9g}, absolute_error={abs(observed - reference):.9g}, '
          f'tolerance={tolerance:.9g}.'
      )
    baselines.append(observed)

  def cosine(left, right):
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(left @ right / denominator) if denominator > 0 else np.nan

  for seed, vector, norm, loss, reference in zip(
      seeds, vectors, norms, baselines, baseline_losses
  ):
    tables['students'].append(dict(
        update=update, seed=seed, baseline_loss=loss,
        replay_error=abs(loss - reference), gradient_norm=float(norm),
        gradient_status='nonzero' if norm > 0 else 'zero',
        norm_share=float(norm / norm_sum) if norm_sum > 0 else np.nan,
        cosine_to_mean=cosine(vector, mean),
        projection_share=float(vector @ mean / (len(seeds) * mean_norm**2))
        if mean_norm > 0 else np.nan,
    ))
  for i, left in enumerate(seeds):
    for j in range(i + 1, len(seeds)):
      tables['pairs'].append(dict(
          update=update, left_seed=left, right_seed=seeds[j],
          cosine=cosine(vectors[i], vectors[j]),
          gradient_dot=float(vectors[i] @ vectors[j]),
      ))

  full_delta = None
  full_losses = None
  for excluded in (None, *seeds):
    selected = [g for seed, g in zip(seeds, gradients) if seed != excluded]
    average = jax.tree.map(lambda *xs: jnp.stack(xs).mean(0), *selected)
    # Each branch starts from the same historical state. Its returned state is discarded.
    proposal, _ = optimizer.update(average, opt_state, params)
    candidate = optax.apply_updates(params, proposal)
    _vector(candidate)
    delta = _vector(jax.tree.map(lambda new, old: new - old, candidate, params))
    losses = [float(evaluate(candidate, seed)) for seed in seeds]
    if not np.isfinite(losses).all():
      raise FloatingPointError(f'Non-finite contribution trial at outer update {update}.')
    if excluded is None:
      full_delta, full_losses = delta, losses
    assert full_delta is not None and full_losses is not None
    proposal_name = 'all' if excluded is None else f'without_{excluded}'
    tables['updates'].append(dict(
        update=update, proposal=proposal_name, excluded_seed=excluded,
        contributing_students=len(selected), raw_mean_gradient_norm=float(np.linalg.norm(_vector(average))),
        actual_step_norm=float(np.linalg.norm(delta)),
        step_difference_from_all=float(np.linalg.norm(delta - full_delta)),
        cosine_to_all_step=cosine(delta, full_delta),
        mean_loss_before=float(np.mean(baselines)), mean_loss_after=float(np.mean(losses)),
        mean_loss_change=float(np.mean(np.array(losses) - baselines)),
        mean_loss_difference_from_all=float(np.mean(np.array(losses) - full_losses)),
        cancellation_ratio=float(len(seeds) * mean_norm / norm_sum) if norm_sum > 0 else np.nan,
    ))
    for seed, vector, before, loss, full_loss in zip(seeds, vectors, baselines, losses, full_losses):
      change = loss - before
      tables['trials'].append(dict(
          update=update, proposal=proposal_name, excluded_seed=excluded, seed=seed,
          baseline_loss=before, loss_after=loss, loss_change=change,
          predicted_change=float(vector @ delta),
          loss_difference_from_all=loss - full_loss,
          resolved_decrease=change < -tolerance, resolved_increase=change > tolerance,
      ))
  return tables


def save_agent_contributions(
    tables: dict[str, pd.DataFrame], output_dir: Path,
) -> Figure:
  """Export per-agent measurements and training-time gradient/influence plots."""
  if any(name not in tables or tables[name].empty for name in ('students', 'pairs', 'updates', 'trials')):
    raise ValueError('No contribution history available; rerun train_meta with contribution_every enabled.')
  output_dir.mkdir(parents=True, exist_ok=True)
  for name, table in tables.items():
    table.to_csv(output_dir / f'{name}.csv', index=False)
  fig, axes = plt.subplots(2, 3, figsize=(18, 9))
  students = tables['students']
  for seed, group in students.groupby('seed'):
    for axis, column in zip(axes[0], ('gradient_norm', 'norm_share', 'cosine_to_mean')):
      axis.plot(group['update'], group[column], label=f'Agent {seed}')
  for axis, title in zip(axes[0], (
      'Per-agent raw meta-gradient L2', 'Share of summed gradient norms',
      'Agent gradient cosine to mean',
  )):
    axis.set(title=title, xlabel='Outer update')
    axis.legend(fontsize=7)
  axes[0, 0].set_yscale('symlog', linthresh=1e-10)
  for pair, group in tables['pairs'].groupby(['left_seed', 'right_seed']):
    axes[1, 0].plot(group['update'], group.cosine, label=f'{pair[0]}/{pair[1]}')
  axes[1, 0].set(title='Pairwise gradient agreement', xlabel='Outer update', ylim=(-1.05, 1.05))
  axes[1, 0].legend(fontsize=7)
  trials = tables['trials']
  for seed, group in trials[trials.proposal == 'all'].groupby('seed'):
    line, = axes[1, 1].plot(group['update'], group.loss_change, label=f'{seed}: measured')
    axes[1, 1].plot(
        group['update'], group.predicted_change, linestyle='--',
        color=line.get_color(), alpha=0.6, label=f'{seed}: predicted',
    )
  axes[1, 1].set(title='All-agent Adam step: individual loss changes', xlabel='Outer update')
  axes[1, 1].legend(fontsize=7)
  proposals = tables['updates']
  for name, group in proposals[proposals.proposal != 'all'].groupby('proposal'):
    axes[1, 2].plot(group['update'], group.mean_loss_difference_from_all, label=name)
  axes[1, 2].set(
      title='Leave-one-out minus all-agent mean loss',
      xlabel='Outer update (negative: omission helped)',
  )
  axes[1, 2].legend(fontsize=7)
  for axis in (axes[0, 2], *axes[1]):
    axis.axhline(0, color='black', linewidth=0.8)
  fig.tight_layout()
  fig.savefig(output_dir / 'agent_contributions.png', dpi=150)
  return fig

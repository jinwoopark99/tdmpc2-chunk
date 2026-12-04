"""
Summarize chunk-diag runs (EXPERIMENT_SPEC.md section 10).

Reads  tdmpc2/logs/<task>/<seed>/<exp_name>/metrics_{train,eval}.jsonl
Writes report/table_per_seed.csv, report/table.csv, report/summary.md,
       report/curves/<metric>.csv, and report/fig_*.png if matplotlib is importable.

Usage (repo root, inside or outside the container; needs numpy + pandas):
    python scripts/analyze.py --task dog-trot
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

VARIANTS = ['A_base', 'B_noplan', 'C_chunk', 'D_chunk_mpc', 'E_distill']
EVAL_METRICS = ['episode_reward_plan', 'episode_reward_prior', 'verr_plan_rel', 'verr_prior_rel',
				'verr_plan_absrel', 'verr_prior_absrel']
TRAIN_METRICS = ['delta_q_rel_mean', 'delta_q_rel_max', 'verr_data_rel', 'verr_data_absrel',
				 'pi_grad_norm_mean', 'pi_grad_norm_max', 'grad_norm_mean', 'grad_norm_max',
				 'chunk_incons', 'first_diff']
TRAIN_PATTERNS = [r'pi_agrad_\d+', r'consistency_\d+']


def read_jsonl(fp):
	if not fp.exists():
		return pd.DataFrame()
	rows = [json.loads(line) for line in fp.read_text().splitlines() if line.strip()]
	return pd.DataFrame(rows)


def load(log_root, task, variants):
	runs = {}  # (variant, seed) -> dict(train=df, eval=df)
	task_dir = log_root / task
	if not task_dir.exists():
		raise SystemExit(f'No logs at {task_dir}')
	for seed_dir in sorted(task_dir.iterdir()):
		if not seed_dir.is_dir():
			continue
		for v in variants:
			d = seed_dir / v
			if d.exists():
				runs[(v, seed_dir.name)] = dict(train=read_jsonl(d / 'metrics_train.jsonl'),
												eval=read_jsonl(d / 'metrics_eval.jsonl'))
	return runs


def per_seed_table(runs, last_eps):
	rows = []
	for (v, seed), r in runs.items():
		tr, ev = r['train'], r['eval']
		row = dict(variant=v, seed=seed)
		if len(ev):
			last = ev.sort_values('step').iloc[-1]
			row['eval_step'] = int(last['step'])
			for k in EVAL_METRICS:
				row[k] = last.get(k, np.nan)
		if len(tr):
			tail = tr.sort_values('step').tail(last_eps)
			row['train_step'] = int(tr['step'].max())
			for k in ['delta_q_rel_mean', 'verr_data_rel', 'verr_data_absrel', 'chunk_incons', 'first_diff']:
				row[k] = tail[k].mean() if k in tail else np.nan
			if {'pi_grad_norm_max', 'pi_grad_norm_mean'} <= set(tail.columns):
				# mean over episodes of the per-episode ratio max/mean
				row['pi_gn_max_over_mean'] = (tail['pi_grad_norm_max'] / tail['pi_grad_norm_mean']).mean()
			row['steps_per_second'] = tr.sort_values('step')['steps_per_second'].iloc[-1]
		rows.append(row)
	return pd.DataFrame(rows).sort_values(['variant', 'seed']) if rows else pd.DataFrame()


def aggregate_table(df):
	num = df.drop(columns=['seed']).groupby('variant')
	mean, lo, hi = num.mean(numeric_only=True), num.min(numeric_only=True), num.max(numeric_only=True)
	n = df.groupby('variant')['seed'].count().rename('n_seeds')
	out = mean.copy()
	for c in mean.columns:
		out[c] = [f'{m:.4g} [{a:.4g}, {b:.4g}]' if pd.notna(m) else 'n/a'
				  for m, a, b in zip(mean[c], lo[c], hi[c])]
	return pd.concat([n, out], axis=1)


def curves(runs, metric, kind, smooth):
	"""Return DataFrame indexed by step with columns <variant>_{mean,min,max} (over seeds)."""
	per_variant = {}
	for (v, seed), r in runs.items():
		df = r[kind]
		if not len(df) or metric not in df:
			continue
		s = df[['step', metric]].dropna().groupby('step')[metric].mean().sort_index()
		if kind == 'train' and smooth > 1:
			s = s.rolling(smooth, min_periods=1).mean()
		per_variant.setdefault(v, []).append(s.rename(seed))
	out = {}
	for v, series in per_variant.items():
		m = pd.concat(series, axis=1)
		out[f'{v}_mean'], out[f'{v}_min'], out[f'{v}_max'] = m.mean(1), m.min(1), m.max(1)
	return pd.DataFrame(out)


def train_metric_names(runs):
	names = list(TRAIN_METRICS)
	cols = set()
	for r in runs.values():
		cols |= set(r['train'].columns)
	for p in TRAIN_PATTERNS:
		names += sorted(c for c in cols if re.fullmatch(p, c))
	return names


def to_md(df):
	cols = list(df.columns)
	lines = ['| ' + ' | '.join(map(str, cols)) + ' |', '|' + '---|' * len(cols)]
	for _, r in df.iterrows():
		lines.append('| ' + ' | '.join(f'{x:.4g}' if isinstance(x, float) else str(x) for x in r) + ' |')
	return '\n'.join(lines)


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--logs', default='tdmpc2/logs')
	ap.add_argument('--task', default='dog-trot')
	ap.add_argument('--out', default='report')
	ap.add_argument('--variants', default=','.join(VARIANTS))
	ap.add_argument('--last_eps', type=int, default=100, help='train episodes at the end used in the table')
	ap.add_argument('--smooth', type=int, default=20, help='rolling window (episodes) for train curves')
	args = ap.parse_args()

	out = Path(args.out)
	(out / 'curves').mkdir(parents=True, exist_ok=True)
	runs = load(Path(args.logs), args.task, args.variants.split(','))
	print(f'Loaded {len(runs)} runs: {sorted(runs)}')

	per_seed = per_seed_table(runs, args.last_eps)
	per_seed.to_csv(out / 'table_per_seed.csv', index=False)
	agg = aggregate_table(per_seed) if len(per_seed) else pd.DataFrame()
	agg.to_csv(out / 'table.csv')

	metrics = [(m, 'eval') for m in EVAL_METRICS] + [(m, 'train') for m in train_metric_names(runs)]
	all_curves = {}
	for m, kind in metrics:
		c = curves(runs, m, kind, args.smooth)
		if len(c):
			c.to_csv(out / 'curves' / f'{m}.csv')
			all_curves[m] = c

	try:
		import matplotlib
		matplotlib.use('Agg')
		import matplotlib.pyplot as plt
		groups = {
			'returns': ['episode_reward_plan', 'episode_reward_prior'],
			'value_error': ['delta_q_rel_mean', 'verr_plan_rel', 'verr_prior_rel', 'verr_data_rel'],
			'grad_norm': ['pi_grad_norm_mean', 'pi_grad_norm_max'],
			'chunk': ['chunk_incons', 'first_diff'],
			'agrad': [m for m in all_curves if m.startswith('pi_agrad_')],
			'consistency': [m for m in all_curves if m.startswith('consistency_')],
		}
		for name, ms in groups.items():
			ms = [m for m in ms if m in all_curves]
			if not ms:
				continue
			fig, axes = plt.subplots(1, len(ms), figsize=(4.5 * len(ms), 3.5), squeeze=False)
			for ax, m in zip(axes[0], ms):
				c = all_curves[m]
				for v in [v for v in VARIANTS if f'{v}_mean' in c]:
					line, = ax.plot(c.index, c[f'{v}_mean'], label=v)
					ax.fill_between(c.index, c[f'{v}_min'], c[f'{v}_max'], alpha=0.2, color=line.get_color())
				ax.set_title(m)
				ax.set_xlabel('agent step (env step = 2x)')
			axes[0][0].legend(fontsize=8)
			fig.tight_layout()
			fig.savefig(out / f'fig_{name}.png', dpi=120)
			plt.close(fig)
		figs = f'{out}/fig_*.png'
	except ImportError:
		figs = 'matplotlib not installed: figures skipped, curves are in report/curves/*.csv'

	md = ['# chunk-diag summary', '',
		  f'Task: `{args.task}`. Eval columns: last eval. Train columns: mean over the last {args.last_eps} episodes.',
		  '`pi_gn_max_over_mean` = mean over those episodes of (per-episode max / per-episode mean) of `pi_grad_norm`.',
		  'Aggregated cells: seed mean [min, max]. Two seeds: no significance claims.', '',
		  '## Per seed', '', to_md(per_seed) if len(per_seed) else '(none)', '',
		  '## Over seeds', '', to_md(agg.reset_index()) if len(agg) else '(none)', '',
		  f'Figures: {figs}', '']
	(out / 'summary.md').write_text('\n'.join(md))
	print(f'Wrote {out}/summary.md, table.csv, table_per_seed.csv, curves/ ; {figs}')


if __name__ == '__main__':
	main()

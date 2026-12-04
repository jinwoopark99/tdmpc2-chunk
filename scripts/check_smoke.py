"""
Check Stage 0-2 smoke-test completion criteria (EXPERIMENT_SPEC.md 3, 4.6, 5.6).
Usage (repo root):  python scripts/check_smoke.py [--logs tdmpc2/logs] [--task dog-trot] [--seed 1]
Prints, per run: finished?, final eval rewards, steps/s, NaN check, missing diagnostic keys.
"""
import argparse
import json
import math
from pathlib import Path

H = 3
TRAIN_KEYS = ['delta_q', 'delta_q_rel', 'q_buf_mean', 'delta_q_mean', 'delta_q_max', 'delta_q_rel_mean',
			  'delta_q_rel_max', 'pi_grad_norm_mean', 'pi_grad_norm_max', 'grad_norm_mean', 'grad_norm_max',
			  'verr_data_signed', 'verr_data_rel', 'verr_data_absrel', 'G_mean', 'qhat_mean', 'env_step'] + \
			 [f'consistency_{k}' for k in range(H)]
EVAL_KEYS = [f'{p}_{m}' for m in ('plan', 'prior') for p in
			 ('episode_reward', 'verr', 'v0_hat', 'G0')]
EVAL_KEYS = [k for k in EVAL_KEYS if not k.startswith('verr_')] + \
			[f'verr_{m}_{s}' for m in ('plan', 'prior') for s in ('signed', 'rel', 'absrel')]
CHUNK_KEYS = ['chunk_incons', 'first_diff'] + [f'pi_agrad_{k}' for k in range(H)]
RUNS = {  # exp_name -> (expects diag keys, expects chunk keys, horizon)
	'smoke': (False, False, H),
	'smoke_diag': (True, False, H),
	'smoke_B_noplan': (True, False, H),
	'smoke_chunk_h1': (True, True, 1),
	'smoke_C': (True, True, H),
	'smoke_D': (True, True, H),
	'D_check': (True, True, H),   # v2 Stage A
}
V2_TRAIN = ['act_dist', 'act_dist_mean']
V2_CHUNK_TRAIN = [f'mu_abs_{k}' for k in range(H)] + [f'slot_diff_{k}' for k in range(1, H)]
V2_CHUNK_EVAL = [f'sens_{j}_{k}' for j in range(H) for k in range(H)]


def stage_a_report(tr, ev, last=10):
	"""Print the values v2 spec 3.5 asks to report."""
	for r in ev:
		if 'sens_0_0' not in r:
			continue
		print(f"    sens at eval step {r['step']} (row j = output z_(j+1), col k = shuffled action slot):")
		for j in range(H):
			print('      j=%d  ' % j + '  '.join(f"{r[f'sens_{j}_{k}']:.3e}" for k in range(H)))
		ok = r['sens_0_0'] > max(r['sens_0_1'], r['sens_0_2'])
		print(f"      sens_0_0 > sens_0_1, sens_0_2 : {ok}" + ('' if ok else '   <-- STOP condition (v2 3.1)'))
	keys = ['chunk_incons', 'first_diff'] + V2_CHUNK_TRAIN + ['act_dist_mean', 'delta_q_rel_mean']
	tail = tr[-last:]
	vals = {k: sum(r[k] for r in tail if k in r) / max(1, sum(k in r for r in tail)) for k in keys}
	print(f'    mean over last {len(tail)} episodes:')
	for k in keys:
		print(f'      {k:<18} {vals[k]:.4g}')


def read(fp):
	return [json.loads(l) for l in fp.read_text().splitlines() if l.strip()] if fp.exists() else []


def has_nan(rows):
	return sorted({k for r in rows for k, v in r.items() if isinstance(v, float) and not math.isfinite(v)})


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--logs', default='tdmpc2/logs')
	ap.add_argument('--task', default='dog-trot')
	ap.add_argument('--seed', default='1')
	args = ap.parse_args()
	root = Path(args.logs) / args.task / args.seed
	for exp, (diag, chunk, h) in RUNS.items():
		d = root / exp
		if not d.exists():
			print(f'[{exp}] not run')
			continue
		tr, ev = read(d / 'metrics_train.jsonl'), read(d / 'metrics_eval.jsonl')
		out = (d / 'stdout.log').read_text(errors='ignore') if (d / 'stdout.log').exists() else ''
		done = 'Training completed successfully' in out
		print(f'[{exp}] finished={done} train_rows={len(tr)} eval_rows={len(ev)}')
		for r in ev:
			extra = '' if 'episode_reward_plan' not in r else \
				f"  plan={r['episode_reward_plan']:.1f} prior={r['episode_reward_prior']:.1f}"
			print(f"    eval step={r['step']:>6}  episode_reward={r['episode_reward']:.1f}{extra}")
		if tr:
			print(f"    steps_per_second(last)={tr[-1].get('steps_per_second', float('nan')):.1f}")
		nan = has_nan(tr + ev)
		print(f'    non-finite keys: {nan if nan else "none"}')
		if diag:
			tk = set().union(*[r.keys() for r in tr]) if tr else set()
			ek = set().union(*[r.keys() for r in ev]) if ev else set()
			need_t = [k for k in TRAIN_KEYS if not (h == 1 and k.startswith('delta_q') or k == 'q_buf_mean' and h == 1)]
			need_t = [k for k in need_t if not (k.startswith('consistency_') and int(k.split('_')[1]) >= h)]
			if chunk:
				need_t += [k for k in CHUNK_KEYS if not (h == 1 and k == 'chunk_incons')
						   and not (k.startswith('pi_agrad_') and int(k.split('_')[-1]) >= h)]
			need_e = list(EVAL_KEYS)
			if exp == 'D_check':
				need_t += V2_TRAIN + V2_CHUNK_TRAIN
				need_e += V2_CHUNK_EVAL
			miss_t = [k for k in need_t if k not in tk]
			miss_e = [k for k in need_e if k not in ek]
			print(f'    missing train keys: {miss_t if miss_t else "none"}')
			print(f'    missing eval keys:  {miss_e if miss_e else "none"}')
			if 'delta_q_rel_mean' in tk:
				last = [r for r in tr if 'delta_q_rel_mean' in r][-1]
				print(f"    last ep: delta_q_rel_mean={last['delta_q_rel_mean']:.3g} "
					  f"verr_data_rel={last.get('verr_data_rel', float('nan')):.3g} "
					  f"pi_gn max/mean={last['pi_grad_norm_max']:.3g}/{last['pi_grad_norm_mean']:.3g}")
			if exp == 'D_check':
				stage_a_report(tr, ev)


if __name__ == '__main__':
	main()

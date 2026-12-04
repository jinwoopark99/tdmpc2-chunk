from time import time

import numpy as np
import torch
from tensordict.tensordict import TensorDict
from common import math
from trainer.base import Trainer


# Per-update metrics aggregated (mean / max) within each training episode
AGG_KEYS = ('pi_grad_norm', 'grad_norm', 'delta_q', 'delta_q_rel', 'act_dist')


class OnlineTrainer(Trainer):
	"""Trainer class for single-task online TD-MPC2 training."""

	def __init__(self, *args, **kwargs):
		super().__init__(*args, **kwargs)
		self._step = 0
		self._ep_idx = 0
		self._start_time = time()
		self._agg_sum, self._agg_max, self._agg_cnt = {}, {}, {}

	def common_metrics(self):
		"""Return a dictionary of current metrics."""
		elapsed_time = time() - self._start_time
		return dict(
			step=self._step,
			episode=self._ep_idx,
			elapsed_time=elapsed_time,
			steps_per_second=self._step / elapsed_time
		)

	# ------------------------------------------------------------------ diagnostics
	def _aggregate(self, metrics):
		"""Accumulate per-update metrics (out-of-place, safe with CUDA graphs)."""
		for k in AGG_KEYS:
			if k not in metrics:
				continue
			v = metrics[k].detach().float()
			if k in self._agg_sum:
				self._agg_sum[k] = self._agg_sum[k] + v
				self._agg_max[k] = torch.maximum(self._agg_max[k], v)
				self._agg_cnt[k] += 1
			else:
				self._agg_sum[k], self._agg_max[k], self._agg_cnt[k] = v.clone(), v.clone(), 1

	def _flush_aggregate(self):
		"""Return `{k}_mean`, `{k}_max` over the updates of the current episode and reset."""
		out = {}
		for k in self._agg_sum:
			out[f'{k}_mean'] = (self._agg_sum[k] / self._agg_cnt[k]).item()
			out[f'{k}_max'] = self._agg_max[k].item()
		self._agg_sum, self._agg_max, self._agg_cnt = {}, {}, {}
		return out

	@torch.no_grad()
	def _value_stats(self, obs, action, reward):
		"""
		Discounted Monte-Carlo return G_t of one episode and the critic estimate
		q_hat_t = mean_ensemble Q(encode(obs_t), a_t), where a_t is the executed action.
		obs: [>=T, obs_dim], action: [T, A], reward: [T].
		"""
		T = reward.shape[0]
		gamma = float(self.agent.discount)
		r = reward.detach().double().cpu().view(-1)
		G = torch.zeros(T, dtype=torch.float64)
		running = 0.
		for t in reversed(range(T)):
			running = r[t] + gamma * running
			G[t] = running
		t_idx = torch.arange(T, dtype=torch.float64)
		valid = gamma ** (T - t_idx) <= self.cfg.diag_gamma_tol
		device = self.agent.device
		z = self.agent.model.encode(obs[:T].to(device), None)
		q = self.agent.model.Q(z, action.to(device).float(), None, return_type='all')
		qhat = math.two_hot_inv(q, self.cfg).mean(0).view(-1).double().cpu()
		return dict(G=G, qhat=qhat, valid=valid)

	@staticmethod
	def _value_error_summary(stats, prefix):
		"""Pool valid timesteps of a list of `_value_stats` outputs into value-error metrics."""
		G = torch.cat([s['G'][s['valid']] for s in stats])
		q = torch.cat([s['qhat'][s['valid']] for s in stats])
		if G.numel() == 0:
			return {}
		diff = q - G
		denom = G.abs().mean() + 1e-6
		return {
			f'{prefix}_signed': diff.mean().item(),
			f'{prefix}_rel': (diff.mean() / denom).item(),
			f'{prefix}_absrel': (diff.abs().mean() / denom).item(),
			f'{prefix}_G_mean': G.mean().item(),
			f'{prefix}_qhat_mean': q.mean().item(),
		}

	def _run_eval(self, use_mpc=None, collect=False, video=True):
		"""Run `eval_episodes` evaluation episodes, optionally overriding `cfg.mpc`."""
		ep_rewards, ep_successes, ep_lengths, stats = [], [], [], []
		video = video and self.cfg.save_video
		for i in range(self.cfg.eval_episodes):
			obs, done, ep_reward, t = self.env.reset(), False, 0, 0
			obs_l, act_l, rew_l = [obs], [], []
			if video:
				self.logger.video.init(self.env, enabled=(i==0))
			while not done:
				torch.compiler.cudagraph_mark_step_begin()
				action = self.agent.act(obs, t0=t==0, eval_mode=True, use_mpc=use_mpc)
				obs, reward, done, info = self.env.step(action)
				ep_reward += reward
				t += 1
				if collect:
					obs_l.append(obs)
					act_l.append(action)
					rew_l.append(float(reward))
				if video:
					self.logger.video.record(self.env)
			ep_rewards.append(ep_reward)
			ep_successes.append(info['success'])
			ep_lengths.append(t)
			if collect:
				stats.append(self._value_stats(torch.stack(obs_l), torch.stack(act_l), torch.tensor(rew_l)))
			if video:
				self.logger.video.save(self._step)
		return ep_rewards, ep_successes, ep_lengths, stats

	def _eval_diag(self):
		"""Evaluate both with the planner (`_plan`) and with the policy prior alone (`_prior`)."""
		out = {}
		for name, use_mpc in (('plan', True), ('prior', False)):
			ep_rewards, ep_successes, ep_lengths, stats = self._run_eval(
				use_mpc=use_mpc, collect=True, video=(use_mpc == self.cfg.mpc))
			out[f'episode_reward_{name}'] = np.nanmean(ep_rewards)
			out[f'episode_success_{name}'] = np.nanmean(ep_successes)
			out[f'episode_length_{name}'] = np.nanmean(ep_lengths)
			out.update(self._value_error_summary(stats, f'verr_{name}'))
			out[f'v0_hat_{name}'] = float(np.mean([s['qhat'][0].item() for s in stats]))
			out[f'G0_{name}'] = float(np.mean([s['G'][0].item() for s in stats]))
		# Chunk-model causality check on one buffer batch (v2 spec 3.1)
		if self.cfg.chunk and self.buffer.num_eps > 0:
			obs, action, _, _, task = self.buffer.sample()
			out.update(self.agent.chunk_causality(obs, action, task))
		# Backward-compatible keys: the mode used for training (`cfg.mpc`)
		main = 'plan' if self.cfg.mpc else 'prior'
		out['episode_reward'] = out[f'episode_reward_{main}']
		out['episode_success'] = out[f'episode_success_{main}']
		out['episode_length'] = out[f'episode_length_{main}']
		return out

	def _verr_data(self):
		"""Value error w.r.t. the data-collecting policy, on the episode just finished."""
		obs = torch.cat([td['obs'] for td in self._tds])
		action = torch.cat([td['action'] for td in self._tds[1:]])
		reward = torch.cat([td['reward'] for td in self._tds[1:]])
		out = self._value_error_summary([self._value_stats(obs, action, reward)], 'verr_data')
		if 'verr_data_G_mean' in out:
			out['G_mean'] = out.pop('verr_data_G_mean')
			out['qhat_mean'] = out.pop('verr_data_qhat_mean')
		return out

	# ------------------------------------------------------------------ original
	def eval(self):
		"""Evaluate a TD-MPC2 agent."""
		if self.cfg.diag:
			return self._eval_diag()
		ep_rewards, ep_successes, ep_lengths = [], [], []
		for i in range(self.cfg.eval_episodes):
			obs, done, ep_reward, t = self.env.reset(), False, 0, 0
			if self.cfg.save_video:
				self.logger.video.init(self.env, enabled=(i==0))
			while not done:
				torch.compiler.cudagraph_mark_step_begin()
				action = self.agent.act(obs, t0=t==0, eval_mode=True)
				obs, reward, done, info = self.env.step(action)
				ep_reward += reward
				t += 1
				if self.cfg.save_video:
					self.logger.video.record(self.env)
			ep_rewards.append(ep_reward)
			ep_successes.append(info['success'])
			ep_lengths.append(t)
			if self.cfg.save_video:
				self.logger.video.save(self._step)
		return dict(
			episode_reward=np.nanmean(ep_rewards),
			episode_success=np.nanmean(ep_successes),
			episode_length= np.nanmean(ep_lengths),
		)

	def to_td(self, obs, action=None, reward=None, terminated=None):
		"""Creates a TensorDict for a new episode."""
		if isinstance(obs, dict):
			obs = TensorDict(obs, batch_size=(), device='cpu')
		else:
			obs = obs.unsqueeze(0).cpu()
		if action is None:
			action = torch.full_like(self.env.rand_act(), float('nan'))
		if reward is None:
			reward = torch.tensor(float('nan'))
		if terminated is None:
			terminated = torch.tensor(float('nan'))
		td = TensorDict(
			obs=obs,
			action=action.unsqueeze(0),
			reward=reward.unsqueeze(0),
			terminated=terminated.unsqueeze(0),
		batch_size=(1,))
		return td

	def train(self):
		"""Train a TD-MPC2 agent."""
		train_metrics, done, eval_next = {}, True, False
		while self._step <= self.cfg.steps:
			# Evaluate agent periodically
			if self._step % self.cfg.eval_freq == 0:
				eval_next = True

			# Reset environment
			if done:
				if eval_next:
					eval_metrics = self.eval()
					eval_metrics.update(self.common_metrics())
					if self.cfg.diag:
						eval_metrics['env_step'] = 2 * self._step  # DMControl action repeat 2
					self.logger.log(eval_metrics, 'eval')
					eval_next = False

				if self._step > 0:
					if info['terminated'] and not self.cfg.episodic:
						raise ValueError('Termination detected but you are not in episodic mode. ' \
						'Set `episodic=true` to enable support for terminations.')
					train_metrics.update(
						episode_reward=torch.tensor([td['reward'] for td in self._tds[1:]]).sum(),
						episode_success=info['success'],
						episode_length=len(self._tds),
						episode_terminated=info['terminated'])
					train_metrics.update(self.common_metrics())
					if self.cfg.diag:
						train_metrics.update(self._flush_aggregate())
						train_metrics['env_step'] = 2 * self._step  # DMControl action repeat 2
						if self._step > self.cfg.seed_steps:
							train_metrics.update(self._verr_data())
					self.logger.log(train_metrics, 'train')
					self._ep_idx = self.buffer.add(torch.cat(self._tds))

				obs = self.env.reset()
				self._tds = [self.to_td(obs)]

			# Collect experience
			if self._step > self.cfg.seed_steps:
				action = self.agent.act(obs, t0=len(self._tds)==1)
			else:
				action = self.env.rand_act()
			obs, reward, done, info = self.env.step(action)
			self._tds.append(self.to_td(obs, action, reward, info['terminated']))

			# Update agent
			if self._step >= self.cfg.seed_steps:
				if self._step == self.cfg.seed_steps:
					num_updates = self.cfg.seed_steps
					print('Pretraining agent on seed data...')
				else:
					num_updates = 1
				for _ in range(num_updates):
					_train_metrics = self.agent.update(self.buffer)
					if self.cfg.diag:
						self._aggregate(_train_metrics)
				train_metrics.update(_train_metrics)

			self._step += 1

		self.logger.finish(self.agent)

import torch
import torch.nn.functional as F

from common import math
from common.scale import RunningScale
from common.world_model import WorldModel
from common.layers import api_model_conversion


class TDMPC2(torch.nn.Module):
	"""
	TD-MPC2 agent. Implements training + inference.
	Can be used for both single-task and multi-task experiments,
	and supports both state and pixel observations.
	"""

	def __init__(self, cfg):
		super().__init__()
		self.cfg = cfg
		self.device = torch.device('cuda:0')
		self.model = WorldModel(cfg).to(self.device)
		self.optim = torch.optim.Adam([
			{'params': self.model._encoder.parameters(), 'lr': self.cfg.lr*self.cfg.enc_lr_scale},
			{'params': self.model._dynamics.parameters()},
			{'params': self.model._reward.parameters()},
			{'params': self.model._termination.parameters() if self.cfg.episodic else []},
			{'params': self.model._Qs.parameters()},
			{'params': self.model._task_emb.parameters() if self.cfg.multitask else []
			 },
			{'params': self.model._dynamics_chunk.parameters() if self.cfg.chunk else []},
		], lr=self.cfg.lr, capturable=True)
		self.pi_optim = torch.optim.Adam(self.model._pi.parameters(), lr=self.cfg.lr, eps=1e-5, capturable=True)
		self.model.eval()
		self.scale = RunningScale(cfg)
		self.cfg.iterations += 2*int(cfg.action_dim >= 20) # Heuristic for large action spaces
		self.discount = torch.tensor(
			[self._get_discount(ep_len) for ep_len in cfg.episode_lengths], device='cuda:0'
		) if self.cfg.multitask else self._get_discount(cfg.episode_length)
		print('Episode length:', cfg.episode_length)
		print('Discount factor:', self.discount)
		self._prev_mean = torch.nn.Buffer(torch.zeros(self.cfg.horizon, self.cfg.action_dim, device=self.device))
		if cfg.compile and cfg.chunk and cfg.diag and cfg.diag_agrad:
			# autograd.grad w.r.t. an intermediate tensor fails inside torch.compile (spec 5.5: disable this item only)
			print('compile=true: disabling diag_agrad (pi_agrad_k not logged).')
			self.cfg.diag_agrad = False
		if cfg.compile:
			print('Compiling update function with torch.compile...')
			self._update = torch.compile(self._update, mode="reduce-overhead")

	@property
	def plan(self):
		_plan_val = getattr(self, "_plan_val", None)
		if _plan_val is not None:
			return _plan_val
		if self.cfg.compile:
			plan = torch.compile(self._plan, mode="reduce-overhead")
		else:
			plan = self._plan
		self._plan_val = plan
		return self._plan_val

	def _get_discount(self, episode_length):
		"""
		Returns discount factor for a given episode length.
		Simple heuristic that scales discount linearly with episode length.
		Default values should work well for most tasks, but can be changed as needed.

		Args:
			episode_length (int): Length of the episode. Assumes episodes are of fixed length.

		Returns:
			float: Discount factor for the task.
		"""
		frac = episode_length/self.cfg.discount_denom
		return min(max((frac-1)/(frac), self.cfg.discount_min), self.cfg.discount_max)

	def save(self, fp):
		"""
		Save state dict of the agent to filepath.

		Args:
			fp (str): Filepath to save state dict to.
		"""
		torch.save({"model": self.model.state_dict()}, fp)

	def load(self, fp):
		"""
		Load a saved state dict from filepath (or dictionary) into current agent.

		Args:
			fp (str or dict): Filepath or state dict to load.
		"""
		if isinstance(fp, dict):
			state_dict = fp
		else:
			state_dict = torch.load(fp, map_location=torch.get_default_device(), weights_only=False)
		state_dict = state_dict["model"] if "model" in state_dict else state_dict
		state_dict = api_model_conversion(self.model.state_dict(), state_dict)
		self.model.load_state_dict(state_dict)
		return

	@torch.no_grad()
	def act(self, obs, t0=False, eval_mode=False, task=None, use_mpc=None):
		"""
		Select an action by planning in the latent space of the world model.

		Args:
			obs (torch.Tensor): Observation from the environment.
			t0 (bool): Whether this is the first observation in the episode.
			eval_mode (bool): Whether to use the mean of the action distribution.
			task (int): Task index (only used for multi-task experiments).
			use_mpc (bool): Override `cfg.mpc` (None: follow `cfg.mpc`).

		Returns:
			torch.Tensor: Action to take in the environment.
		"""
		obs = obs.to(self.device, non_blocking=True).unsqueeze(0)
		if task is not None:
			task = torch.tensor([task], device=self.device)
		if use_mpc is None:
			use_mpc = self.cfg.mpc
		if use_mpc:
			return self.plan(obs, t0=t0, eval_mode=eval_mode, task=task).cpu()
		z = self.model.encode(obs, task)
		action, info = self.model.pi(z, task)
		if eval_mode:
			action = info["mean"]
		return action[0].cpu()

	@torch.no_grad()
	def _estimate_value(self, z, actions, task):
		"""Estimate value of a trajectory starting at latent state z and executing given actions."""
		G, discount = 0, 1
		termination = torch.zeros(self.cfg.num_samples, 1, dtype=torch.float32, device=z.device)
		if self.cfg.chunk:
			# Chunk dynamics: z_1..z_H in one call; rewards at (z_0,a_0),...,(z_{H-1},a_{H-1})
			z_pred = self.model.next_chunk(z, actions.permute(1, 0, 2), task)
			for t in range(self.cfg.horizon):
				z_t = z if t == 0 else z_pred[t-1]
				reward = math.two_hot_inv(self.model.reward(z_t, actions[t], task), self.cfg)
				G = G + discount * (1-termination) * reward
				discount = discount * self.discount
				if self.cfg.episodic:
					termination = torch.clip(termination + (self.model.termination(z_pred[t], task) > 0.5).float(), max=1.)
			z = z_pred[-1]
			action, _ = self.model.pi(z, task)
			return G + discount * (1-termination) * self.model.Q(z, action, task, return_type='avg')
		for t in range(self.cfg.horizon):
			reward = math.two_hot_inv(self.model.reward(z, actions[t], task), self.cfg)
			z = self.model.next(z, actions[t], task)
			G = G + discount * (1-termination) * reward
			discount_update = self.discount[torch.tensor(task)] if self.cfg.multitask else self.discount
			discount = discount * discount_update
			if self.cfg.episodic:
				termination = torch.clip(termination + (self.model.termination(z, task) > 0.5).float(), max=1.)
		action, _ = self.model.pi(z, task)
		return G + discount * (1-termination) * self.model.Q(z, action, task, return_type='avg')

	@torch.no_grad()
	def _plan(self, obs, t0=False, eval_mode=False, task=None):
		"""
		Plan a sequence of actions using the learned world model.

		Args:
			z (torch.Tensor): Latent state from which to plan.
			t0 (bool): Whether this is the first observation in the episode.
			eval_mode (bool): Whether to use the mean of the action distribution.
			task (Torch.Tensor): Task index (only used for multi-task experiments).

		Returns:
			torch.Tensor: Action to take in the environment.
		"""
		# Sample policy trajectories
		z = self.model.encode(obs, task)
		if self.cfg.num_pi_trajs > 0 and self.cfg.chunk:
			pi_chunk, _ = self.model.pi_chunk(z.repeat(self.cfg.num_pi_trajs, 1), task)  # [n, H, A]
			pi_actions = pi_chunk.permute(1, 0, 2).contiguous()                        # [H, n, A]
		elif self.cfg.num_pi_trajs > 0:
			pi_actions = torch.empty(self.cfg.horizon, self.cfg.num_pi_trajs, self.cfg.action_dim, device=self.device)
			_z = z.repeat(self.cfg.num_pi_trajs, 1)
			for t in range(self.cfg.horizon-1):
				pi_actions[t], _ = self.model.pi(_z, task)
				_z = self.model.next(_z, pi_actions[t], task)
			pi_actions[-1], _ = self.model.pi(_z, task)

		# Initialize state and parameters
		z = z.repeat(self.cfg.num_samples, 1)
		mean = torch.zeros(self.cfg.horizon, self.cfg.action_dim, device=self.device)
		std = torch.full((self.cfg.horizon, self.cfg.action_dim), self.cfg.max_std, dtype=torch.float, device=self.device)
		if not t0:
			mean[:-1] = self._prev_mean[1:]
		actions = torch.empty(self.cfg.horizon, self.cfg.num_samples, self.cfg.action_dim, device=self.device)
		if self.cfg.num_pi_trajs > 0:
			actions[:, :self.cfg.num_pi_trajs] = pi_actions

		# Iterate MPPI
		for _ in range(self.cfg.iterations):

			# Sample actions
			r = torch.randn(self.cfg.horizon, self.cfg.num_samples-self.cfg.num_pi_trajs, self.cfg.action_dim, device=std.device)
			actions_sample = mean.unsqueeze(1) + std.unsqueeze(1) * r
			actions_sample = actions_sample.clamp(-1, 1)
			actions[:, self.cfg.num_pi_trajs:] = actions_sample
			if self.cfg.multitask:
				actions = actions * self.model._action_masks[task]

			# Compute elite actions
			value = self._estimate_value(z, actions, task).nan_to_num(0)
			elite_idxs = torch.topk(value.squeeze(1), self.cfg.num_elites, dim=0).indices
			elite_value, elite_actions = value[elite_idxs], actions[:, elite_idxs]

			# Update parameters
			max_value = elite_value.max(0).values
			score = torch.exp(self.cfg.temperature*(elite_value - max_value))
			score = score / score.sum(0)
			mean = (score.unsqueeze(0) * elite_actions).sum(dim=1) / (score.sum(0) + 1e-9)
			std = ((score.unsqueeze(0) * (elite_actions - mean.unsqueeze(1)) ** 2).sum(dim=1) / (score.sum(0) + 1e-9)).sqrt()
			std = std.clamp(self.cfg.min_std, self.cfg.max_std)
			if self.cfg.multitask:
				mean = mean * self.model._action_masks[task]
				std = std * self.model._action_masks[task]

		# Select action
		rand_idx = math.gumbel_softmax_sample(score.squeeze(1))
		actions = torch.index_select(elite_actions, 1, rand_idx).squeeze(1)
		a, std = actions[0], std[0]
		if not eval_mode:
			a = a + std * torch.randn(self.cfg.action_dim, device=std.device)
		self._prev_mean.copy_(mean)
		return a.clamp(-1, 1)

	def update_pi(self, zs, task):
		"""
		Update policy using a sequence of latent states.

		Args:
			zs (torch.Tensor): Sequence of latent states.
			task (torch.Tensor): Task index (only used for multi-task experiments).

		Returns:
			float: Loss of the policy update.
		"""
		action, info = self.model.pi(zs, task)
		qs = self.model.Q(zs, action, task, return_type='avg', detach=True)
		self.scale.update(qs[0])
		qs = self.scale(qs)

		# Loss is a weighted sum of Q-values
		rho = torch.pow(self.cfg.rho, torch.arange(len(qs), device=self.device))
		pi_loss = (-(self.cfg.entropy_coef * info["scaled_entropy"] + qs).mean(dim=(1,2)) * rho).mean()
		pi_loss.backward()
		pi_grad_norm = torch.nn.utils.clip_grad_norm_(self.model._pi.parameters(), self.cfg.grad_clip_norm)
		self.pi_optim.step()
		self.pi_optim.zero_grad(set_to_none=True)

		info = {
			"pi_loss": pi_loss,
			"pi_grad_norm": pi_grad_norm,
			"pi_entropy": info["entropy"],
			"pi_scaled_entropy": info["scaled_entropy"],
			"pi_scale": self.scale.value,
		}
		return info

	def update_pi_chunk(self, zs, task):
		"""
		Chunk policy update (CMPO Eq. 8):
		sum_{i=0}^{H-2} g^i R(z_i, a_i) + g^{H-1} Q(z_{H-1}, a_{H-1}),
		with z_{1..} from the chunk dynamics. Start states: all H+1 detached latents `zs`.
		"""
		H, A, L = self.cfg.horizon, self.cfg.action_dim, self.cfg.latent_dim
		T1, B = zs.shape[0], zs.shape[1]
		z0 = zs.reshape(-1, L)                              # [N, L]
		a, info = self.model.pi_chunk(z0, task)             # [N, H, A]
		z_pred = self.model.next_chunk(z0, a, task)         # [H, N, L]
		G, disc, z_k = 0, 1, z0
		for k in range(H - 1):
			G = G + disc * math.two_hot_inv(self.model.reward(z_k, a[:, k], task), self.cfg)
			z_k = z_pred[k]
			disc = disc * self.discount
		G = G + disc * self.model.Q(z_k, a[:, H-1], task, return_type='avg', detach=True)
		G = G.view(T1, B, 1)
		scaled_entropy = info["scaled_entropy"].view(T1, B, 1)
		self.scale.update(G[0])
		G = self.scale(G)

		rho = torch.pow(self.cfg.rho, torch.arange(T1, device=self.device))
		pi_loss = (-(self.cfg.entropy_coef * scaled_entropy + G).mean(dim=(1,2)) * rho).mean()

		agrad_info = {}
		if self.cfg.diag and self.cfg.diag_agrad:
			a_grad, = torch.autograd.grad(pi_loss, a, retain_graph=True)
			a_grad_norm = a_grad.detach().norm(dim=-1).mean(0)  # [H]
			for k in range(H):
				agrad_info[f"pi_agrad_{k}"] = a_grad_norm[k]

		pi_loss.backward()
		pi_grad_norm = torch.nn.utils.clip_grad_norm_(self.model._pi.parameters(), self.cfg.grad_clip_norm)
		self.pi_optim.step()
		self.pi_optim.zero_grad(set_to_none=True)
		# pi_loss also left gradients on _reward and _dynamics_chunk: drop them
		self.optim.zero_grad(set_to_none=True)

		info = {
			"pi_loss": pi_loss,
			"pi_grad_norm": pi_grad_norm,
			"pi_entropy": info["entropy"],
			"pi_scaled_entropy": info["scaled_entropy"],
			"pi_scale": self.scale.value,
		}
		info.update(agrad_info)
		return info

	@torch.no_grad()
	def _td_target(self, next_z, reward, terminated, task):
		"""
		Compute the TD-target from a reward and the observation at the following time step.

		Args:
			next_z (torch.Tensor): Latent state at the following time step.
			reward (torch.Tensor): Reward at the current time step.
			terminated (torch.Tensor): Termination signal at the current time step.
			task (torch.Tensor): Task index (only used for multi-task experiments).

		Returns:
			torch.Tensor: TD-target.
		"""
		action, _ = self.model.pi(next_z, task)
		discount = self.discount[task].unsqueeze(-1) if self.cfg.multitask else self.discount
		return reward + discount * (1-terminated) * self.model.Q(next_z, action, task, return_type='min', target=True)

	def _update(self, obs, action, reward, terminated, task=None):
		# Compute targets
		with torch.no_grad():
			next_z = self.model.encode(obs[1:], task)
			td_targets = self._td_target(next_z, reward, terminated, task)

			# Diagnostics: prior-vs-buffer action value gap on buffer states (no effect on learning)
			diag_info = {}
			if self.cfg.diag and self.cfg.horizon > 1:
				zq = next_z[:-1]                 # z_{t+1}, t = 0..H-2
				a_buf = action[1:]               # action actually executed at z_{t+1}
				a_pi, pi_info = self.model.pi(zq, task)
				q_pi = math.two_hot_inv(self.model.Q(zq, a_pi, task, return_type='all'), self.cfg).mean(0)
				q_buf = math.two_hot_inv(self.model.Q(zq, a_buf, task, return_type='all'), self.cfg).mean(0)
				delta_q = (q_pi - q_buf).mean()
				diag_info["delta_q"] = delta_q
				diag_info["delta_q_rel"] = delta_q / (q_buf.abs().mean() + 1e-6)
				diag_info["q_buf_mean"] = q_buf.mean()
				diag_info["act_dist"] = (pi_info["mean"] - a_buf).abs().mean()  # prior mean vs executed action
			if self.cfg.diag and self.cfg.chunk:
				_, info0 = self.model.pi_chunk(self.model.encode(obs[0], task), task)
				_, info1 = self.model.pi_chunk(next_z[0], task)
				mu0, mu1 = info0["mean"], info1["mean"]  # [B, H, A]
				diag_info["first_diff"] = (mu0[:, 0] - mu1[:, 0]).abs().mean()
				if self.cfg.horizon > 1:
					diag_info["chunk_incons"] = (mu0[:, 1] - mu1[:, 0]).abs().mean()
				for k in range(self.cfg.horizon):
					diag_info[f"mu_abs_{k}"] = mu0[:, k].abs().mean()
					if k > 0:
						diag_info[f"slot_diff_{k}"] = (mu0[:, k] - mu1[:, k]).abs().mean()

		# Prepare for update
		self.model.train()

		# Latent rollout
		zs = torch.empty(self.cfg.horizon+1, self.cfg.batch_size, self.cfg.latent_dim, device=self.device)
		z = self.model.encode(obs[0], task)
		zs[0] = z
		consistency_loss = 0
		consistency_steps = []
		if self.cfg.chunk:
			z_pred = self.model.next_chunk(z, action.permute(1, 0, 2), task)  # [H, B, L]
			zs = torch.cat([z.unsqueeze(0), z_pred], dim=0)
			for t in range(self.cfg.horizon):
				_consistency = F.mse_loss(z_pred[t], next_z[t])
				consistency_steps.append(_consistency)
				consistency_loss = consistency_loss + _consistency * self.cfg.rho**t
		else:
			for t, (_action, _next_z) in enumerate(zip(action.unbind(0), next_z.unbind(0))):
				z = self.model.next(z, _action, task)
				_consistency = F.mse_loss(z, _next_z)
				consistency_steps.append(_consistency)
				consistency_loss = consistency_loss + _consistency * self.cfg.rho**t
				zs[t+1] = z

		# Predictions
		_zs = zs[:-1]
		qs = self.model.Q(_zs, action, task, return_type='all')
		reward_preds = self.model.reward(_zs, action, task)
		if self.cfg.episodic:
			termination_pred = self.model.termination(zs[1:], task, unnormalized=True)

		# Compute losses
		reward_loss, value_loss = 0, 0
		for t, (rew_pred_unbind, rew_unbind, td_targets_unbind, qs_unbind) in enumerate(zip(reward_preds.unbind(0), reward.unbind(0), td_targets.unbind(0), qs.unbind(1))):
			reward_loss = reward_loss + math.soft_ce(rew_pred_unbind, rew_unbind, self.cfg).mean() * self.cfg.rho**t
			for _, qs_unbind_unbind in enumerate(qs_unbind.unbind(0)):
				value_loss = value_loss + math.soft_ce(qs_unbind_unbind, td_targets_unbind, self.cfg).mean() * self.cfg.rho**t

		consistency_loss = consistency_loss / self.cfg.horizon
		reward_loss = reward_loss / self.cfg.horizon
		if self.cfg.episodic:
			termination_loss = F.binary_cross_entropy_with_logits(termination_pred, terminated)
		else:
			termination_loss = 0.
		value_loss = value_loss / (self.cfg.horizon * self.cfg.num_q)
		total_loss = (
			self.cfg.consistency_coef * consistency_loss +
			self.cfg.reward_coef * reward_loss +
			self.cfg.termination_coef * termination_loss +
			self.cfg.value_coef * value_loss
		)

		# Update model
		total_loss.backward()
		grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm)
		self.optim.step()
		self.optim.zero_grad(set_to_none=True)

		# Update policy
		if self.cfg.chunk:
			pi_info = self.update_pi_chunk(zs.detach(), task)
		else:
			pi_info = self.update_pi(zs.detach(), task)

		# Update target Q-functions
		self.model.soft_update_target_Q()

		# Return training statistics
		self.model.eval()
		info = {
			"consistency_loss": consistency_loss,
			"reward_loss": reward_loss,
			"value_loss": value_loss,
			"termination_loss": termination_loss,
			"total_loss": total_loss,
			"grad_norm": grad_norm,
		}
		if self.cfg.episodic:
			info.update(math.termination_statistics(torch.sigmoid(termination_pred[-1]), terminated[-1]))
		for t, _consistency in enumerate(consistency_steps):
			info[f"consistency_{t}"] = _consistency
		info.update(diag_info)
		info.update(pi_info)
		return {k: v.detach().mean() if isinstance(v, torch.Tensor) else torch.tensor(v) \
			for k, v in info.items()}

	@torch.no_grad()
	def chunk_causality(self, obs, action, task=None):
		"""
		Sensitivity of the chunk dynamics outputs to each action slot (v2 spec 3.1).
		obs: [H+1, B, ...], action: [H, B, A] (one buffer batch).
		sens[j][k] = mean squared change of output z_{j+1} when action slot k is shuffled across the batch.
		A causal model has sens[j][k] ~ 0 for k > j.
		"""
		assert self.cfg.chunk
		was_training = self.model.training
		self.model.eval()
		H = self.cfg.horizon
		z0 = self.model.encode(obs[0], task)
		z_ref = self.model.next_chunk(z0, action.permute(1, 0, 2), task)  # [H, B, L]
		out = {}
		for k in range(H):
			perm = torch.randperm(action.shape[1], device=action.device)
			a = action.clone()
			a[k] = a[k][perm]
			z_k = self.model.next_chunk(z0, a.permute(1, 0, 2), task)
			for j in range(H):
				out[f"sens_{j}_{k}"] = (z_k[j] - z_ref[j]).pow(2).mean().item()
		self.model.train(was_training)
		return out

	def update(self, buffer):
		"""
		Main update function. Corresponds to one iteration of model learning.

		Args:
			buffer (common.buffer.Buffer): Replay buffer.

		Returns:
			dict: Dictionary of training statistics.
		"""
		obs, action, reward, terminated, task = buffer.sample()
		kwargs = {}
		if task is not None:
			kwargs["task"] = task
		torch.compiler.cudagraph_mark_step_begin()
		return self._update(obs, action, reward, terminated, **kwargs)

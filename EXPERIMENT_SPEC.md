# 실험 지시서: chunk actor와 MPPI의 불일치 진단 (TD-MPC2 기반)

작성: 2026-12-04. 이 문서는 coding agent가 읽고 그대로 구현·실행하기 위한 지시서다. 기준 코드는 TD-MPC2 공식 repo(`https://github.com/nicklashansen/tdmpc2`), 확인한 commit은 `332f19e4aba4bffe2dc736f45ea7f7bdc585903a`(2026-10-20)이다. 아래의 파일·함수·config 이름은 이 commit에서 직접 확인했다. 다른 commit을 쓰면 이름부터 다시 대조하라.

이 repo(`tdmpc2-chunk`)의 `tdmpc2/` 폴더는 그 commit의 코드를 git 이력 없이 그대로 복사한 것이다. 이 문서의 파일 경로(`tdmpc2.py`, `common/world_model.py` 등)는 모두 `tdmpc2/` 폴더 기준이다.

## 실행 환경

- 환경은 Docker image `jinwoo/tdmpc2-chunk:1.0`으로 이미 만들어져 있다(`docker/Dockerfile`, `docker/environment.yaml`: python 3.11, torch 2.7.1, tensordict 0.8.3, torchrl 0.8.1). Package를 새로 설치하지 않는다.
- Container 이름은 `tdmpc2_chunk`이고 host의 home이 `/workspace`로 붙어 있다. Repo가 host의 `~/JW_personal/tdmpc2-chunk`에 있으면 container 안에서는 `/workspace/JW_personal/tdmpc2-chunk`다. 경로가 다르면 먼저 확인하고 사용자에게 알린다.
- 모든 python 명령은 container 안에서 실행한다. Host에서 실행할 때의 형태:
  `docker exec tdmpc2_chunk bash -lc "cd /workspace/JW_personal/tdmpc2-chunk/tdmpc2 && python train.py ..."`
- Container가 꺼져 있으면 `docker start tdmpc2_chunk`로 켠다. Container를 지우거나 image를 다시 build하지 않는다.
- 코드 수정과 git 작업은 host의 repo에서 한다(같은 폴더가 container에 붙어 있다). Log는 `tdmpc2/logs/`에 쌓이고 git에는 넣지 않는다.

## 0. 작업 규칙

1. 새 branch `chunk-diag`에서 작업하고, 단계(Stage)마다 commit한다.
2. 새 flag를 전부 끈 상태(`chunk=false`, `diag=false`, `distill_coef=0`)에서는 원래 코드와 동작이 같아야 한다. 기존 code path를 고치지 말고 분기를 추가한다.
3. 이 문서에 없는 hyperparameter는 바꾸지 않는다. `config.yaml`의 기본값을 그대로 쓴다.
4. 개발과 smoke test는 `compile=false`로 한다. 본 실행에서 `compile=true`가 오류 없이 돌면 켜고, 아니면 끈 채로 진행하고 보고서에 적는다. 한 비교 안의 모든 변형은 같은 `compile` 설정을 쓴다.
5. 모르는 것은 추측해서 채우지 말고 멈춰서 보고한다. 특히 수치가 예상과 크게 다르면 원인을 지어내지 말고 그대로 적는다.
6. 각 Stage의 "완료 기준"을 통과한 뒤에만 다음 Stage로 간다. Stage 3과 Phase 2는 사용자의 승인을 받은 뒤에 시작한다.
7. Package 설치, dataset·checkpoint download는 하지 않는다. 필요하면 먼저 묻는다.

## 1. 배경과 가설

표기: $\pi$는 planner(MPPI), $p$는 policy prior(`model._pi`), $Q_\phi$는 학습된 critic.

TD-MPC2에서는 data를 planner가 모으는데 TD target은 prior의 action에서 $Q$를 묻는다(`_td_target`). 이 차이가 value 오차를 만든다는 것이 TD-M(PC)²(arXiv 2502.03550)의 주장이다. CMPO(arXiv 2610.14564)는 actor와 world model을 chunk 단위로 바꾸고 MPPI를 뺐다. 이 실험은 같은 코드 안에서 planner 유무와 chunk 유무를 따로 켜고 꺼서 아래를 확인한다.

Buffer 위에서 계산되는 불일치 지표:

$$\Delta(z')=\mathbb E_{a\sim p}\,Q_\phi(z',a)-Q_\phi(z',a'_{\text{buffer}})$$

$z'$는 buffer의 state, $a'_{\text{buffer}}$는 그 state에서 실제로 실행된 action이다.

| 가설 | 내용 | 확인할 값 |
|---|---|---|
| H1 | A(TD-MPC2)에서는 $\Delta>0$이 학습 내내 남고, prior만으로 실행한 return이 planner return보다 크게 낮다 | `delta_q`, `eval/episode_reward_prior` 대 `eval/episode_reward_plan` |
| H2 | Planner를 빼면(B, C) $\Delta$가 A보다 작다 | `delta_q` |
| H3 | Prior가 planner와 같은 $H$-step 목적함수를 쓰면(D) $\Delta$가 A보다 작다 | `delta_q` |
| H4 | Chunk actor의 gradient norm은 튀지 않는다 | `pi_grad_norm_max` / `pi_grad_norm_mean` |
| H5 | Chunk의 둘째 action과 다음 step의 첫 action의 차이가 학습 중 줄어든다 | `chunk_incons` |

가설은 검증되지 않았다. 결과가 가설과 반대여도 그대로 보고한다.

## 2. 변형

| 이름 | `mpc` | `chunk` | 설명 |
|---|---|---|---|
| A_base | true | false | TD-MPC2 원본 |
| B_noplan | false | false | Planner 제거, 1-step actor (불일치 제거만의 효과) |
| C_chunk | false | true | Chunk actor + chunk model, planner 없음 (CMPO 재구현) |
| D_chunk_mpc | true | true | C에 MPPI를 얹음 |
| E_distill | true | true | D + planner 열 전체를 actor에 가르침 (Stage 3, 승인 후) |

`mpc` flag는 이미 `config.yaml`에 있고 `TDMPC2.act`에서 분기한다. `horizon`은 3으로 고정한다.

## 3. Stage 0: 환경과 기준선

1. "실행 환경" 절대로 container에 접근되는지 확인한다: `docker exec tdmpc2_chunk bash -lc "python -c 'import torch; print(torch.cuda.is_available())'"`가 `True`를 출력해야 한다.
2. Smoke test(`tdmpc2/` 폴더에서): `python train.py task=dog-trot steps=20000 seed=1 exp_name=smoke enable_wandb=false save_video=false compile=false eval_freq=10000`
3. 초당 step 수(`steps_per_second`)와 GPU memory 사용량을 기록한다.

참고 사항(코드에서 확인):
- DMControl은 action repeat 2, episode 길이 500 agent step이다(`envs/dmcontrol.py`). `steps`는 agent step을 센다. 논문 그림의 x축과 비교할 때 env step = 2 × agent step일 수 있으므로 두 값을 모두 기록한다.
- Discount는 `TDMPC2._get_discount`가 정한다. Episode 길이 500이면 0.99다.
- `seed_steps = max(1000, 5*episode_length)` 동안은 random action이다.

완료 기준: smoke test가 끝까지 돌고 `logs/dog-trot/1/smoke/eval.csv`가 생긴다.

## 4. Stage 1: 진단 기록 추가 (알고리즘 변경 없음)

`config.yaml`에 추가:

```yaml
# diagnostics (new)
diag: true
diag_gamma_tol: 0.05
# chunk (new)
chunk: false
distill_coef: 0
```

### 4.1 Log 저장 (`common/logger.py`)

현재 `Logger.log`는 wandb가 없으면 train 지표를 저장하지 않고, eval도 `step`과 `episode_reward`만 CSV로 남긴다. `Logger.log`에 다음을 추가한다: `category`가 `train` 또는 `eval`이면 dict 전체를 `self._log_dir / f"metrics_{category}.jsonl"`에 한 줄씩 append한다. Tensor는 float으로 바꾼다. 기존 `eval.csv` 저장은 그대로 둔다.

### 4.2 `delta_q` (`tdmpc2.py`의 `_update`)

`td_targets`를 계산하는 `torch.no_grad()` 블록 안, `self.model.train()` 호출 전에 추가한다. `next_z`는 `[H, B, latent]`, `action`은 `[H, B, A]`이고 `action[t]`는 `obs[t]`에서 실행된 action이다.

```python
if self.cfg.diag:
    zq = next_z[:-1]                 # z_{t+1}, t = 0..H-2
    a_buf = action[1:]               # z_{t+1}에서 실제로 실행된 action
    a_pi, _ = self.model.pi(zq, task)
    q_pi  = math.two_hot_inv(self.model.Q(zq, a_pi,  task, return_type='all'), self.cfg).mean(0)
    q_buf = math.two_hot_inv(self.model.Q(zq, a_buf, task, return_type='all'), self.cfg).mean(0)
    delta_q = (q_pi - q_buf).mean()
    delta_q_rel = delta_q / (q_buf.abs().mean() + 1e-6)
```

`return_type='all'`을 쓰는 이유: `'avg'`와 `'min'`은 호출마다 ensemble에서 2개를 무작위로 뽑으므로 두 호출의 차이에 noise가 섞인다. `delta_q`, `delta_q_rel`, `q_buf.mean()`을 `info`에 넣는다. `horizon=1`이면 `next_z[:-1]`이 비므로 이 항목을 건너뛴다.

### 4.3 Episode 내 집계 (`trainer/online_trainer.py`)

현재는 episode의 마지막 update 지표만 log에 남는다. `pi_grad_norm`, `grad_norm`, `delta_q`, `delta_q_rel`에 대해 episode 안의 평균과 최대를 따로 모아 `*_mean`, `*_max`로 log한다.

### 4.4 Data policy 기준 value 오차 (`verr_data`)

Episode가 끝날 때(`self._tds`를 buffer에 넣기 직전) 계산한다. `self._step > cfg.seed_steps`일 때만.

- $G_t=\sum_{k\ge0}\gamma^k r_{t+k}$를 episode 끝까지 뒤에서부터 계산한다.
- 유효한 $t$: $\gamma^{T-t}\le$ `diag_gamma_tol`인 $t$만 쓴다($\gamma=0.99$, $T=500$이면 $t\le 201$). 잘린 꼬리의 영향을 줄이기 위한 것이다.
- $\hat q_t$: `two_hot_inv(model.Q(encode(obs_t), a_t, return_type='all')).mean(0)`. `a_t`는 실제로 실행된 action.
- Log: `verr_data_signed = mean(q̂ − G)`, `verr_data_rel = mean(q̂ − G) / (mean|G| + 1e-6)`, `verr_data_absrel = mean|q̂ − G| / (mean|G| + 1e-6)`, `G_mean`, `qhat_mean`.

이 값은 "data를 모은 policy 자신의 return"을 기준으로 한 오차다. Simulator reset이 필요 없다.

### 4.5 평가를 두 방식으로 (`TDMPC2.act`, `OnlineTrainer.eval`)

- `act(self, obs, t0=False, eval_mode=False, task=None, use_mpc=None)`로 바꾼다. `use_mpc`가 `None`이면 `self.cfg.mpc`를 따르고, 아니면 그 값을 따른다.
- `eval()`은 모든 변형에서 두 번 돈다: `use_mpc=True`(suffix `_plan`)와 `use_mpc=False`(suffix `_prior`). 각각 `eval_episodes`회.
- 각 방식에 대해 `episode_reward_{plan,prior}`와, 4.4와 같은 방법으로 계산한 `verr_{plan,prior}_signed`, `verr_{plan,prior}_rel`, `verr_{plan,prior}_absrel`, 그리고 $t=0$만의 값 `v0_hat_{plan,prior}`, `G0_{plan,prior}`를 log한다.
- 기존 key `episode_reward`는 학습에 쓰는 방식(`cfg.mpc`)의 값으로 유지한다(`eval.csv` 호환).
- 영상 저장은 끈다(`save_video=false`).

`verr_prior_*`는 TD-M(PC)² Figure 1이 잰 양(prior 단독 실행 기준)에, `verr_plan_*`는 DPMPC(arXiv 2611.37845)가 잰 양(planner 실행 기준)에 대응한다. 두 기준을 같은 학습에서 함께 재는 것이 이 Stage의 목적이다.

### 4.6 실행

```bash
COMMON="task=dog-trot steps=500000 eval_freq=25000 enable_wandb=false save_video=false"
python train.py $COMMON seed=1 exp_name=A_base   mpc=true  chunk=false
python train.py $COMMON seed=1 exp_name=B_noplan mpc=false chunk=false
```

완료 기준:
- `metrics_train.jsonl`, `metrics_eval.jsonl`에 4.2~4.5의 key가 모두 있다.
- A_base의 `episode_reward`가 `diag=false`로 돌린 20k step 결과와 noise 범위에서 같다(진단이 학습을 바꾸지 않았는지 확인).

멈추고 보고할 조건: A_base에서 `episode_reward_prior`가 `episode_reward_plan`과 비슷하거나, `verr_prior_rel`이 0 근처이면 H1이 이 task에서 성립하지 않는 것이다. TD-M(PC)² Figure 1의 Dog-Trot(추정값이 prior 단독 return의 약 3배)과 다른 결과이므로, 측정 구현을 다시 확인한 뒤 그대로 보고한다.

## 5. Stage 2: chunk actor와 chunk model

`chunk=true`일 때만 동작하는 분기를 추가한다. $H$ = `cfg.horizon`, $A$ = `cfg.action_dim`, $L$ = `cfg.latent_dim`. Single-task 전용이다(`chunk=true`이면 `assert not cfg.multitask`).

### 5.1 `common/world_model.py`

- `_pi`: `chunk=true`이면 출력 차원을 `2*H*A`로 만든다.
- `pi_chunk(z, task)`: 기존 `pi`와 같은 계산을 `H*A` 차원에 대해 하고, action과 `info["mean"]`을 `[..., H, A]`로 reshape해서 돌려준다. Entropy 관련 값은 `H*A` 차원 전체에 대해 계산한다.
- `pi(z, task)`: `chunk=true`이면 `pi_chunk`를 호출해 첫 action `[..., 0, :]`과 그에 맞는 `info["mean"]`을 돌려준다. 이렇게 하면 `_td_target`, `_estimate_value`의 terminal, `act`가 수정 없이 첫 action을 쓴다.
- `_dynamics_chunk = layers.mlp(L + H*A + task_dim, 2*[mlp_dim], H*L, act=layers.SimNorm(cfg))`. `SimNorm`은 마지막 차원을 `simnorm_dim`(8)씩 묶어 softmax하므로 `H*L` 평면 출력에 그대로 적용된다.
- `next_chunk(z, a_chunk, task)`: `a_chunk`는 `[N, H, A]`. `[N, H*A]`로 펴서 `z`와 concat하고, 출력을 `[H, N, L]`($z_1..z_H$)로 돌려준다.
- `TDMPC2.__init__`의 `self.optim`에 `_dynamics_chunk` parameter를 추가한다. `chunk=true`이면 `_dynamics`는 쓰지 않는다.

### 5.2 Model 학습 (`_update`)

Latent rollout loop를 한 번의 호출로 바꾼다: `zs[0] = encode(obs[0])`, `zs[1:] = next_chunk(zs[0], action.permute(1,0,2))`. Consistency loss는 step별로 `F.mse_loss(zs[t+1], next_z[t]) * rho**t`로 원래와 같은 가중을 쓴다. Reward와 Q의 예측, loss, TD target은 그대로 둔다(critic은 1-step TD).

### 5.3 Policy 학습 (`update_pi`의 chunk 분기)

시작 state는 원래와 같이 `zs.detach()`의 모든 step(`[H+1, B, L]`)이고 `rho` 가중도 같다. 앞의 두 차원을 펴서 $N=(H+1)B$개의 시작 state로 계산한 뒤 결과를 `[H+1, B, 1]`로 되돌린다:

```python
z0 = zs.reshape(-1, L)                           # [N, L], zs는 이미 detach된 것
a, info = self.model.pi_chunk(z0, task)          # [N, H, A]
z_pred = self.model.next_chunk(z0, a, task)      # [H, N, L]
G, disc, z_k = 0, 1, z0
for k in range(H - 1):                           # k = 0..H-2
    G = G + disc * math.two_hot_inv(self.model.reward(z_k, a[:, k], task), self.cfg)
    z_k = z_pred[k]
    disc = disc * self.discount
G = G + disc * self.model.Q(z_k, a[:, H-1], task, return_type='avg', detach=True)
G = G.view(H + 1, B, 1)                          # info["scaled_entropy"]도 같은 모양으로
```

- 목적함수는 $\sum_{i=0}^{H-2}\gamma^iR(z_i,a_i)+\gamma^{H-1}Q(z_{H-1},a_{H-1})$로 CMPO Eq. 8과 같다. $H=1$이면 원래의 $Q(z_0,a_0)$가 된다.
- `G`를 원래 코드의 `qs` 자리에 넣는다: `self.scale.update(G[0])`, `G = self.scale(G)`, `pi_loss = (-(entropy_coef * info["scaled_entropy"] + G).mean(dim=(1,2)) * rho).mean()`.
- 주의: 이 loss는 `_reward`와 `_dynamics_chunk`의 parameter에도 gradient를 남긴다. `self.pi_optim.step()` 뒤에 `self.pi_optim.zero_grad(set_to_none=True)`와 함께 `self.optim.zero_grad(set_to_none=True)`도 호출해서, 다음 model update에 섞이지 않게 한다. Gradient clipping은 원래대로 `_pi` parameter에만 한다.

### 5.4 Planner (`_plan`, `_estimate_value`의 chunk 분기)

- Policy trajectory: rollout loop 대신 `pi_chunk(z.repeat(num_pi_trajs, 1))`의 결과 `[num_pi_trajs, H, A]`를 `[H, num_pi_trajs, A]`로 바꿔 쓴다.
- `_estimate_value`: `z_pred = next_chunk(z, actions.permute(1,0,2))` 한 번으로 $z_1..z_H$를 얻고, reward는 $(z, a_0),(z_1,a_1),\dots,(z_{H-1},a_{H-1})$에서, terminal은 원래와 같이 $Q(z_H,\texttt{pi}(z_H))$로 계산한다.
- `episodic=true`일 때의 termination 처리는 원래와 같은 순서로 `z_pred[t]`에 적용한다(Phase 2 전에는 쓰이지 않는다).
- MPPI의 나머지(반복 횟수, elite, `_prev_mean` warm start)는 그대로 둔다.

### 5.5 Chunk용 진단

- `chunk_incons` (`_update`, `no_grad`): `mu0 = pi_chunk(encode(obs[0])).mean`, `mu1 = pi_chunk(next_z[0]).mean`일 때 `chunk_incons = (mu0[:, 1] - mu1[:, 0]).abs().mean()`. 비교 기준으로 `first_diff = (mu0[:, 0] - mu1[:, 0]).abs().mean()`도 log한다.
- 위치별 action gradient: `pi_loss`에 대한 `a`의 gradient를 `torch.autograd.grad(pi_loss, a, retain_graph=True)`로 구해 chunk 위치 $k$별 norm의 batch 평균을 `pi_agrad_0..pi_agrad_{H-1}`로 log한다. `compile=true`에서 오류가 나면 이 항목만 끄고 보고한다.
- Step별 consistency loss를 `consistency_0..consistency_{H-1}`로 따로 log한다(A, B에도 추가).

### 5.6 실행

```bash
python train.py $COMMON seed=1 exp_name=C_chunk     mpc=false chunk=true
python train.py $COMMON seed=1 exp_name=D_chunk_mpc mpc=true  chunk=true
```

그다음 `seed=2`로 A~D를 반복한다.

완료 기준:
- `chunk=true horizon=1 mpc=false`의 20k step 결과가 B_noplan의 20k step 결과와 noise 범위에서 같다(구현 확인).
- C, D가 500k step까지 NaN 없이 돈다.

## 6. 실행 순서와 자원 (GPU 1대)

1. A, B (seed 1) → Stage 1 완료 기준 확인 → 중간 보고.
2. C, D (seed 1) → 중간 보고.
3. A~D (seed 2). 변형 사이의 차이가 seed 사이의 차이보다 작으면 seed 3을 추가한다.

총 8회 × 500k step이다. Stage 0에서 잰 `steps_per_second`로 전체 소요 시간을 계산해 본 실행 전에 보고한다. 참고로 CMPO Table 1은 RTX 4090, `torch.compile` 없이 200k step에 TD-MPC2 3.57시간, CMPO 1.74시간을 보고했다(HumanoidBench 기준, 이 실험과 task가 다르다). GPU memory와 CPU core에 여유가 있으면 2~3개를 동시에 돌려도 된다. 단, 속도 비교용 수치는 단독 실행으로 따로 잰다.

## 7. Stage 3 (승인 후): planner 열 전체를 actor에 가르치기

조건: D에서 `delta_q`가 C보다 뚜렷이 크거나 `chunk_incons`가 `first_diff`에 비해 줄지 않을 때 제안한다. 사용자의 승인 없이 시작하지 않는다.

- `_plan`이 최종 `mean`(`[H, A]`)을 함께 돌려주게 하고, `OnlineTrainer.to_td`에 `plan_mean` field를 추가해 buffer에 저장한다. Random action 구간(`seed_steps`)은 NaN으로 채우고 loss에서 mask한다. `Buffer._prepare_batch`의 `select`에 `plan_mean`을 추가한다.
- Policy loss에 `distill_coef * ((mu_chunk(z_t) - plan_mean_t) ** 2).mean()`을 더한다. `z_t`는 batch의 각 step에서 encode한 latent, `mu_chunk`는 `pi_chunk`의 `mean`.
- `distill_coef`는 0.1과 1.0 두 값을 seed 1에서 먼저 본다.

이 조합이 선행 연구에 이미 있는지는 확인되지 않았다.

## 8. Phase 2 (승인 후): HumanoidBench

공식 repo에는 HumanoidBench 환경이 없다(`envs/`에 dmcontrol, maniskill, metaworld, myosuite, mujoco만 있음). `h1hand-run-v0`를 쓰려면 `humanoid-bench` package 설치와 `envs/`에 wrapper 추가가 필요하다. Termination이 있는 task는 `episodic=true`가 필요하다. 설치 전에 사용자에게 묻는다.

## 9. 하지 않는 것

- Critic 구조 변경(chunk critic, multi-step target). 이번 실험의 critic은 모든 변형에서 1-step TD다.
- TD-M(PC)²의 policy constraint, BMPC의 reanalyze 구현.
- `horizon` sweep, hyperparameter tuning.

## 10. 보고 형식

`scripts/analyze.py`를 만들어 `logs/<task>/<seed>/<exp_name>/metrics_*.jsonl`을 읽고 다음을 만든다. 결과는 `report/` 아래에 둔다.

1. 표: 변형별 500k step의 `episode_reward_plan`, `episode_reward_prior`, `delta_q_rel_mean`, `verr_plan_rel`, `verr_prior_rel`, `verr_data_rel`, `pi_grad_norm_max / pi_grad_norm_mean`(마지막 100 episode), 초당 step 수. Seed별 값과 평균.
2. 그림(x축은 agent step, 변형별 선, seed 평균과 범위): return 두 종류, `delta_q_rel`, `verr_*_rel`, `pi_grad_norm_mean`과 `_max`, `chunk_incons`와 `first_diff`, `pi_agrad_k`, `consistency_k`.
3. `report/report.md`: 가설 H1~H5 각각에 대해 지지, 반대, 판단 불가 중 하나와 근거 수치. 구현 중 이 지시서와 다르게 한 부분과 이유. 실패했거나 건너뛴 항목.

Seed가 2개이므로 차이의 유의성을 주장하지 말고, seed 사이의 범위와 함께 수치만 적는다.

## 11. 참고 문헌

- TD-MPC2 코드: https://github.com/nicklashansen/tdmpc2
- TD-M(PC)²: https://arxiv.org/abs/2502.03550
- CMPO: https://arxiv.org/abs/2610.14564
- DPMPC: https://arxiv.org/abs/2611.37845

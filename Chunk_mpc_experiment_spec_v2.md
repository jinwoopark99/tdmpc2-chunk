# 실험 지시서 v2: A와 D의 비교 (prior가 과대추정된 Q를 쫓는가)

작성: 2026-12-04. Coding agent용 지시서다. `EXPERIMENT_SPEC.md`(v1)의 Stage 1, 2 구현이 branch `chunk-diag`에 이미 들어 있다고 가정한다. v1의 "실행 환경"과 "작업 규칙"은 그대로 유효하다. 실험의 범위와 우선순위는 이 문서가 v1을 대체한다.

## 1. 가설과 이번 실험의 범위

가설: prior가 과대추정된 $Q$를 쫓아가지 못하게 하면 성능이 오른다.

이번에는 두 변형만 비교한다.

| 이름 | `mpc` | `chunk` | Prior의 학습 |
|---|---|---|---|
| A_base | true | false | $Q(z_0,a_0)$를 직접 최대화 (TD-MPC2 원본) |
| D_chunk_mpc | true | true | $H$-step 목적함수 $\sum_{i\le H-2}\gamma^iR(z_i,a_i)+\gamma^{H-1}Q(z_{H-1},a_{H-1})$를 최대화 |

B_noplan, C_chunk는 이번에 돌리지 않는다. `horizon=3`, task는 `dog-trot`, 나머지 hyperparameter는 `config.yaml` 기본값이다.

해석의 한계(보고서에 반드시 적는다): A와 D는 "Q를 쫓는 경로" 말고도 world model의 형태와 actor의 lookahead가 다르다. 그래서 D가 더 좋아도 원인이 그 경로의 차단이라고 단정할 수 없다. 원인을 분리하는 실험은 6절(승인 후)이다.

## 2. 지금까지의 관찰 (20k step, seed 1, 눈대중)

- A: `verr_plan_signed`가 41까지 상승(실제 return은 1 미만), `delta_q_rel_mean` 1~4%.
- D: `verr_plan_signed` 약 3, `delta_q_rel_mean` 0.5% 미만.
- D의 `pi_grad_norm_mean`은 A의 약 5배이고 증가 중. 최대값은 평균의 약 4배.
- D의 `chunk_incons`는 0.7~0.85로 `first_diff`(0.07~0.1)의 약 8~10배. Chunk의 둘째 action이 다음 step의 첫 action과 거의 무관하다.
- D의 `consistency_1`, `consistency_2`가 A보다 높다.
- 두 변형 모두 return은 아직 5~12 수준이라 성능 비교는 불가.

마지막 두 항목은 실제 현상일 수도, chunk 구현의 순서 문제일 수도 있다. 3절에서 먼저 가린다.

## 3. Stage A: 본 실행 전 점검과 추가 기록

### 3.1 Chunk model의 인과 점검 (`chunk=true` 전용, 필수)

실제 dynamics에서는 $z_j$가 $a_0..a_{j-1}$에만 의존한다. Chunk model의 출력이 이 구조를 따르는지 확인한다.

- `TDMPC2`에 `chunk_causality(obs, action, task=None)`를 추가한다(`no_grad`, model은 eval mode). `obs`, `action`은 `buffer.sample()`이 주는 한 batch다.
- 기준: `z_ref = next_chunk(encode(obs[0]), action.permute(1,0,2))` → `[H, B, L]`.
- 각 위치 $k=0..H-1$에 대해: `action`의 $k$번째 step만 batch 안에서 무작위로 섞은 것(`action[k] = action[k][perm]`)으로 다시 예측해 `z_k`를 얻고, `sens[j][k] = (z_k[j] - z_ref[j]).pow(2).mean()`을 $j=0..H-1$에 대해 계산한다($j$는 출력 step, `z_ref[j]`는 $z_{j+1}$).
- `OnlineTrainer.eval`에서 평가 때마다 한 번 호출해 `sens_{j}_{k}`(9개)를 eval 지표로 log한다.

기대: $k>j$인 칸(`sens_0_1`, `sens_0_2`, `sens_1_2`)이 같은 행의 $k\le j$ 칸보다 뚜렷이 작다. 학습 초반에는 차이가 작을 수 있으므로 20k step 시점의 값으로 판단한다.

멈추고 보고할 조건: 20k step에서 `sens_0_0`이 `sens_0_1`, `sens_0_2`보다 크지 않으면 action의 시간 순서가 학습과 사용 사이에 어긋났을 가능성이 높다. `next_chunk`의 reshape, `_update`의 `action.permute`, `pi_chunk`의 reshape, `_plan`의 `pi_actions` 순서를 대조하고 결과를 보고한다. 고친 경우 무엇을 고쳤는지 적는다.

### 3.2 Chunk 위치별 기록 (`chunk=true` 전용)

v1의 `chunk_incons`를 계산하는 곳(`_update`, `no_grad`)에 추가한다. `mu0`, `mu1`은 거기서 이미 구한 `[B, H, A]` 평균이다.

- `mu_abs_k = mu0[:, k].abs().mean()`, $k=0..H-1$. 뒷부분만 1 근처로 몰리는지 본다.
- `slot_diff_k = (mu0[:, k] - mu1[:, k]).abs().mean()`, $k=1..H-1$. 같은 위치끼리는 매끄러운지 본다(`first_diff`가 $k=0$에 해당).

### 3.3 Prior와 실행 action의 거리 (A, D 공통)

v1의 `delta_q`를 계산하는 블록에 추가한다. `zq`, `a_buf`는 그 블록의 변수다. 그 블록에 이미 있는 `self.model.pi(zq, task)` 호출의 두 번째 반환값을 받아서 쓴다(호출을 새로 추가하지 않는다).

```python
a_pi, pi_info = self.model.pi(zq, task)          # 기존 줄에서 info를 받도록 수정
act_dist = (pi_info["mean"] - a_buf).abs().mean()
```

`act_dist`를 `info`에 넣고 episode 내 평균(`act_dist_mean`)도 log한다. "분포가 얼마나 어긋났나"(`act_dist`)와 "Q 오차를 얼마나 쫓나"(`delta_q_rel`) 중 어느 쪽이 return과 같이 움직이는지 보기 위한 것이다.

### 3.4 Run 이름

`common/logger.py`의 `wandb.init`에서 run 이름을 `f"{cfg.exp_name}_s{cfg.seed}"`로 바꾼다. 지금은 seed만 나와서 변형이 구분되지 않는다. wandb project와 entity는 현재 설정을 그대로 쓴다.

### 3.5 점검 실행

```bash
COMMON="task=dog-trot eval_freq=10000 save_video=false"
python train.py $COMMON steps=20000 seed=1 exp_name=D_check mpc=true chunk=true
```

완료 기준: 3.1~3.3의 key가 `metrics_*.jsonl`과 wandb에 있고, 3.1의 기대가 성립하거나 멈춤 조건에 따라 보고했다. 여기서 사용자에게 `sens` 9개 값, `mu_abs_k`, `slot_diff_k`, `chunk_incons`, `first_diff`를 보고하고 승인을 받은 뒤 Stage B로 간다.

## 4. Stage B: 본 실행

```bash
COMMON="task=dog-trot steps=500000 eval_freq=25000 save_video=false"
python train.py $COMMON seed=1 exp_name=A_base      mpc=true chunk=false
python train.py $COMMON seed=1 exp_name=D_chunk_mpc mpc=true chunk=true
```

- 순서: seed 1의 A와 D → 중간 보고 → seed 2, 3.
- 예상 시간(20k 실행에서 잰 속도 기준): A는 초당 약 28.5 step으로 약 5시간, D는 초당 약 37 step으로 약 4시간. 6회 합쳐 약 26시간이다. GPU memory와 CPU에 여유가 있으면 2개를 동시에 돌려도 된다. 동시에 돌렸는지 보고서에 적는다.
- 한 seed 안에서 A와 D는 같은 `compile` 설정을 쓴다.
- 중간에 NaN이 나오거나 run이 죽으면 그 run만 다시 돌리고 사실을 적는다. 결과가 마음에 들지 않는다는 이유로 다시 돌리지 않는다.

## 5. 판정 기준 (실행 전에 고정)

Checkpoint는 50k, 100k, 200k, 300k, 500k step이다. 값은 각 checkpoint에서 가장 가까운 평가 시점의 것이다.

확인할 것 세 가지:

- P1 (경로): D의 `delta_q_rel_mean`이 A보다 낮다.
- P2 (과대추정): D의 `verr_plan_rel`이 A보다 낮다. 부호도 함께 본다(양수면 planner의 실제 return보다 높게 추정).
- P3 (성능): D의 `episode_reward_plan`이 A보다 높다.

판정:

| 결과 | 판정 |
|---|---|
| P1, P2가 모든 seed와 100k 이후 모든 checkpoint에서 성립하고, P3가 100k~300k 중 하나 이상의 checkpoint에서 seed 범위가 겹치지 않게 성립 | 가설과 일치 (원인 단정은 금지, 6절 필요) |
| P1, P2는 성립하지만 P3가 성립하지 않음 | 과대추정은 줄었지만 이 task에서는 성능의 병목이 아님 |
| P2가 성립하지 않음 | D가 과대추정을 줄인다는 전제부터 틀림 |
| A가 D보다 뚜렷이 높음 | 가설과 반대 |

함께 보고할 것:

- A의 `verr_plan_signed`가 학습 중 스스로 내려오는지, 내려온다면 몇 step에서인지, 그 시점과 A의 return이 오르기 시작하는 시점의 관계.
- `act_dist`와 `delta_q_rel` 중 어느 쪽이 변형 간 return 차이와 같은 방향으로 움직이는지.
- D의 `pi_grad_norm_mean`, `pi_grad_norm_max`가 어디서 멈추는지. 최대값이 평균의 20배를 넘는 episode의 비율.
- D의 `chunk_incons`가 `first_diff`의 2배 아래로 내려오는 step. 끝까지 안 내려오면 그렇게 적는다.
- D의 `consistency_k`가 A보다 높은 상태가 유지되는지.

Seed가 3개이므로 유의성을 주장하지 말고 seed별 값과 범위를 적는다.

## 6. Stage C (승인 후): 원인을 분리하는 실험

사용자의 승인 없이 시작하지 않는다. Stage B의 결과에 따라 고른다.

### 6.1 A_tie: A에서 "Q를 쫓는 경로"만 막기

A의 prior에 "실행된 action 근처에 머물라"는 항 하나만 더한다. World model, planner, actor의 구조는 A 그대로다.

- `config.yaml`에 `tie_coef: 0` 추가.
- `update_pi`에 `action`(`[H, B, A]`)을 넘긴다. `zs[t]`($t<H$)에서 실행된 action이 `action[t]`다.
- `chunk=false`이고 `tie_coef>0`이면 `pi_loss`에 `tie_coef * (info["mean"][:-1] - action).pow(2).mean()`을 더한다.
- `tie_coef`는 0.1과 1.0을 seed 1에서 먼저 본다.

A_tie가 A보다 P2, P3에서 나아지면 가설을 직접 지지한다. 이 항은 TD-M(PC)²의 policy constraint를 단순화한 것이므로, 결과는 그 논문의 재현으로 읽는다.

### 6.2 E_distill: D의 chunk를 planner의 열에 묶기

조건: Stage B에서 D의 `chunk_incons`가 끝까지 `first_diff`의 2배 위에 머문 경우. 구현은 v1의 7절(Stage 3)을 따른다.

## 7. 보고 형식

`scripts/analyze.py`를 고쳐(없으면 만들어) `report/` 아래에 다음을 만든다.

1. 표: checkpoint × 변형 × seed로 `episode_reward_plan`, `episode_reward_prior`, `verr_plan_signed`, `verr_plan_rel`, `verr_prior_rel`, `delta_q_rel_mean`, `act_dist_mean`. 변형별 평균과 최소·최대.
2. 그림(x축 agent step, 변형별 선, seed 평균과 범위): 위 지표 전부, `pi_grad_norm_mean`과 `_max`, `chunk_incons`·`first_diff`·`slot_diff_k`, `mu_abs_k`, `consistency_k`, `sens_j_k`.
3. `report/report_v2.md`: 5절의 판정과 근거 수치, 1절의 해석의 한계, 구현 중 이 지시서와 다르게 한 부분, 실패하거나 다시 돌린 run.

## 8. 하지 않는 것

- B_noplan, C_chunk 실행.
- Critic 구조 변경, `horizon` 변경, hyperparameter tuning.
- 다른 task. HumanoidBench는 v1 8절대로 승인 후에만.

# tdmpc2-chunk

Chunk actor와 MPPI의 불일치를 진단하는 실험용 repo. 실험 내용은 `EXPERIMENT_SPEC.md`에 있다.

## 구성

- `tdmpc2/`: TD-MPC2 공식 코드를 commit `332f19e4aba4bffe2dc736f45ea7f7bdc585903a`(2026-10-20)에서 그대로 복사한 것. 출처와 license는 `NOTICE.md`, `LICENSE-TDMPC2` 참고.
- `docker/`: image를 만드는 파일(`Dockerfile`, `environment.yaml`, `nvidia_icd.json`, `build.sh`).
- `run_container.sh`: container 실행.
- `EXPERIMENT_SPEC.md`: coding agent에게 주는 실험 지시서.

## 시작

이 폴더가 `~/JW_personal/tdmpc2-chunk`에 있다고 가정한다.

```bash
# 1. git repo 만들기
cd ~/JW_personal/tdmpc2-chunk
git init -b main
git add .
git commit -m "Initial commit: TD-MPC2 332f19e + docker setup"

# 2. image build (처음 한 번)
bash docker/build.sh

# 3. container 실행 후 접속
bash run_container.sh
docker exec -it tdmpc2_chunk bash

# 4. container 안에서 확인
cd /workspace/JW_personal/tdmpc2-chunk/tdmpc2
python -c "import torch, torchrl, tensordict, dm_control, mujoco; print(torch.cuda.is_available())"
python train.py task=dog-trot steps=20000 seed=1 exp_name=smoke \
    enable_wandb=false save_video=false compile=false eval_freq=10000
```

Smoke test가 끝나면 `tdmpc2/logs/dog-trot/1/smoke/eval.csv`가 생긴다.

## Container 다루기

```bash
docker stop tdmpc2_chunk      # 정지
docker start tdmpc2_chunk     # 다시 시작
docker rm -f tdmpc2_chunk     # 삭제 (image를 다시 build했을 때)
```

#!/usr/bin/env bash
# 기존 deeplearning_project.sh와 같은 옵션. 바뀐 것은 container 이름과 image 이름뿐.
# host의 home 전체가 container의 /workspace로 붙는다.
docker run -itd \
    --name="tdmpc2_chunk" \
    --gpus all \
    --runtime=nvidia \
    --network=host \
    --privileged \
    --cap-add=SYS_PTRACE \
    --security-opt seccomp=unconfined \
    -e DISPLAY=$DISPLAY \
    -e NVIDIA_DRIVER_CAPABILITIES=all \
    --volume="/tmp/.X11-unix:/tmp/.X11-unix:rw" \
    -v /home/$(whoami):/workspace \
    -v /dev:/dev \
    -w /workspace \
    jinwoo/tdmpc2-chunk:1.0 \
    bash

#!/usr/bin/env bash
# Image build. host의 UID/GID를 넘겨서 container 안의 유저가 mount한 파일을 그대로 읽고 쓰게 한다.
set -e
cd "$(dirname "$0")"
docker build . -t jinwoo/tdmpc2-chunk:1.0 \
    --build-arg USER=jinwoo \
    --build-arg UID=$(id -u) \
    --build-arg GID=$(id -g)

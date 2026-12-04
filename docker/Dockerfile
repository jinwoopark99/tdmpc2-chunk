##########################################################
# TD-MPC2 실험용 Docker image (chunk actor / MPPI 실험)
# TD-MPC2 공식 Dockerfile(Nicklas Hansen, MIT)을 바탕으로 함
# https://github.com/nicklashansen/tdmpc2
# --------------------------------------------------------
# Build: repo 최상위에서  bash docker/build.sh
# Run:   repo 최상위에서  bash run_container.sh
##########################################################

# base image (environment.yaml의 torch==2.7.1과 맞춘 버전)
FROM pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime
ENV DEBIAN_FRONTEND=noninteractive

# system packages
RUN apt-get -y update && \
    apt-get install -y --no-install-recommends build-essential git nano rsync vim tree curl wget sudo \
    swig ffmpeg unzip htop tmux xvfb ca-certificates bash-completion libjpeg-dev libpng-dev \
    libssl-dev libcurl4-openssl-dev libopenmpi-dev zlib1g-dev qtbase5-dev qtdeclarative5-dev \
    libglib2.0-0 libglu1-mesa-dev libgl1-mesa-dev libvulkan1 libgl1-mesa-glx libosmesa6 \
    libosmesa6-dev libglew-dev mesa-utils && \
    apt-get clean && \
    apt-get autoremove -y && \
    rm -rf /var/lib/apt/lists/* && \
    mkdir /root/.ssh

# python packages (DMControl까지 포함. metaworld, maniskill, myosuite는 미포함)
COPY nvidia_icd.json /usr/share/vulkan/icd.d/nvidia_icd.json
COPY environment.yaml /root
RUN conda update conda && \
    conda env update -n base -f /root/environment.yaml && \
    rm /root/environment.yaml && \
    conda clean -ya && \
    pip cache purge && \
    conda init
SHELL ["/bin/bash", "-c"]

# 유저 설정: host와 같은 UID/GID로 만들어야 mount한 파일의 권한이 맞음
ARG USER=jinwoo
ARG UID=1000
ARG GID=1000

# 1. 그룹 생성 (같은 GID의 그룹이 이미 있으면 그대로 사용)
# 2. 유저 생성
# 3. 비밀번호 없는 sudo 권한 부여
RUN (getent group $GID > /dev/null || groupadd -g $GID $USER) && \
    useradd -m -u $UID -g $GID -s /bin/bash $USER && \
    echo "$USER ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/$USER && \
    chmod 0440 /etc/sudoers.d/$USER

# 기본 유저 전환
USER $USER
WORKDIR /home/$USER

RUN echo "Successfully built TD-MPC2 experiment image!"

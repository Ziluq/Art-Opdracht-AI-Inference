@echo off
rem Build the AMD image (Linux and WSL) and push it to Docker Hub. Log in first: docker login
set IMAGE=jsimons/image-infrence-server:amd
docker build -t %IMAGE% ^
  --build-arg BASE_IMAGE=rocm/pytorch:rocm7.2_ubuntu24.04_py3.12_pytorch_release_2.10.0 ^
  --build-arg TORCH_INDEX= ^
  --build-arg ROCDXG_VERSION=1.2.2 ^
  . || exit /b 1
docker push %IMAGE% || exit /b 1

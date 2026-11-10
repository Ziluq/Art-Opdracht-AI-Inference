@echo off
rem Build the NVIDIA image and push it to Docker Hub. Log in first: docker login
set IMAGE=jsimons/image-infrence-server:nvidia
docker build -t %IMAGE% . || exit /b 1
docker push %IMAGE% || exit /b 1

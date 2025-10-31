#!/bin/bash

### 将本次作业计费到导师课题组，tutor_project 改为导师创建的课题组名
SBATCH --comment=gsai_tai

### 给您这个作业起个名字，方便识别不同的作业
SBATCH --job-name=ProtoTS

### 指定该作业需要多少个节点
### 注意！没有使用多机并行（MPI/NCCL 等），下面参数写 1！不要多写，多写了也不会加速程序！
SBATCH --nodes=1

### 指定该作业需要多少个 CPU 核心
### 注意！一般根据队列的 CPU 核心数填写，比如 cpu 队列 64 核，这里申请 64 核，并在您的程序中尽量使用多线程充分利用 64 核资源！
SBATCH --ntasks=4

### 指定该作业在哪个队列上执行
SBATCH --partition=cpu

### 以上参数用来申请所需资源
### 以下命令将在计算节点执行

### 本例使用 Anaconda 中的 Python，先将 Python 添加到环境变量配置好环境变量
### 根据具体情况和需要配置 PATH
export PATH=/opt/app/anaconda3/bin:$PATH
### 激活一个 Anaconda 环境 tf22
source activate ProtoTS

### 执行您的作业
python dataset/operator.py
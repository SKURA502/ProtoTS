# ProtoTS: Learning Hierarchical Prototypes for Explainable Time Series Forecasting

This repository contains the official implementation and data for our paper "ProtoTS: Learning Hierarchical Prototypes for Explainable Time Series Forecasting".

## Overview
ProtoTS, a novel interpretable forecasting framework that achieves both high accuracy and transparent decision-making through modeling prototypical temporal patterns.

![](./figs/overview.jpg)

## Installation
```
pip install -r requirements.txt
```

## Usage
### 1️⃣ Pretrain the Embedding Module
You could first pretrain the embedding network:
```
bash scripts/embedding_learning.sh
```
### 2️⃣ Learn Hierarchical Prototypes
Training the hierarchical protoypes, run:
```
bash scripts/prototypes_learning.sh
```
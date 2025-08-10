#!/bin/bash

../venv/bin/python main.py \
  --data-A 'data/domainnet/domainnet/clipart' \
  --data-B 'data/domainnet/domainnet/sketch' \
  --exp-dir 'experiments/sample' \
  -a CLIP_ViT-B/32 \
  --workers 16 \
  --batch-size 64 \
  --lr 0.0002 \
  --epochs 5 \
  --seed 69 \
  --ckpt-save 9999 \
  --low-dim 128 \
  --temperature 0.2 \
  --mlp --aug-plus --cos \
  --prec-nums '50,100,200' \
  --instcon-weight 0.5 \
  --cwcon-weight 2.0 \
  --pseudo-weight 1.0 \
  --cd-cwcon-weight 1.0 \
  --freezexln --prompt \
  --n-prompts 10 \
  --prompt-dim 768 \
  --refinelabel \
  --refine-w1 10000.0 \
  --refine-w2 20.0 \
  --refine-steps 1000 \
  --mappingfn \


#!/bin/bash

# Launch FAST baseline experiment
python scripts/train.py fast_replicated \
  --data.data-mix=robot_and_human_no_scale \
  --exp-name=robot_human_mask_2048_no_scale \
  --data.random-frame-prob=0 \
  --fsdp-devices=32 \
  --batch-size=2048 \
  --data.rlds-data-dir=gs://v6_east1d/OXE \
  --checkpoint_base_dir=gs://v6_east1d/checkpoints \
  --assets_base_dir=gs://v6_east1d/assets

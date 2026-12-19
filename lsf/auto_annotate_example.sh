#!/bin/bash
# Example: submit lsf/auto_annotate.lsf for RO, LY10RB and LR06 with the 8-bird CosFace checkpoint.
# Run from the repo root:  bash lsf/auto_annotate_example.sh
# Each job trains the bird's head from its annotations (saved in <run-dir>/heads/<bird>), then labels the dates.
# Once a head exists, drop ANNOTATIONS to just label more days with it.
set -e
mkdir -p logs/lsf
export DATA_DIR=/home/labs/yardenc/vak/data
export CHECKPOINT=logs/cosface/cosface_8birds_proj_from_mae_patch_2026_12_10_2026_12_10_15_21_39/best_CosFace_state_custom_2026_12_10_15_21_39.pt

BIRD=RO     DATES="2026-11-28:2026-12-07" \
  ANNOTATIONS="$DATA_DIR/RO/RO_annotation_RO_nadave_haya_merged_07122026.json" \
  bsub -env "all" -J auto_annotate_RO < lsf/auto_annotate.lsf
BIRD=LY10RB DATES="2026-12-01:2026-12-07" \
  ANNOTATIONS="$DATA_DIR/LY10RB/LY10RB_annotation_manual_annotation_merged_0712.json" \
  bsub -env "all" -J auto_annotate_LY10RB < lsf/auto_annotate.lsf
BIRD=LR06   DATES="2026-12-01:2026-12-07" \
  ANNOTATIONS="$DATA_DIR/LR06/LR06_annotation_LR06_Ofek_oct26.json" \
  bsub -env "all" -J auto_annotate_LR06 < lsf/auto_annotate.lsf

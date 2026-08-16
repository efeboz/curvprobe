Operating-point calibration for E1 (mod97_add -> mod97_mul), 2026-08-15.

Uniform LoRA at several ranks and learning rates, measured against a
full-fine-tuning ceiling of 1.0000 (6000 steps) and a chance rate of 0.0103.
These runs are what set `--rank 64 --ft-lr 1e-3 --steps 6000` for the grid;
they are kept separate so they do not mix into the grid's own results.

  ft-lr 3e-3 (old default), 6000 steps:  r4 0.0471   r16 0.0396   r64 0.0356
  ft-lr 1e-3,               6000 steps:            r16 0.1184   r64 0.7563
  ft-lr 1e-2 / 3e-4,        6000 steps:            r16 0.0298 / 0.0417
  ft-lr 1e-3,              20000 steps:                         r64 1.0000
  full fine-tune,           6000 steps: 1.0000 (from scratch: 0.4487)

See report_2.md section 2.

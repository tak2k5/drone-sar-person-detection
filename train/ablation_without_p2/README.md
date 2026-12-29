# YOLO26l trained without the P2 head (run `Lnop2`)

The step from the ready-made YOLO26l to B-V1 changes two things at once: the training, and the stride-4 (P2) head. This run
repeats the recipe of B-V1 (20 epochs from COCO weights, seed 0) and leaves out only the P2 head, so the two effects can be
told apart. It explains the result and changes no version. Report: Section VI.2, Table 21.

AP50 on the NOMAD test, 95% interval from 2,000 bootstrap draws over the 20 test actors:

| Distance | YOLO26l, ready-made | Trained, no P2 | B-V1 (with P2) | Effect of the training | Effect of the P2 head |
|---|---|---|---|---|---|
| **10–50 m** | 40.9 | **53.1** | 52.5 | +12.2 [3.7, 20.5] | −0.6 [−3.0, 1.7] |
| 10 m | 60.3 | 71.0 | 73.2 | +10.8 [5.5, 16.4] | +2.2 [−1.2, 6.2] |
| 30 m | 42.1 | 54.7 | 54.8 | +12.6 [0.6, 23.8] | +0.1 [−3.7, 3.6] |
| 50 m | 18.6 | 33.3 | 28.4 | +14.6 [0.8, 26.4] | −4.9 [−10.4, 1.1] |
| 70–90 m | 3.6 | 17.8 | 15.9 | +14.2 [3.0, 28.1] | −1.9 [−5.4, 3.0] |

How to read it (rule written in the notebook before the run): the training clearly helps. Every interval of the P2 head
contains zero, so its effect is unclear; the run shows neither a benefit nor a harm. One run each, and two runs of the same
recipe can differ by 1 to 2 points.

| File | Content |
|---|---|
| `85_train_yolo26l_khong_P2.ipynb` | training and test of the run (Kaggle, 2 × T4) |
| `cham85.py`, `cham83.py` | scoring by distance and visibility with the bootstrap, from saved prediction files (CPU) |
| `results/85_scores.json` | all scores and intervals |
| `results/85_results.csv`, `85_train_config.json` | training log per epoch and settings |

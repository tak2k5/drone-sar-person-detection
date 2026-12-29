# Results of notebook 89 (demo app, ready-made YOLO26l against B-V3)

Output of `../89_demo_bon_buoc.ipynb` on Kaggle, 2 × T4, 28/12/2026: every box and every time measured, no image. A frame
counts as correct when a box with score ≥ 0.25 overlaps the hand-made box with IoU ≥ 0.5.

| Clip | File | Frames | YOLO26l, ready-made | B-V3 |
|---|---|---|---|---|
| NOMAD test, 30 m, person behind a stack of tyres | `lop_xe.json` | 85 | 16 | 75 |
| NOMAD test, 30 m, person behind boats | `thuyen.json` | 85 | 19 | 68 |
| SARD, person under bushes | `bui_cay.json` | 24 | 7 | 23 |
| SARD, two people in tall grass (both found) | `co_cao.json` | 24 | 15 | 22 |

The two NOMAD clips were chosen because the difference is easy to see, so they illustrate the result and do not measure it.
The measured results are the test scores in the main README. This table is Table 28 of the report.

`mai_nha.json` and `truc_tiep_*.json`: a NOMAD video at 10 m played at its real speed to simulate a live drone. The app always
takes the newest frame and skips the older ones. The time to send the video from the drone is not included.

| Model | Frames processed per second | Mean delay |
|---|---|---|
| YOLO26l, ready-made, one T4 | 6.1 | 0.18 s |
| B-V3 (four models), one T4 | 1.1 | 0.97 s |
| B-V3 (four models), two T4 | 1.4 | 0.78 s |

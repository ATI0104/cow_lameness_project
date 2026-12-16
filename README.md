# DLC keypoints for cow_lameness_dataset

One file per clip: `{split}/{label}/{clip}.npy`, float32 array (frames, 18, 3) = x, y, confidence.
x, y are pixels of the clip video (same frame numbering as `<clip>.csv`, 0-based). Confidence is the
heatmap peak (0-1); points below ~0.3 are unreliable (often hidden legs).

Model: DeepLabCut 3 SuperAnimal-Quadruped HRNet-w32 fine-tuned on our 18-point skeleton with strong
augmentation (`pose_data/dlc_superanimal_ft_aug`, snapshot-best-140.pt), run top-down on the dataset boxes
(`<clip>.csv`). Held-out test (30 frames, 13 cows): PCK@0.1 92.1 %, median error 0.024 x sqrt(box area).
Left/right = the cow's own sides. Made by `Cow Detection/pose_dlc_dataset.py`.

Keypoints (index: name):
0: nose
1: eye
2: head
3: neck
4: back_front
5: back_mid
6: back_rear
7: tail
8: elbow
9: front_left_knee
10: front_left_hoof
11: front_right_knee
12: front_right_hoof
13: rear_right_knee
14: rear_right_hoof
15: rear_thigh
16: rear_left_knee
17: rear_left_hoof

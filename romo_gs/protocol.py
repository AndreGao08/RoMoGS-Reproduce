"""Deblur-NeRF physical frame indices, shared by capture, mapping, and scoring."""

TEST_IDS = (0, 8, 16, 24, 32)
TRAIN_IDS = tuple(i for i in range(34) if i not in TEST_IDS)

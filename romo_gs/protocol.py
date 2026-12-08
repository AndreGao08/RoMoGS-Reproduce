"""Deblur-NeRF physical frame indices, shared by capture, mapping, and scoring."""

FRAME_COUNT = 34
TEST_IDS = (0, 8, 16, 24, 32)
TRAIN_IDS = tuple(i for i in range(FRAME_COUNT) if i not in TEST_IDS)

# Minimum wall interval (ms) and calibrated monocular bootstrap for each capture.
SCENES = {
    "blurcozy2room": (500, False),
    "blurfactory": (1000, True),
    "blurpool": (500, True),
    "blurtanabata": (1000, True),
    "blurwine": (500, True),
}

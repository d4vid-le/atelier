"""Global configuration for the ATELIER prototype (v0)."""

from __future__ import annotations

# ---------------------------------------------------------------------------
# The exhibition: six visual conventions applied to the same 5,000 garments.
# Period 0 is the Academy (where the Eye and base Renderer are trained).
# Periods 1-5 arrive as a continuous stream, one room after another.
# ---------------------------------------------------------------------------

PERIODS = [
    {"id": 0, "key": "academy", "name": "The Academy", "note": "upright, clean, studied once"},
    {"id": 1, "key": "mannerism", "name": "Mannerism", "note": "tilted +28 degrees"},
    {"id": 2, "key": "counter", "name": "Counter-Mannerism", "note": "tilted -28 degrees"},
    {"id": 3, "key": "closeup", "name": "The Close-Up", "note": "cropped to the centre, 1.75x"},
    {"id": 4, "key": "mosaic", "name": "The Mosaic", "note": "coarsened to 4x4 tiles"},
    {"id": 5, "key": "negative", "name": "The Negative", "note": "tones inverted"},
]
STREAM_PERIODS = [1, 2, 3, 4, 5]
NUM_PERIODS = len(PERIODS)

# ---------------------------------------------------------------------------
# Data budget
# ---------------------------------------------------------------------------
STREAM_N = 5000          # garments that recur, in every convention
TEST_PER_CLASS = 50      # 10 classes -> 500 held-out plates per period
ACADEMY_N = 30000        # plates studied once in the Academy

# ---------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------
LATENT_DIM = 96
ACADEMY_EPOCHS = 5
ACADEMY_LR = 1e-3
ACADEMY_BATCH = 128

STREAM_EPOCHS = 8        # epochs spent with each new room
STREAM_LR = 1e-3
STREAM_BATCH = 128

# The Salon: a nightly re-study of archived plates, chosen by current error.
SALON_LR = 1e-3
SALON_EPOCHS = 1
SALON_PER_PERIOD = 400   # plates pulled per period per in-stream Salon
SALON_BATCH = 128

# The recovery experiment: starting from the fully-forgotten (naive) state.
RECOVERY_PASSES = 6
RECOVERY_PER_PERIOD = 300   # 300 x 6 periods = 1,800 plates per pass
RANDOM_SELECTOR_SEED = 4242

SAMPLE_CLASS = 7         # a sneaker, shown in every convention for the triptych

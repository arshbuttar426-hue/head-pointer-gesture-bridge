from __future__ import annotations

import math

# Geometry priors derived from open facial-landmark datasets:
#   WFLW 98-point (CC BY-NC 4.0) — test + largepose + illumination + occlusion + blur
#   COCO-WholeBody v1.0 (CC BY 4.0-style annotations) — val face keypoints
# Reports: docs/datasets/wflw_report.md, docs/datasets/coco_wholebody_report.md.
# Generous margins keep wide head poses working while rejecting impossible landmarks.
NOSE_BOX_MIN_X = 0.05
NOSE_BOX_MAX_X = 0.95
NOSE_BOX_MIN_Y = 0.15
NOSE_BOX_MAX_Y = 0.85

# WFLW eye aspect ratio: closed p5 ~0.002, open median ~0.34 (COCO median ~0.25).
EYE_OPEN_MEDIAN = 0.30
# WFLW neutral mouth ratio median ~0.37-0.39; expression median ~0.78.
MOUTH_NEUTRAL_MEDIAN = 0.37

# Max plausible nose displacement between two adjacent frames, as a multiple of
# face width. WFLW/COCO face diagonals span ~14-260 px across subjects/distance.
FACE_WIDTH_JUMP_FACTOR = 2.0


def nose_in_face_box(nose_x: float, nose_y: float) -> bool:
    """Reject grossly impossible nose tips before they reach the cursor."""
    if not (math.isfinite(nose_x) and math.isfinite(nose_y)):
        return False
    return (
        NOSE_BOX_MIN_X <= nose_x <= NOSE_BOX_MAX_X
        and NOSE_BOX_MIN_Y <= nose_y <= NOSE_BOX_MAX_Y
    )


def nose_jump_limit(face_width_norm: float, min_jump: float) -> float:
    """Scale the jump guard by apparent face size (distance from camera)."""
    width = max(0.0, float(face_width_norm)) if math.isfinite(face_width_norm) else 0.0
    return max(float(min_jump), FACE_WIDTH_JUMP_FACTOR * width)

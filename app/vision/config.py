"""
Single source of truth for `app/vision` (IR-only 1024x1024 YOLO + Motion + Identifier).

Imported by dataset export, training, inference, and evaluation so channel encoding, class IDs,
and temporal lag math can never silently drift between training and runtime.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.datagen.config import CLASS_IDS

# Reserved 4-slot class map aligned with `app/datagen/config.py:CLASS_IDS` (0=quad, 3=bird active
# now; slots 1=large_uav and 2=decoy reserved so future classes drop in with zero relabeling).
VISION_CLASS_NAMES: dict[int, str] = {
    CLASS_IDS["quad"]: "quad",
    CLASS_IDS["fixed_wing"]: "large_uav",
    CLASS_IDS["decoy"]: "decoy",
    CLASS_IDS["bird"]: "bird",
}

VALID_INPUT_MODES: tuple[str, ...] = ("ir_triplet", "ir_diff", "ir_single")


@dataclass(frozen=True)
class VisionConfig:
    """Shared hyperparameters for the IR 1024x1024 detection + motion + tracking pipeline."""

    # Input tensor contract
    img_size: int = 1024
    modality: str = "ir"
    input_mode: str = "ir_triplet"        # "ir_triplet" ([I_{t-2dt}, I_{t-dt}, I_t]) | "ir_diff" | "ir_single"
    temporal_dt_s: float = 0.10           # physical time step (s) between temporal IR channels (3f@30fps, 6f@60fps)
    sample_stride_s: float = 0.33         # training frame sampling interval (s) (~10f@30fps, ~20f@60fps)

    # Class schema (always nc=4 so adding decoy / large_uav later needs zero label rewrites)
    active_class_ids: tuple[int, ...] = (0, 3)

    # Active range cap (3500-5000 m deferred for v1; skips legacy >3500 m clips automatically)
    max_range_m: float = 3500.0

    # Detection, motion fusion & tracking gates (used in Phases 2-4)
    yolo_conf_low: float = 0.10           # weak hits eligible for motion rescue
    yolo_conf_high: float = 0.45          # confident hits pass even if target hovers (p_M = 0)
    fusion_alpha: float = 0.40            # S = (1 - alpha) * p_Y + alpha * p_M
    iou_thresh: float = 0.25
    confirm_thresh: float = 0.50
    coast_max_s: float = 2.0              # track_id survives up to 2 s occlusion (plan.md §5.2)

    # Motion detector & temporal class stabilizer (Phase 3)
    motion_diff_thresh: int = 18
    motion_min_area_px: int = 4
    motion_max_area_frac: float = 0.08
    motion_max_boxes: int = 8
    class_ema_beta: float = 0.20          # 20% new frame, 80% track memory
    class_switch_margin: float = 0.20     # rival must beat locked class by +0.20
    class_switch_streak: int = 5          # consecutive frames needed to flip locked class
    track_min_hits: int = 3               # motion-only hits before promoting tentative -> confirmed
    track_match_dist_norm: float = 0.06   # max center distance (norm) for tiny-target association

    # Stage 4 Track Identifier & clip-level evaluation (Phase 4)
    id_min_window_s: float = 2.0          # minimum track duration (s) before Stage 4 ID fires
    id_max_window_s: float = 5.0          # rolling observation window (s) for behavioral/thermal features
    id_flock_radius_norm: float = 0.15    # normalized radius for counting nearby co-moving tracks
    id_small_box_px: float = 12.0         # box size (px) above which YOLO vote reaches full weight
    clip_pass_frame_frac: float = 0.75    # clip passes iff >= 75% of active GT frames are right

    #terminal checks for input
    def __post_init__(self) -> None:
        if self.img_size <= 0 or self.img_size % 32 != 0:
            raise ValueError(f"img_size must be a positive multiple of 32, got {self.img_size}")
        if self.modality != "ir":
            raise ValueError(f"app/vision is IR-only; got modality={self.modality!r}")
        if self.input_mode not in VALID_INPUT_MODES:
            raise ValueError(f"input_mode must be one of {VALID_INPUT_MODES}, got {self.input_mode!r}")
        if self.temporal_dt_s <= 0.0 or self.sample_stride_s <= 0.0:
            raise ValueError("temporal_dt_s and sample_stride_s must be positive")
        for cid in self.active_class_ids:
            if cid not in VISION_CLASS_NAMES:
                raise ValueError(f"unknown active class id {cid}; expected subset of {sorted(VISION_CLASS_NAMES)}")
        if not (0.0 < self.class_ema_beta <= 1.0):
            raise ValueError(f"class_ema_beta must be in (0, 1], got {self.class_ema_beta}")
        if self.class_switch_margin < 0.0:
            raise ValueError(f"class_switch_margin must be >= 0, got {self.class_switch_margin}")
        if self.class_switch_streak < 1:
            raise ValueError(f"class_switch_streak must be >= 1, got {self.class_switch_streak}")
        if self.track_min_hits < 1:
            raise ValueError(f"track_min_hits must be >= 1, got {self.track_min_hits}")
        if self.track_match_dist_norm <= 0.0:
            raise ValueError(f"track_match_dist_norm must be > 0, got {self.track_match_dist_norm}")
        if self.id_min_window_s <= 0.0 or self.id_max_window_s < self.id_min_window_s:
            raise ValueError(
                f"invalid id window [{self.id_min_window_s}, {self.id_max_window_s}]; expected 0 < min <= max"
            )
        if self.id_flock_radius_norm <= 0.0 or self.id_small_box_px <= 0.0:
            raise ValueError("id_flock_radius_norm and id_small_box_px must be > 0")
        if not (0.0 < self.clip_pass_frame_frac <= 1.0):
            raise ValueError(f"clip_pass_frame_frac must be in (0, 1], got {self.clip_pass_frame_frac}")

    @property
    def num_classes(self) -> int:
        return len(VISION_CLASS_NAMES)

    def lag_frames(self, fps: float) -> int:
        """Frame offset matching `temporal_dt_s` at `fps` so 60 fps Tier 1 and 30 fps Tier 2 match physically."""
        if fps <= 0.0:
            raise ValueError(f"fps must be positive, got {fps}")
        return max(1, int(round(self.temporal_dt_s * float(fps))))

    def stride_frames(self, fps: float) -> int:
        """Training frame sampling stride matching `sample_stride_s` at `fps`."""
        if fps <= 0.0:
            raise ValueError(f"fps must be positive, got {fps}")
        return max(1, int(round(self.sample_stride_s * float(fps))))


def to_ir_gray_1024(frame: np.ndarray, img_size: int = 1024) -> np.ndarray:
    """Convert any IR frame (H, W) or (H, W, 3) to contiguous `(img_size, img_size)` uint8 grayscale."""
    if frame.ndim == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    elif frame.ndim == 2:
        gray = frame
    else:
        raise ValueError(f"expected 2D or 3D image, got shape {frame.shape}")
    if gray.dtype != np.uint8:
        gray = np.clip(np.round(gray), 0, 255).astype(np.uint8)
    if gray.shape != (img_size, img_size):
        interp = cv2.INTER_CUBIC if gray.shape[0] < img_size else cv2.INTER_AREA
        gray = cv2.resize(gray, (img_size, img_size), interpolation=interp)
    return np.ascontiguousarray(gray)


def build_ir_3ch_frame(
    cur_ir: np.ndarray,
    prev1_ir: np.ndarray | None = None,
    prev2_ir: np.ndarray | None = None,
    *,
    mode: str = "ir_triplet",
    img_size: int = 1024,
) -> np.ndarray:
    """Pack single-channel IR + timestamp history into a `(img_size, img_size, 3)` uint8 BGR/RGB tensor.

    Shared by BOTH offline dataset export (`dataset.py`) and online inference (`pipeline.py`):
      - `ir_triplet`: `[I_{t-2dt}, I_{t-dt}, I_t]` — static background stays neutral gray while moving
        drones/birds form a 3-point colored motion trail ending at the current GT box in channel 2.
      - `ir_diff`: `[I_t, |I_t - I_{t-dt}|, |I_t - I_{t-2dt}|]` — raw IR plus short/long motion contrast.
      - `ir_single`: `[I_t, I_t, I_t]` — static 1-frame baseline for A/B ablation.
    """
    if mode not in VALID_INPUT_MODES:
        raise ValueError(f"unknown input_mode {mode!r}; expected one of {VALID_INPUT_MODES}")

    g_cur = to_ir_gray_1024(cur_ir, img_size)
    if mode == "ir_single":
        return np.stack([g_cur, g_cur, g_cur], axis=-1)

    g_p1 = g_cur if prev1_ir is None else to_ir_gray_1024(prev1_ir, img_size)
    g_p2 = g_p1 if prev2_ir is None else to_ir_gray_1024(prev2_ir, img_size)

    if mode == "ir_triplet":
        return np.stack([g_p2, g_p1, g_cur], axis=-1)

    # mode == "ir_diff"
    diff1 = cv2.absdiff(g_cur, g_p1)
    diff2 = cv2.absdiff(g_cur, g_p2)
    return np.stack([g_cur, diff1, diff2], axis=-1)


def invert_ir_frame(img: np.ndarray, *, mode: str = "ir_triplet") -> np.ndarray:
    """Flip IR polarity (White-Hot <-> Black-Hot) while preserving temporal order and diff magnitudes.

    - `ir_triplet` / `ir_single`: inverts all 3 channels (`255 - img`).
    - `ir_diff`: inverts only channel 0 (raw `I_t`); channels 1-2 (`|I_t - I_{t-dt}|`) stay unchanged
      because `|(255 - A) - (255 - B)| == |A - B|`.
    """
    if mode not in VALID_INPUT_MODES:
        raise ValueError(f"unknown input_mode {mode!r}; expected one of {VALID_INPUT_MODES}")

    arr = img if img.dtype == np.uint8 else np.clip(np.round(img), 0, 255).astype(np.uint8)
    if mode in ("ir_triplet", "ir_single"):
        return np.ascontiguousarray(255 - arr)

    # mode == "ir_diff"
    out = arr.copy()
    if out.ndim == 3:
        out[..., 0] = 255 - out[..., 0]
    else:
        out = 255 - out
    return np.ascontiguousarray(out)

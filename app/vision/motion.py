"""IR motion detector with optional homography ego-motion compensation.

Detects moving blobs in `1024x1024` IR frames so weak/tiny YOLO detections can be rescued
and ultra-distant targets can still spawn tentative tracks.
"""

from __future__ import annotations

import cv2
import numpy as np

from app.vision.bbox_drawer import BBox
from app.vision.config import VisionConfig, to_ir_gray_1024


def align_prev_frame(prev_gray: np.ndarray, cur_gray: np.ndarray) -> np.ndarray:
    """Warp `prev_gray` onto `cur_gray` via ORB + RANSAC homography when camera is moving."""
    orb = cv2.ORB_create(nfeatures=400)
    kp1, des1 = orb.detectAndCompute(prev_gray, None)
    kp2, des2 = orb.detectAndCompute(cur_gray, None)
    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        return prev_gray

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(des1, des2)
    if len(matches) < 8:
        return prev_gray
    matches = sorted(matches, key=lambda m: m.distance)[:80]

    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    homography, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 3.0)
    if homography is None or mask is None or int(mask.sum()) < 8:
        return prev_gray

    h, w = cur_gray.shape[:2]
    return cv2.warpPerspective(prev_gray, homography, (w, h), borderMode=cv2.BORDER_REPLICATE)


class IRMotionDetector:
    """Frame-differencing IR motion detector operating at `cfg.img_size`."""

    def __init__(self, cfg: VisionConfig = VisionConfig()) -> None:
        self.cfg = cfg
        self._prev_gray: np.ndarray | None = None
        self._prev2_gray: np.ndarray | None = None
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def reset(self) -> None:
        """Clear previous-frame state between clips."""
        self._prev_gray = None
        self._prev2_gray = None

    def update(
        self,
        ir_frame: np.ndarray,
        *,
        dt_s: float = 1.0 / 30.0,
        camera_moving: bool = False,
    ) -> list[BBox]:
        """Compare `ir_frame` against previous frame and return normalized motion `BBox` blobs."""
        _ = dt_s
        sz = self.cfg.img_size
        gray = to_ir_gray_1024(ir_frame, sz)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        if self._prev_gray is None:
            self._prev_gray = gray
            return []

        prev1 = align_prev_frame(self._prev_gray, gray) if camera_moving else self._prev_gray
        diff1 = cv2.absdiff(gray, prev1)
        if self._prev2_gray is not None:
            prev2 = align_prev_frame(self._prev2_gray, gray) if camera_moving else self._prev2_gray
            diff2 = cv2.absdiff(gray, prev2)
            diff = cv2.min(diff1, diff2)
        else:
            diff = diff1
        self._prev2_gray = self._prev_gray
        self._prev_gray = gray

        _, mask = cv2.threshold(diff, int(self.cfg.motion_diff_thresh), 255, cv2.THRESH_BINARY)
        mask = cv2.dilate(mask, self._kernel, iterations=1)

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        max_area_px = self.cfg.motion_max_area_frac * float(sz * sz)
        cands: list[tuple[float, BBox]] = []

        for lbl in range(1, num_labels):
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < self.cfg.motion_min_area_px or area > max_area_px:
                continue
            roi_peak = float(diff[y : y + bh, x : x + bw].max())
            score = float(np.clip(roi_peak / 100.0, 0.05, 0.99))
            cands.append(
                (
                    score,
                    BBox(
                        cx=(x + 0.5 * bw) / sz,
                        cy=(y + 0.5 * bh) / sz,
                        w=bw / sz,
                        h=bh / sz,
                        class_id=None,
                        score=score,
                        source="motion",
                    ),
                )
            )

        cands.sort(key=lambda item: item[0], reverse=True)
        return [b for _, b in cands[: self.cfg.motion_max_boxes]]

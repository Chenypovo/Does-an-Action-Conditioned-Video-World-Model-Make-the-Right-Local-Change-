"""Deterministic centroid tracking frozen before custom BWM outputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class KLTProtocol:
    max_corners: int = 200
    quality_level: float = 0.01
    min_distance_pixels: float = 3.0
    block_size: int = 3
    window_pixels: tuple[int, int] = (21, 21)
    max_level: int = 3
    forward_backward_error_pixels_max: float = 1.5
    minimum_surviving_points: int = 6


@dataclass(frozen=True)
class CamShiftProtocol:
    hue_bins: int = 36
    saturation_bins: int = 32
    initial_window_padding: float = 1.5
    maximum_iterations: int = 30
    convergence_epsilon: float = 0.5
    minimum_backprojection_mean: float = 1.0


@dataclass(frozen=True)
class HistogramRatioProtocol:
    hue_bins: int = 36
    saturation_bins: int = 32
    value_bins: int = 16
    laplace_smoothing: float = 1.0
    log_likelihood_ratio_minimum: float = 0.0
    search_radius_initial_bbox_diagonals: float = 1.25
    minimum_component_pixels: int = 8


def mask_centroid_xy(mask: np.ndarray) -> np.ndarray:
    value = np.asarray(mask, dtype=bool)
    if value.ndim != 2 or not np.any(value):
        raise ValueError("Target mask must be a non-empty 2-D array")
    y, x = np.nonzero(value)
    return np.asarray([x.mean(), y.mean()], dtype=np.float64)


def actor_mask(actor_id_mask: np.ndarray, actor_ids: Sequence[int]) -> np.ndarray:
    raw = np.asarray(actor_id_mask)
    ids = np.asarray([int(actor_id) for actor_id in actor_ids], dtype=raw.dtype)
    if raw.ndim != 2 or ids.size == 0:
        raise ValueError("Expected a 2-D actor-ID mask and at least one actor ID")
    result = np.isin(raw, ids)
    if not np.any(result):
        raise ValueError("Target actor is absent from the raw actor-ID mask")
    return result


def raw_mask_centroid_track(
    actor_id_masks: np.ndarray, actor_ids: Sequence[int]
) -> np.ndarray:
    masks = np.asarray(actor_id_masks)
    if masks.ndim != 3:
        raise ValueError(f"Expected actor masks shape (T,H,W), got {masks.shape}")
    return np.stack([mask_centroid_xy(actor_mask(mask, actor_ids)) for mask in masks])


def _to_gray(frame: np.ndarray, cv2: Any) -> np.ndarray:
    rgb = np.asarray(frame, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB frame (H,W,3), got {rgb.shape}")
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def klt_centroid_track(
    frames: np.ndarray,
    initial_mask: np.ndarray,
    *,
    initial_frame: int = 8,
    protocol: KLTProtocol = KLTProtocol(),
) -> Mapping[str, Any]:
    """Track an initial raw-mask centroid with forward-backward KLT points.

    Point identities remain tied to the initial actor mask.  The centroid is
    the initial raw-mask centroid plus the median surviving point displacement,
    which avoids changing the result when individual features disappear.
    """

    import cv2

    video = np.asarray(frames, dtype=np.uint8)
    mask = np.asarray(initial_mask, dtype=bool)
    if video.ndim != 4 or video.shape[-1] != 3:
        raise ValueError(f"Expected frames shape (T,H,W,3), got {video.shape}")
    if mask.shape != video.shape[1:3] or not np.any(mask):
        raise ValueError("initial_mask must be non-empty and match the frame size")
    if not 0 <= int(initial_frame) < len(video):
        raise ValueError("initial_frame is outside the video")
    if protocol.minimum_surviving_points < 3:
        raise ValueError("minimum_surviving_points must be at least three")

    start = int(initial_frame)
    gray = _to_gray(video[start], cv2)
    points = cv2.goodFeaturesToTrack(
        gray,
        mask=(mask.astype(np.uint8) * 255),
        maxCorners=int(protocol.max_corners),
        qualityLevel=float(protocol.quality_level),
        minDistance=float(protocol.min_distance_pixels),
        blockSize=int(protocol.block_size),
        useHarrisDetector=False,
    )
    if points is None or len(points) < protocol.minimum_surviving_points:
        count = 0 if points is None else len(points)
        raise ValueError(f"Only {count} KLT features found in the target mask")
    current = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    origin = current.copy()
    initial_centroid = mask_centroid_xy(mask)
    centroids = np.full((len(video), 2), np.nan, dtype=np.float64)
    centroids[start] = initial_centroid
    surviving = np.zeros(len(video), dtype=np.int64)
    surviving[start] = len(current)
    fb_median = np.full(len(video), np.nan, dtype=np.float64)
    failures: list[dict[str, Any]] = []
    previous_gray = gray

    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        30,
        0.01,
    )
    for frame_index in range(start + 1, len(video)):
        next_gray = _to_gray(video[frame_index], cv2)
        forward, forward_status, _ = cv2.calcOpticalFlowPyrLK(
            previous_gray,
            next_gray,
            current,
            None,
            winSize=tuple(protocol.window_pixels),
            maxLevel=int(protocol.max_level),
            criteria=criteria,
        )
        if forward is None or forward_status is None:
            failures.append({"frame": frame_index, "reason": "forward_flow_failed"})
            break
        backward, backward_status, _ = cv2.calcOpticalFlowPyrLK(
            next_gray,
            previous_gray,
            forward,
            None,
            winSize=tuple(protocol.window_pixels),
            maxLevel=int(protocol.max_level),
            criteria=criteria,
        )
        if backward is None or backward_status is None:
            failures.append({"frame": frame_index, "reason": "backward_flow_failed"})
            break
        fb_error = np.linalg.norm(
            current.reshape(-1, 2) - backward.reshape(-1, 2), axis=1
        )
        valid = (
            forward_status.reshape(-1).astype(bool)
            & backward_status.reshape(-1).astype(bool)
            & np.isfinite(fb_error)
            & (fb_error <= protocol.forward_backward_error_pixels_max)
        )
        if np.count_nonzero(valid) < protocol.minimum_surviving_points:
            failures.append(
                {
                    "frame": frame_index,
                    "reason": "too_few_forward_backward_points",
                    "surviving": int(np.count_nonzero(valid)),
                }
            )
            break
        current = forward[valid].reshape(-1, 1, 2)
        origin = origin[valid].reshape(-1, 1, 2)
        accepted_error = fb_error[valid]
        displacement = current.reshape(-1, 2) - origin.reshape(-1, 2)
        median = np.median(displacement, axis=0)
        residual = np.linalg.norm(displacement - median, axis=1)
        median_residual = float(np.median(residual))
        mad = float(np.median(np.abs(residual - median_residual)))
        residual_limit = max(5.0, median_residual + 3.0 * max(mad, 1e-6))
        robust = residual <= residual_limit
        if np.count_nonzero(robust) < protocol.minimum_surviving_points:
            failures.append(
                {
                    "frame": frame_index,
                    "reason": "too_few_robust_points",
                    "surviving": int(np.count_nonzero(robust)),
                }
            )
            break
        current = current[robust].reshape(-1, 1, 2)
        origin = origin[robust].reshape(-1, 1, 2)
        accepted_error = accepted_error[robust]
        displacement = current.reshape(-1, 2) - origin.reshape(-1, 2)
        centroid = initial_centroid + np.median(displacement, axis=0)
        centroid[0] = np.clip(centroid[0], 0.0, video.shape[2] - 1.0)
        centroid[1] = np.clip(centroid[1], 0.0, video.shape[1] - 1.0)
        centroids[frame_index] = centroid
        surviving[frame_index] = len(current)
        fb_median[frame_index] = float(np.median(accepted_error))
        previous_gray = next_gray

    complete = bool(np.all(np.isfinite(centroids[start:])))
    return {
        "complete": complete,
        "initial_frame": start,
        "centroids_xy": centroids,
        "surviving_points": surviving,
        "forward_backward_error_median_pixels": fb_median,
        "failures": failures,
    }


def reinitialised_klt_centroid_track(
    frames: np.ndarray,
    initial_mask: np.ndarray,
    *,
    initial_frame: int = 8,
    protocol: KLTProtocol = KLTProtocol(),
) -> Mapping[str, Any]:
    """Track frame-to-frame median flow, re-detecting target features each frame."""

    import cv2

    video = np.asarray(frames, dtype=np.uint8)
    current_mask = np.asarray(initial_mask, dtype=bool)
    if video.ndim != 4 or video.shape[-1] != 3:
        raise ValueError(f"Expected frames shape (T,H,W,3), got {video.shape}")
    if current_mask.shape != video.shape[1:3] or not np.any(current_mask):
        raise ValueError("initial_mask must be non-empty and match the frame size")
    start = int(initial_frame)
    if not 0 <= start < len(video):
        raise ValueError("initial_frame is outside the video")

    centroids = np.full((len(video), 2), np.nan, dtype=np.float64)
    centroids[start] = mask_centroid_xy(current_mask)
    surviving = np.zeros(len(video), dtype=np.int64)
    fb_median = np.full(len(video), np.nan, dtype=np.float64)
    failures: list[dict[str, Any]] = []
    previous_gray = _to_gray(video[start], cv2)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)

    for frame_index in range(start + 1, len(video)):
        points = cv2.goodFeaturesToTrack(
            previous_gray,
            mask=(current_mask.astype(np.uint8) * 255),
            maxCorners=int(protocol.max_corners),
            qualityLevel=float(protocol.quality_level),
            minDistance=float(protocol.min_distance_pixels),
            blockSize=int(protocol.block_size),
            useHarrisDetector=False,
        )
        count = 0 if points is None else len(points)
        if points is None or count < protocol.minimum_surviving_points:
            failures.append(
                {"frame": frame_index, "reason": "too_few_reinitialised_points", "found": count}
            )
            break
        next_gray = _to_gray(video[frame_index], cv2)
        forward, forward_status, _ = cv2.calcOpticalFlowPyrLK(
            previous_gray,
            next_gray,
            points,
            None,
            winSize=tuple(protocol.window_pixels),
            maxLevel=int(protocol.max_level),
            criteria=criteria,
        )
        if forward is None or forward_status is None:
            failures.append({"frame": frame_index, "reason": "forward_flow_failed"})
            break
        backward, backward_status, _ = cv2.calcOpticalFlowPyrLK(
            next_gray,
            previous_gray,
            forward,
            None,
            winSize=tuple(protocol.window_pixels),
            maxLevel=int(protocol.max_level),
            criteria=criteria,
        )
        if backward is None or backward_status is None:
            failures.append({"frame": frame_index, "reason": "optical_flow_failed"})
            break
        fb_error = np.linalg.norm(
            points.reshape(-1, 2) - backward.reshape(-1, 2), axis=1
        )
        valid = (
            forward_status.reshape(-1).astype(bool)
            & backward_status.reshape(-1).astype(bool)
            & np.isfinite(fb_error)
            & (fb_error <= float(protocol.forward_backward_error_pixels_max))
        )
        if np.count_nonzero(valid) < protocol.minimum_surviving_points:
            failures.append(
                {
                    "frame": frame_index,
                    "reason": "too_few_forward_backward_points",
                    "surviving": int(np.count_nonzero(valid)),
                }
            )
            break
        displacement = (
            forward.reshape(-1, 2)[valid] - points.reshape(-1, 2)[valid]
        )
        median = np.median(displacement, axis=0)
        residual = np.linalg.norm(displacement - median, axis=1)
        residual_median = float(np.median(residual))
        mad = float(np.median(np.abs(residual - residual_median)))
        robust = residual <= max(4.0, residual_median + 3.0 * max(mad, 1e-6))
        if np.count_nonzero(robust) < protocol.minimum_surviving_points:
            failures.append(
                {
                    "frame": frame_index,
                    "reason": "too_few_robust_points",
                    "surviving": int(np.count_nonzero(robust)),
                }
            )
            break
        median = np.median(displacement[robust], axis=0)
        centroids[frame_index] = centroids[frame_index - 1] + median
        centroids[frame_index, 0] = np.clip(
            centroids[frame_index, 0], 0.0, video.shape[2] - 1.0
        )
        centroids[frame_index, 1] = np.clip(
            centroids[frame_index, 1], 0.0, video.shape[1] - 1.0
        )
        transform = np.asarray(
            [[1.0, 0.0, float(median[0])], [0.0, 1.0, float(median[1])]],
            dtype=np.float32,
        )
        current_mask = cv2.warpAffine(
            current_mask.astype(np.uint8),
            transform,
            (video.shape[2], video.shape[1]),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        ).astype(bool)
        surviving[frame_index] = int(np.count_nonzero(robust))
        fb_median[frame_index] = float(np.median(fb_error[valid][robust]))
        previous_gray = next_gray

    return {
        "complete": bool(np.all(np.isfinite(centroids[start:]))),
        "initial_frame": start,
        "centroids_xy": centroids,
        "surviving_points": surviving,
        "forward_backward_error_median_pixels": fb_median,
        "failures": failures,
    }


def _padded_bounding_box(mask: np.ndarray, padding: float) -> tuple[int, int, int, int]:
    if padding < 1.0:
        raise ValueError("initial_window_padding must be at least one")
    y, x = np.nonzero(mask)
    left, right = int(x.min()), int(x.max()) + 1
    top, bottom = int(y.min()), int(y.max()) + 1
    width, height = right - left, bottom - top
    center_x, center_y = (left + right) / 2.0, (top + bottom) / 2.0
    padded_width = max(2, int(np.ceil(width * padding)))
    padded_height = max(2, int(np.ceil(height * padding)))
    frame_height, frame_width = mask.shape
    x0 = max(0, min(frame_width - 2, int(round(center_x - padded_width / 2))))
    y0 = max(0, min(frame_height - 2, int(round(center_y - padded_height / 2))))
    padded_width = min(padded_width, frame_width - x0)
    padded_height = min(padded_height, frame_height - y0)
    return x0, y0, padded_width, padded_height


def camshift_centroid_track(
    frames: np.ndarray,
    initial_mask: np.ndarray,
    *,
    initial_frame: int = 8,
    protocol: CamShiftProtocol = CamShiftProtocol(),
) -> Mapping[str, Any]:
    """Track a target using a frozen HSV histogram and deterministic CamShift."""

    import cv2

    video = np.asarray(frames, dtype=np.uint8)
    mask = np.asarray(initial_mask, dtype=bool)
    if video.ndim != 4 or video.shape[-1] != 3:
        raise ValueError(f"Expected frames shape (T,H,W,3), got {video.shape}")
    if mask.shape != video.shape[1:3] or not np.any(mask):
        raise ValueError("initial_mask must be non-empty and match the frame size")
    start = int(initial_frame)
    if not 0 <= start < len(video):
        raise ValueError("initial_frame is outside the video")
    if protocol.hue_bins <= 0 or protocol.saturation_bins <= 0:
        raise ValueError("Histogram bin counts must be positive")

    initial_hsv = cv2.cvtColor(video[start], cv2.COLOR_RGB2HSV)
    histogram = cv2.calcHist(
        [initial_hsv],
        [0, 1],
        (mask.astype(np.uint8) * 255),
        [int(protocol.hue_bins), int(protocol.saturation_bins)],
        [0, 180, 0, 256],
    )
    if histogram is None or float(histogram.sum()) <= 0.0:
        raise ValueError("Initial target histogram is empty")
    cv2.normalize(histogram, histogram, 0, 255, cv2.NORM_MINMAX)
    window = _padded_bounding_box(mask, protocol.initial_window_padding)
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        int(protocol.maximum_iterations),
        float(protocol.convergence_epsilon),
    )
    centroids = np.full((len(video), 2), np.nan, dtype=np.float64)
    centroids[start] = mask_centroid_xy(mask)
    backprojection_means = np.full(len(video), np.nan, dtype=np.float64)
    windows: list[list[int] | None] = [None] * len(video)
    windows[start] = [int(value) for value in window]
    failures: list[dict[str, Any]] = []
    for frame_index in range(start + 1, len(video)):
        hsv = cv2.cvtColor(video[frame_index], cv2.COLOR_RGB2HSV)
        projection = cv2.calcBackProject(
            [hsv],
            [0, 1],
            histogram,
            [0, 180, 0, 256],
            scale=1,
        )
        rotated, next_window = cv2.CamShift(projection, window, criteria)
        x, y, width, height = (int(value) for value in next_window)
        if width <= 1 or height <= 1:
            failures.append({"frame": frame_index, "reason": "collapsed_window"})
            break
        roi = projection[y : y + height, x : x + width]
        mean_projection = float(roi.mean()) if roi.size else 0.0
        if mean_projection < protocol.minimum_backprojection_mean:
            failures.append(
                {
                    "frame": frame_index,
                    "reason": "low_backprojection",
                    "mean": mean_projection,
                }
            )
            break
        center = np.asarray(rotated[0], dtype=np.float64)
        if center.shape != (2,) or not np.all(np.isfinite(center)):
            failures.append({"frame": frame_index, "reason": "invalid_center"})
            break
        center[0] = np.clip(center[0], 0.0, video.shape[2] - 1.0)
        center[1] = np.clip(center[1], 0.0, video.shape[1] - 1.0)
        centroids[frame_index] = center
        backprojection_means[frame_index] = mean_projection
        window = (x, y, width, height)
        windows[frame_index] = [x, y, width, height]

    return {
        "complete": bool(np.all(np.isfinite(centroids[start:]))),
        "initial_frame": start,
        "centroids_xy": centroids,
        "backprojection_mean": backprojection_means,
        "windows_xywh": windows,
        "failures": failures,
    }


def histogram_ratio_centroid_track(
    frames: np.ndarray,
    initial_mask: np.ndarray,
    *,
    initial_frame: int = 8,
    protocol: HistogramRatioProtocol = HistogramRatioProtocol(),
) -> Mapping[str, Any]:
    """Track disconnected target regions with a frozen target/background HSV ratio."""

    import cv2

    video = np.asarray(frames, dtype=np.uint8)
    mask = np.asarray(initial_mask, dtype=bool)
    if video.ndim != 4 or video.shape[-1] != 3:
        raise ValueError(f"Expected frames shape (T,H,W,3), got {video.shape}")
    if mask.shape != video.shape[1:3] or not np.any(mask):
        raise ValueError("initial_mask must be non-empty and match the frame size")
    start = int(initial_frame)
    if not 0 <= start < len(video):
        raise ValueError("initial_frame is outside the video")
    if protocol.hue_bins <= 0 or protocol.saturation_bins <= 0 or protocol.value_bins <= 0:
        raise ValueError("Histogram bin counts must be positive")
    if protocol.laplace_smoothing <= 0.0:
        raise ValueError("laplace_smoothing must be positive")
    if protocol.minimum_component_pixels <= 0:
        raise ValueError("minimum_component_pixels must be positive")

    bins = (
        int(protocol.hue_bins)
        * int(protocol.saturation_bins)
        * int(protocol.value_bins)
    )

    def colour_bins(rgb: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        hue = np.minimum(
            (hsv[..., 0].astype(np.int64) * int(protocol.hue_bins)) // 180,
            int(protocol.hue_bins) - 1,
        )
        saturation = np.minimum(
            (hsv[..., 1].astype(np.int64) * int(protocol.saturation_bins)) // 256,
            int(protocol.saturation_bins) - 1,
        )
        value = np.minimum(
            (hsv[..., 2].astype(np.int64) * int(protocol.value_bins)) // 256,
            int(protocol.value_bins) - 1,
        )
        return (
            (hue * int(protocol.saturation_bins) + saturation)
            * int(protocol.value_bins)
            + value
        )

    initial_bins = colour_bins(video[start])
    target_counts = np.bincount(initial_bins[mask], minlength=bins).astype(np.float64)
    background_counts = np.bincount(initial_bins[~mask], minlength=bins).astype(np.float64)
    alpha = float(protocol.laplace_smoothing)
    target_probability = (target_counts + alpha) / (target_counts.sum() + alpha * bins)
    background_probability = (background_counts + alpha) / (
        background_counts.sum() + alpha * bins
    )
    log_ratio = np.log(target_probability) - np.log(background_probability)

    y, x = np.nonzero(mask)
    initial_diagonal = float(np.hypot(x.max() - x.min() + 1, y.max() - y.min() + 1))
    search_radius = max(
        2.0,
        initial_diagonal * float(protocol.search_radius_initial_bbox_diagonals),
    )
    centroids = np.full((len(video), 2), np.nan, dtype=np.float64)
    centroids[start] = mask_centroid_xy(mask)
    selected_pixels = np.zeros(len(video), dtype=np.int64)
    selected_pixels[start] = int(mask.sum())
    failures: list[dict[str, Any]] = []

    for frame_index in range(start + 1, len(video)):
        candidate = (
            log_ratio[colour_bins(video[frame_index])]
            >= float(protocol.log_likelihood_ratio_minimum)
        ).astype(np.uint8)
        component_count, labels, stats, component_centroids = cv2.connectedComponentsWithStats(
            candidate, connectivity=8
        )
        previous = centroids[frame_index - 1]
        keep_labels = []
        for label in range(1, component_count):
            area = int(stats[label, cv2.CC_STAT_AREA])
            center = np.asarray(component_centroids[label], dtype=np.float64)
            if (
                area >= int(protocol.minimum_component_pixels)
                and np.linalg.norm(center - previous) <= search_radius
            ):
                keep_labels.append(label)
        if not keep_labels:
            failures.append({"frame": frame_index, "reason": "no_target_colour_component"})
            break
        selected = np.isin(labels, keep_labels)
        centroids[frame_index] = mask_centroid_xy(selected)
        selected_pixels[frame_index] = int(selected.sum())

    return {
        "complete": bool(np.all(np.isfinite(centroids[start:]))),
        "initial_frame": start,
        "centroids_xy": centroids,
        "selected_pixels": selected_pixels,
        "search_radius_pixels": search_radius,
        "failures": failures,
    }

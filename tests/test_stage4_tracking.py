import numpy as np
import pytest

pytest.importorskip("cv2")

from bwm_smoke.stage4_tracking import (
    CamShiftProtocol,
    HistogramRatioProtocol,
    KLTProtocol,
    actor_mask,
    camshift_centroid_track,
    histogram_ratio_centroid_track,
    klt_centroid_track,
    raw_mask_centroid_track,
    reinitialised_klt_centroid_track,
)


def test_raw_actor_mask_centroid_uses_exact_ids():
    masks = np.zeros((2, 8, 10), dtype=np.uint32)
    masks[0, 2:4, 3:5] = 66
    masks[1, 3:5, 5:7] = 66
    track = raw_mask_centroid_track(masks, [66])
    np.testing.assert_allclose(track, [[3.5, 2.5], [5.5, 3.5]])
    assert actor_mask(masks[0], [66]).sum() == 4


def test_klt_tracks_textured_translation_from_raw_mask():
    rng = np.random.default_rng(4)
    texture = rng.integers(0, 256, size=(20, 20, 3), dtype=np.uint8)
    frames = np.zeros((12, 80, 100, 3), dtype=np.uint8)
    masks = np.zeros((12, 80, 100), dtype=np.uint32)
    for index in range(12):
        x = 20 + index
        y = 25 + index // 2
        frames[index, y : y + 20, x : x + 20] = texture
        masks[index, y : y + 20, x : x + 20] = 66
    result = klt_centroid_track(
        frames,
        actor_mask(masks[0], [66]),
        initial_frame=0,
        protocol=KLTProtocol(minimum_surviving_points=4),
    )
    assert result["complete"] is True
    truth = raw_mask_centroid_track(masks, [66])
    np.testing.assert_allclose(result["centroids_xy"], truth, atol=0.75)


def test_reinitialised_klt_tracks_long_textured_translation():
    rng = np.random.default_rng(12)
    texture = rng.integers(0, 256, size=(24, 24, 3), dtype=np.uint8)
    frames = np.zeros((40, 96, 140, 3), dtype=np.uint8)
    masks = np.zeros((40, 96, 140), dtype=np.uint32)
    for index in range(40):
        x = 20 + index
        y = 30 + index // 4
        frames[index, y : y + 24, x : x + 24] = texture
        masks[index, y : y + 24, x : x + 24] = 66
    result = reinitialised_klt_centroid_track(
        frames,
        actor_mask(masks[0], [66]),
        initial_frame=0,
        protocol=KLTProtocol(minimum_surviving_points=4),
    )
    assert result["complete"] is True
    truth = raw_mask_centroid_track(masks, [66])
    np.testing.assert_allclose(result["centroids_xy"], truth, atol=1.0)


def test_camshift_tracks_coloured_translation_from_raw_mask():
    frames = np.zeros((12, 80, 100, 3), dtype=np.uint8)
    frames[:] = (50, 50, 50)
    masks = np.zeros((12, 80, 100), dtype=np.uint32)
    for index in range(12):
        x = 20 + index
        y = 25 + index // 2
        frames[index, y : y + 20, x : x + 20] = (220, 30, 30)
        masks[index, y : y + 20, x : x + 20] = 66
    result = camshift_centroid_track(
        frames,
        actor_mask(masks[0], [66]),
        initial_frame=0,
        protocol=CamShiftProtocol(initial_window_padding=1.2),
    )
    assert result["complete"] is True
    truth = raw_mask_centroid_track(masks, [66])
    np.testing.assert_allclose(result["centroids_xy"], truth, atol=1.5)


def test_histogram_ratio_tracks_disconnected_coloured_target_past_distractor():
    frames = np.full((12, 90, 120, 3), 180, dtype=np.uint8)
    masks = np.zeros((12, 90, 120), dtype=np.uint32)
    frames[:, 4:10, 4:10] = (220, 30, 30)
    for index in range(12):
        x = 30 + index
        frames[index, 35:45, x : x + 8] = (230, 20, 170)
        frames[index, 35:45, x + 14 : x + 22] = (230, 20, 170)
        masks[index, 35:45, x : x + 8] = 66
        masks[index, 35:45, x + 14 : x + 22] = 66
    result = histogram_ratio_centroid_track(
        frames,
        actor_mask(masks[0], [66]),
        initial_frame=0,
        protocol=HistogramRatioProtocol(search_radius_initial_bbox_diagonals=1.2),
    )
    assert result["complete"] is True
    truth = raw_mask_centroid_track(masks, [66])
    np.testing.assert_allclose(result["centroids_xy"], truth, atol=0.75)

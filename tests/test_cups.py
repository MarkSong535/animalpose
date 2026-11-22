"""Animals under cups are kept apart from free animals in the top view (multiview/cups.py)."""

import numpy as np

from animalpose.multiview.camera import Camera
from animalpose.multiview.cups import floor_points, follow, identities_by_id, split_caged, top_view
from animalpose.multiview.fusion import ViewTrack
from animalpose.pipeline import TrackResult, VideoResult
from animalpose.skeleton import CANONICAL

K = CANONICAL.num_keypoints
T = 100
TOP = Camera.look_at(eye=(0.0, 0.0, 2.0), target=(0.0, 0.0, 0.0), up=(0, 1, 0), focal=600.0, name="top")
SIDE = Camera.look_at(eye=(0.0, -2.0, 0.3), target=(0.0, 0.0, 0.1), focal=600.0, name="side")
CUPS = [(-0.33, 0.0, 0.08, 0.15), (0.33, 0.0, 0.08, 0.15)]


def body(xy):
    """Keypoints of an animal whose body is at world ``xy`` on the floor, in the top image."""
    kp = np.full((K, 2), np.nan)
    kp[CANONICAL.index("spine_mid")] = TOP.project(np.array([[xy[0], xy[1], 0.0]]))[0]
    return kp


def track(tid, positions):
    kp = np.stack([body(p) for p in positions])
    centre = kp[:, CANONICAL.index("spine_mid")]
    boxes = np.c_[centre - 20, centre + 20]
    return TrackResult(tid, np.arange(T), boxes, kp, np.full((T, K), 0.8))


def test_floor_points_invert_the_projection_and_the_top_camera_is_found():
    xy = np.array([[0.2, -0.1], [-0.3, 0.25]])
    uv = TOP.project(np.c_[xy, np.zeros(2)])
    np.testing.assert_allclose(floor_points(TOP, uv), xy, atol=1e-9)
    assert top_view([SIDE, TOP]) == 1


def test_a_free_animal_that_took_the_caged_animals_identity_is_one_track_again():
    caged = [(-0.33, 0.01)] * T  # sits under cup L
    free = [(-0.1 + 0.4 * t / T, 0.2) for t in range(T)]  # walks along the far side
    # The tracker swapped the two identities at frame 50.
    a = track(0, free[:50] + caged[50:])
    b = track(1, caged[:50] + free[50:])
    out, cups = split_caged(VideoResult({0: a, 1: b}, T), TOP, CUPS)
    assert set(cups) == {0}, "only cup L holds an animal"
    under = out.tracks[cups[0]]
    assert len(under.frames) == T
    np.testing.assert_allclose(floor_points(TOP, under.keypoints[:, CANONICAL.index("spine_mid")]),
                               np.array(caged), atol=1e-9)
    rest = [tr for g, tr in out.tracks.items() if g != cups[0]]
    assert len(rest) == 1 and len(rest[0].frames) == T, "the free animal is one track over every frame"
    np.testing.assert_allclose(floor_points(TOP, rest[0].keypoints[:, CANONICAL.index("spine_mid")]),
                               np.array(free), atol=1e-9)
    assert rest[0].conf.shape == (T, K) and rest[0].boxes.shape == (T, 4)


def test_rebuilt_tracks_are_dense_from_first_to_last_frame():
    seen = [t for t in range(T) if t % 4]  # the free animal is missed every fourth frame
    a = track(0, [(-0.1 + 0.4 * t / T, 0.2) for t in range(T)])
    a.keypoints[[t for t in range(T) if not t % 4]] = np.nan
    out, cups = split_caged(VideoResult({0: a}, T), TOP, CUPS)
    assert cups == {}
    (free,) = out.tracks.values()
    np.testing.assert_array_equal(free.frames, np.arange(seen[0], seen[-1] + 1))
    gaps = ~np.isfinite(free.keypoints).any(axis=(1, 2))
    assert gaps.sum() == len(free.frames) - len(seen) and (free.conf[gaps] == 0).all()


def animal(xy, cam):
    """Four body points of an animal at world ``xy`` facing +x, projected into ``cam``."""
    kp = np.full((K, 2), np.nan)
    for name, dx, z in (("nose", 0.05, 0.03), ("neck", 0.025, 0.035), ("spine_mid", 0.0, 0.03), ("tail_base", -0.05, 0.02)):
        kp[CANONICAL.index(name)] = cam.project(np.array([[xy[0] + dx, xy[1], z]]))[0]
    return kp


def view_track(tid, positions, cam):
    kp = np.stack([animal(p, cam) for p in positions])
    centre = kp[:, CANONICAL.index("spine_mid")]
    return TrackResult(tid, np.arange(T), np.c_[centre - 20, centre + 20], kp, np.full((T, K), 0.8))


def test_the_side_view_follows_the_top_views_animals_through_its_own_identity_swaps():
    caged = [(-0.33, 0.01)] * T
    free = [(-0.1 + 0.4 * t / T, -0.2) for t in range(T)]
    top = VideoResult({7: view_track(7, caged, TOP), 9: view_track(9, free, TOP)}, T)
    # The side camera's tracker swapped the two animals at frame 50, and misses the caged one at times.
    side_a = view_track(0, free[:50] + caged[50:], SIDE)
    side_b = view_track(1, caged[:50] + free[50:], SIDE)
    side_b.keypoints[:50:5] = np.nan
    out = follow(VideoResult({0: side_a, 1: side_b}, T), SIDE, top, TOP, caged={7: CUPS[0]})
    assert sorted(out.tracks) == [7, 9], "one side track per top-view animal, under its id"
    spine = CANONICAL.index("spine_mid")
    expect = {7: np.stack([animal(p, SIDE) for p in caged]), 9: np.stack([animal(p, SIDE) for p in free])}
    for tid, tr in out.tracks.items():
        seen = np.isfinite(tr.keypoints[:, spine]).all(1)
        np.testing.assert_allclose(tr.keypoints[seen, spine], expect[tid][tr.frames[seen], spine], atol=1e-9)
    assert np.isfinite(out.tracks[9].keypoints[:, spine]).all(1).sum() == T
    assert np.isfinite(out.tracks[7].keypoints[:, spine]).all(1).sum() == T - 10


def test_a_lone_free_animal_stays_one_track_through_a_long_jump():
    free = [(-0.1, 0.2)] * 50 + [(0.25, -0.2)] * 50  # half the box in one frame: past any gate
    out, _ = split_caged(VideoResult({0: track(0, free[:50] + [(np.nan, np.nan)] * 50),
                                      1: track(1, [(np.nan, np.nan)] * 50 + free[50:])}, T), TOP, CUPS)
    assert len(out.tracks) == 1 and len(next(iter(out.tracks.values())).frames) == T


def test_a_free_animal_in_front_of_a_cup_is_not_taken_for_the_animal_inside():
    caged = [(-0.33, 0.01)] * T
    free = [(0.2, -0.2)] * T
    top = VideoResult({7: view_track(7, caged, TOP), 9: view_track(9, free, TOP)}, T)
    top.tracks[9].keypoints[:] = np.nan  # the top view misses the free animal: only the caged one is there
    side = VideoResult({0: view_track(0, free, SIDE)}, T)
    out = follow(side, SIDE, top, TOP, caged={7: CUPS[0]}, gate=1e6)
    assert 7 not in out.tracks, "a detection outside cup L's outline cannot be the animal under it"


def test_a_dim_side_view_is_still_matched_on_its_keypoints():
    caged = [(-0.33, 0.01)] * T
    free = [(-0.1 + 0.4 * t / T, -0.2) for t in range(T)]
    top = VideoResult({7: view_track(7, caged, TOP), 9: view_track(9, free, TOP)}, T)
    dim = view_track(0, free, SIDE)
    dim.conf[:] = 0.2  # below the 0.3 the comparison prefers
    out = follow(VideoResult({0: dim}, T), SIDE, top, TOP, caged={7: CUPS[0]})
    assert sorted(out.tracks) == [9] and len(out.tracks[9].frames) == T


def test_identities_come_from_the_ids_the_views_follow():
    def vt(view, tid, n):
        return ViewTrack(view, tid, np.arange(n), np.zeros((n, K, 2)), np.ones((n, K)))
    ids = identities_by_id([vt(0, 7, 90), vt(0, 9, 100), vt(1, 9, 80), vt(1, 7, 5), vt(1, 10, 30)], top=0)
    assert ids == {(0, 9): 0, (1, 9): 0, (0, 7): 1, (1, 7): 1, (1, 10): 2}


def test_detections_sharing_under_three_keypoints_cannot_be_compared():
    from animalpose.multiview.camera import essential_matrix
    from animalpose.multiview.cups import _pair_distance

    E = essential_matrix(TOP, SIDE)
    pts = np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.05, 0.05, 0.0]])
    ka, kb = TOP.project(pts), SIDE.project(pts)
    conf = np.full(4, 0.9)
    assert _pair_distance(ka, conf, kb, conf, TOP, SIDE, E) < 1.0  # the same points: on the epipolar lines
    kb[2:] = np.nan
    assert _pair_distance(ka, conf, kb, conf, TOP, SIDE, E) == np.inf

"""Equivalence, stability, threading, and fallback checks for Rust autocrop."""
from __future__ import annotations

import atexit
import concurrent.futures
import contextlib
import importlib.util
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_DIR = ROOT / "plugins" / "match_sync"
AUTOCROP_PATH = PLUGIN_DIR / "autocrop.py"
DEFAULT_SAMPLES_DIR = Path(os.environ.get("MATCH_SYNC_SAMPLES_DIR", r"E:\codex工作区\work\match-camera-samples"))
DEFAULT_YUNET_MODEL = Path(
    os.environ.get(
        "MATCH_SYNC_YUNET_MODEL",
        r"E:\DDMonitorCE\_internal\ddm\assets\cover-focus\face_detection_yunet_2023mar.onnx",
    )
)
DIST_ZIP = ROOT / "dist" / "match_sync-2.0r11.zip"

RECT_TOL = 0.005
CONF_TOL = 0.01

SPEC = importlib.util.spec_from_file_location("match_sync_autocrop_equiv", AUTOCROP_PATH)
AUTOCROP = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = AUTOCROP
SPEC.loader.exec_module(AUTOCROP)
SAVED_RS = getattr(AUTOCROP, "_rs", None)

MAX_DIFFS = {"rect": 0.0, "conf": 0.0, "pairs": 0}


def _report_max_diffs() -> None:
    if MAX_DIFFS["pairs"]:
        print(
            f"\n[Equiv Summary] pairs={MAX_DIFFS['pairs']} "
            f"max_rect_diff={MAX_DIFFS['rect']:.8f} "
            f"max_conf_diff={MAX_DIFFS['conf']:.8f}"
        )


atexit.register(_report_max_diffs)


@contextlib.contextmanager
def _backend(use_rust: bool):
    prev_rs = getattr(AUTOCROP, "_rs", None)
    prev_name = getattr(AUTOCROP, "BACKEND", None)
    try:
        if use_rust:
            if SAVED_RS is None:
                raise AssertionError("Rust backend (_autocrop_rs) is not loaded")
            AUTOCROP._rs = SAVED_RS
            if hasattr(AUTOCROP, "BACKEND"):
                AUTOCROP.BACKEND = "rust"
        else:
            AUTOCROP._rs = None
            if hasattr(AUTOCROP, "BACKEND"):
                AUTOCROP.BACKEND = "python"
        yield
    finally:
        AUTOCROP._rs = prev_rs
        if prev_name is not None and hasattr(AUTOCROP, "BACKEND"):
            AUTOCROP.BACKEND = prev_name


def _picture(width=960, height=540, window=(0, 217, 169, 95), level=190, bg=28):
    frame = np.full((height, width), bg, dtype=np.uint8)
    x, y, w, h = window
    frame[y:y + h, x:x + w] = level
    return frame


def _load_real_batches(samples_dir: Path, batches_per_clip: int = 2):
    clips = sorted(samples_dir.glob("*.mp4"))
    batches = []
    for clip in clips:
        cap = cv2.VideoCapture(str(clip))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        decoded = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            decoded.append(frame)
        cap.release()
        if len(decoded) < 3:
            continue
        step = max(1, int(round(0.15 * fps)))
        if 2 * step >= len(decoded):
            step = max(1, (len(decoded) - 1) // 2)
        max_start = len(decoded) - 1 - 2 * step
        fracs = [0.20 + 0.45 * i / max(1, batches_per_clip - 1) for i in range(batches_per_clip)]
        starts = sorted({min(max_start, max(0, int(round(max_start * f)))) for f in fracs})
        for idx, start in enumerate(starts):
            frames = []
            for j in (start, start + step, start + 2 * step):
                gray = cv2.cvtColor(decoded[j], cv2.COLOR_BGR2GRAY)
                if gray.shape != (540, 960):
                    interp = cv2.INTER_AREA if gray.shape[1] > 960 else cv2.INTER_LINEAR
                    gray = cv2.resize(gray, (960, 540), interpolation=interp)
                frames.append(np.ascontiguousarray(gray, dtype=np.uint8))
            batches.append((f"{clip.stem}#{idx}", frames))
    return batches


def _setup_yunet():
    if cv2 is None or not DEFAULT_YUNET_MODEL.is_file():
        return False

    def _patched():
        weights = np.frombuffer(DEFAULT_YUNET_MODEL.read_bytes(), dtype=np.uint8)
        return cv2.FaceDetectorYN.create(
            "onnx", weights, np.empty(0, dtype=np.uint8), (320, 320), 0.50, 0.3, 100
        )

    AUTOCROP._load_yunet = _patched
    AUTOCROP._model = None
    return bool(AUTOCROP._yunet())


def _rss_mb() -> float:
    if psutil is not None:
        return float(psutil.Process(os.getpid()).memory_info().rss) / (1024 * 1024)
    return 0.0


class AutocropEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.yunet_ok = _setup_yunet()
        cls.real_batches = (
            _load_real_batches(DEFAULT_SAMPLES_DIR, batches_per_clip=2)
            if (cv2 is not None and DEFAULT_SAMPLES_DIR.is_dir())
            else []
        )

    def setUp(self):
        self.assertIsNotNone(
            SAVED_RS,
            f"Rust extension must be loaded for equivalence tests (fallback={getattr(AUTOCROP, '_fallback_reason', None)})",
        )

    def _assert_detect_pair(self, label, frames, **kwargs):
        with _backend(False):
            py_rect, py_conf = AUTOCROP.detect(frames, **kwargs)
        with _backend(True):
            rs_rect, rs_conf = AUTOCROP.detect(frames, **kwargs)

        MAX_DIFFS["pairs"] += 1
        self.assertEqual(py_rect is None, rs_rect is None, f"{label}: py={py_rect} rs={rs_rect}")
        conf_diff = abs(float(py_conf) - float(rs_conf))
        MAX_DIFFS["conf"] = max(MAX_DIFFS["conf"], conf_diff)
        self.assertLessEqual(conf_diff, CONF_TOL, f"{label}: conf py={py_conf} rs={rs_conf}")
        if py_rect is not None:
            rect_diff = max(abs(a - b) for a, b in zip(py_rect, rs_rect))
            MAX_DIFFS["rect"] = max(MAX_DIFFS["rect"], rect_diff)
            self.assertLessEqual(rect_diff, RECT_TOL, f"{label}: rect py={py_rect} rs={rs_rect}")
        return (py_rect, py_conf), (rs_rect, rs_conf)

    def _assert_tuple_close(self, label, a, b, tol=1e-5):
        if a is None or b is None:
            self.assertEqual(a, b, label)
            return
        self.assertEqual(len(a), len(b), label)
        for av, bv in zip(a, b):
            if math.isnan(av) and math.isnan(bv):
                continue
            self.assertAlmostEqual(av, bv, delta=tol, msg=f"{label}: {a} vs {b}")

    def test_normal_inset_windows_1_1_4_3_16_9(self):
        cases = [
            ("square_left", (0, 180, 160, 160), [(110.0, 72.0, 34.0, 42.0)]),
            ("ratio_4_3_left", (0, 230, 130, 97), [(110.0, 60.0, 34.0, 42.0)]),
            ("ratio_16_9_left", (0, 217, 169, 95), [(110.0, 60.0, 34.0, 42.0)]),
            ("ratio_16_9_right", (832, 208, 128, 72), [(110.0, 60.0, 34.0, 42.0)]),
            ("ratio_16_9_bottom", (212, 461, 140, 79), [(110.0, 60.0, 34.0, 42.0)]),
            ("ratio_16_9_top", (300, 0, 160, 90), [(110.0, 60.0, 34.0, 42.0)]),
        ]
        for name, win, face in cases:
            with self.subTest(case=name):
                frame = _picture(960, 540, win)
                frames = [frame, frame.copy(), frame.copy()]
                with mock.patch.object(AUTOCROP, "_faces", return_value=face):
                    self._assert_detect_pair(f"inset:{name}", frames, inset_only=True)
                wx, wy, ww, wh = win
                full_face = [(wx + ww * 0.45, wy + wh * 0.30, ww * 0.22, wh * 0.35)]
                moved = []
                for k in range(3):
                    f = _picture(960, 540, win)
                    bx = 400 + k * 40 if wx < 300 else 100 + k * 40
                    f[360:460, bx:bx + 35] = 155
                    moved.append(f)
                with mock.patch.object(AUTOCROP, "_faces", return_value=full_face):
                    self._assert_detect_pair(f"general:{name}", moved, inset_only=False)

    def test_real_12_clips_inset_and_general(self):
        if not self.yunet_ok or not self.real_batches:
            self.skipTest("Real clips or host YuNet model unavailable")
        self.assertGreaterEqual(len(self.real_batches), 12)
        inset_hits = 0
        general_hits = 0
        for name, frames in self.real_batches:
            (py_r, _), _ = self._assert_detect_pair(f"real_inset:{name}", frames, inset_only=True)
            inset_hits += int(py_r is not None)
            (py_g, _), _ = self._assert_detect_pair(f"real_general:{name}", frames, inset_only=False)
            general_hits += int(py_g is not None)
        print(
            f"\n[Real 12-clip Parity] batches={len(self.real_batches)} "
            f"inset_hits={inset_hits}/{len(self.real_batches)} "
            f"general_hits={general_hits}/{len(self.real_batches)}"
        )

    def test_degenerate_inputs_no_face_single_frame_rgb_mismatched(self):
        flat = np.full((540, 960), 24, dtype=np.uint8)
        frame = _picture(960, 540, (0, 217, 169, 95))
        rgb = np.stack([frame, frame, frame], axis=2)
        mismatched = [frame, frame[:500, :900], frame[:520, :940]]
        f64 = frame.astype(np.float64)
        i32 = frame.astype(np.int32)

        with mock.patch.object(AUTOCROP, "_faces", return_value=[]):
            for inset_only in (True, False):
                self._assert_detect_pair(f"flat:{inset_only}", [flat] * 3, inset_only=inset_only)
                self._assert_detect_pair(f"single:{inset_only}", [frame], inset_only=inset_only)
                self._assert_detect_pair(f"faces_off:{inset_only}", [frame] * 3, faces=False, inset_only=inset_only)
                self._assert_detect_pair(f"empty:{inset_only}", [], inset_only=inset_only)
                self._assert_detect_pair(f"nones:{inset_only}", [None, None], inset_only=inset_only)

        face = [(110.0, 60.0, 34.0, 42.0)]
        with mock.patch.object(AUTOCROP, "_faces", return_value=face):
            for inset_only in (True, False):
                self._assert_detect_pair(f"rgb:{inset_only}", [rgb] * 3, inset_only=inset_only)
                self._assert_detect_pair(f"mismatched:{inset_only}", mismatched, inset_only=inset_only)
                self._assert_detect_pair(f"f64:{inset_only}", [f64] * 3, inset_only=inset_only)
                self._assert_detect_pair(f"i32:{inset_only}", [i32] * 3, inset_only=inset_only)

    def test_inset_anchor_head_turn_and_rejects(self):
        frame = _picture(960, 540, (0, 216, 160, 90))
        saved = (0.0, 216 / 540, 160 / 960, 90 / 540)
        bg_u8 = AUTOCROP.inset_background(frame, saved)
        bg_f32 = AUTOCROP.inset_background(frame.astype(np.float32), saved)
        np.testing.assert_allclose(bg_u8, bg_f32, atol=1e-5)
        anchor = (saved, bg_u8)
        changed = _picture(960, 540, (0, 216, 160, 90), level=100)
        with mock.patch.object(AUTOCROP, "_faces", return_value=[]):
            (py_hit, _), _ = self._assert_detect_pair("anchor_hit", [frame] * 3, inset_only=True, anchor=anchor)
            self.assertEqual(py_hit, saved)
            (py_ref, _), _ = self._assert_detect_pair(
                "anchor_ref_reject", [frame] * 3, reference=frame, inset_only=True, anchor=anchor
            )
            self.assertIsNone(py_ref)
            (py_chg, _), _ = self._assert_detect_pair(
                "anchor_bg_reject", [changed] * 3, inset_only=True, anchor=anchor
            )
            self.assertIsNone(py_chg)

    def test_reference_excludes_shared_camera(self):
        frame = _picture(960, 540, (832, 208, 128, 72))
        diff_ref = np.full_like(frame, 10)
        with mock.patch.object(AUTOCROP, "_faces", return_value=[(104.0, 60.0, 30.0, 41.0)]):
            (py_in, _), _ = self._assert_detect_pair("ref_inset_same", [frame] * 3, reference=frame, inset_only=True)
            self.assertIsNone(py_in)
            (py_ok, _), _ = self._assert_detect_pair("ref_inset_diff", [frame] * 3, reference=diff_ref, inset_only=True)
            self.assertIsNotNone(py_ok)

        gen = _picture(960, 540, (350, 410, 180, 110))
        with mock.patch.object(AUTOCROP, "_model", mock.Mock()), \
                mock.patch.object(AUTOCROP, "_faces", return_value=[(430.0, 450.0, 31.0, 36.0)]):
            (py_g, _), _ = self._assert_detect_pair("ref_general_same", [gen] * 3, reference=gen, inset_only=False)
            self.assertIsNone(py_g)

    def test_edge_hugging_and_size_limits(self):
        windows = [
            ("left_edge", (0, 200, 160, 120)),
            ("right_edge", (800, 200, 160, 120)),
            ("top_edge", (380, 0, 180, 110)),
            ("bottom_edge", (380, 430, 180, 110)),
            ("corner_tl", (0, 0, 160, 120)),
            ("corner_br", (800, 420, 160, 120)),
            ("near_min", (300, 200, round(960 * AUTOCROP.MIN_WIDTH), round(540 * AUTOCROP.MIN_HEIGHT))),
            ("near_max", (100, 40, round(960 * AUTOCROP.MAX_WIDTH), round(540 * AUTOCROP.MAX_HEIGHT))),
        ]
        for name, win in windows:
            with self.subTest(edge=name):
                frame = _picture(960, 540, win)
                wx, wy, ww, wh = win
                face = [(wx + ww * 0.45, wy + wh * 0.30, max(16.0, ww * 0.20), max(16.0, wh * 0.30))]
                with mock.patch.object(AUTOCROP, "_faces", return_value=face):
                    self._assert_detect_pair(f"edge_general:{name}", [frame] * 3, inset_only=False)
                    self._assert_detect_pair(f"edge_inset:{name}", [frame] * 3, inset_only=True)

    def test_all_15_rust_functions_direct_parity(self):
        rs = SAVED_RS
        frame_u8 = _picture(960, 540, (0, 217, 169, 95))
        frame_f32 = frame_u8.astype(np.float32)
        frame_f_order = np.asfortranarray(frame_f32)
        frame_neg = frame_f32[::-1, ::-1]
        frame2 = _picture(960, 540, (0, 217, 169, 95), level=188)
        frame2[320:460, 400:520] = 170
        frame3 = _picture(960, 540, (0, 217, 169, 95), level=192)
        frame3[320:460, 440:560] = 170
        rect = (0.0, 217 / 540, 169 / 960, 95 / 540)

        # 1. clamp
        for sample in [
            None,
            (-0.4, -0.2, 1.6, 1.4),
            [0.1, 0.2, 0.3, 0.4],
            np.array([0.1, 0.2, 0.01, 0.01], dtype=np.float32),
            ("0.1", "0.2", "0.3", "0.4"),
            (0.1, 0.2),
            (float("nan"), 0.2, 0.3, 0.4),
            ("bad", 0.2, 0.3, 0.4),
            (0.4, 0.4, 0.0, 0.3),
        ]:
            with _backend(False):
                py_val = AUTOCROP.clamp(sample)
            rs_val = rs.clamp(sample)
            self._assert_tuple_close(f"clamp({sample!r})", py_val, rs_val, tol=1e-12)

        # 2. overlap
        for a, b in [
            ((0.0, 0.0, 0.2, 0.2), (0.1, 0.1, 0.2, 0.2)),
            ((0.0, 0.0, 0.2, 0.2), (0.5, 0.5, 0.2, 0.2)),
            ((0.0, 0.0, 0.2, 0.2), (0.2, 0.0, 0.2, 0.2)),
            ((0.1, 0.1, 0.3, 0.4), (0.1, 0.1, 0.3, 0.4)),
            ((0.1, 0.1, 0.0, 0.4), (0.1, 0.1, 0.3, 0.4)),
        ]:
            with _backend(False):
                self.assertAlmostEqual(AUTOCROP._overlap(a, b), rs.overlap(a, b), delta=1e-12)

        # 3. nearby
        for a, b in [
            ((10.0, 10.0, 30.0, 40.0), (14.0, 12.0, 32.0, 42.0)),
            ((10.0, 10.0, 30.0, 40.0), (200.0, 200.0, 30.0, 40.0)),
            ((10.0, 10.0, 30.0, 30.0), (10.0, 10.0, 60.0, 60.0)),
            ((10.0, 10.0, 30.0, 30.0), (10.0, 10.0, 61.0, 61.0)),
            ((0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 10.0, 10.0)),
        ]:
            with _backend(False):
                self.assertEqual(AUTOCROP._nearby(a, b), rs.nearby(a, b))

        # 4. merge_boxes
        boxes = [
            (10.0, 10.0, 30.0, 30.0),
            (12.0, 12.0, 28.0, 28.0),
            (200.0, 200.0, 40.0, 40.0),
            (205.0, 202.0, 38.0, 38.0),
        ]
        for sample_boxes in ([], boxes[:1], boxes):
            with _backend(False):
                py_m = AUTOCROP._merge(sample_boxes)
            rs_m = rs.merge_boxes(sample_boxes)
            self.assertEqual(len(py_m), len(rs_m))
            for pm, rm in zip(py_m, rs_m):
                self._assert_tuple_close("merge_boxes", pm, rm, tol=1e-12)

        # 5. seed
        for face, facing, aspect in [
            ((100.0, 100.0, 30.0, 30.0), 2.4, 16 / 9),
            ((930.0, 10.0, 30.0, 30.0), 3.6, 1.3),
            ((10.0, 10.0, 150.0, 150.0), 3.6, 16 / 9),
            ((10.0, 10.0, 1.0, 20.0), 2.4, 1.0),
        ]:
            with _backend(False):
                py_s = AUTOCROP._seed(face, facing, aspect, 960.0, 540.0)
            self._assert_tuple_close("seed", py_s, rs.seed(face, facing, aspect, 960.0, 540.0), tol=1e-12)

        # 6. widen
        for sample_r, grow in [(rect, 0.06), ((0.2, 0.2, 0.60, 0.75), 0.10)]:
            with _backend(False):
                py_w = AUTOCROP._widen(sample_r, grow)
            self._assert_tuple_close("widen", py_w, rs.widen(sample_r, grow), tol=1e-12)

        # 7. edge_windows (u8, f32, Fortran, neg-stride, flat, real if available)
        ew_inputs = [frame_u8, frame_f32, frame_f_order, frame_neg, np.full((540, 960), 24, dtype=np.uint8)]
        if self.real_batches:
            ew_inputs.append(self.real_batches[0][1][0])
        for arr in ew_inputs:
            for tr in (False, True):
                with _backend(False):
                    py_ew = AUTOCROP._edge_windows(arr.astype(np.float32), tr)
                rs_ew = rs.edge_windows(arr, tr)
                self.assertEqual(len(py_ew), len(rs_ew), f"edge_windows len tr={tr} shape={arr.shape}")
                for (ps, pr), (rs_s, rs_r) in zip(py_ew, rs_ew):
                    self.assertAlmostEqual(ps, rs_s, delta=1e-4)
                    self._assert_tuple_close("edge_windows.rect", pr, rs_r, tol=1e-6)

        # 8. inset_edge_windows
        for frames in ([frame_u8, frame2, frame3], [frame_f32, frame2.astype(np.float32)], [frame_f_order, frame_neg]):
            mean = np.mean([f.astype(np.float32) for f in frames], axis=0)
            with _backend(False):
                py_iew = AUTOCROP._edge_windows(mean, False) + AUTOCROP._edge_windows(mean, True)
            rs_iew = rs.inset_edge_windows(frames)
            self.assertEqual(len(py_iew), len(rs_iew))
            for (ps, pr), (rs_s, rs_r) in zip(py_iew, rs_iew):
                self.assertAlmostEqual(ps, rs_s, delta=1e-4)
                self._assert_tuple_close("inset_edge_windows.rect", pr, rs_r, tol=1e-6)

        # 9. inset_region_check
        white = _picture(960, 540, (0, 217, 169, 95), level=250)
        for last, ref in [(frame_u8, frame_u8), (frame_u8, np.full_like(frame_u8, 10)), (frame_u8, None), (white, None)]:
            region = AUTOCROP._region(last, rect)
            py_shared = ref is not None and ref.shape == last.shape and float(np.abs(ref[region].astype(np.float32) - last[region].astype(np.float32)).mean()) < 9.0
            py_white = float(np.mean(last[region].astype(np.float32) >= 237.0)) > 0.36
            self.assertEqual(rs.inset_region_check(last, ref, rect), (py_shared, py_white))

        # 10. region_mean_f32
        region = AUTOCROP._region(frame_u8, rect)
        expected = np.mean([f[region].astype(np.float32) for f in (frame_u8, frame2, frame3)], axis=0)
        h, w, buf = rs.region_mean_f32([frame_u8, frame2, frame3], rect)
        self.assertEqual((h, w), expected.shape)
        got = np.frombuffer(buf, dtype="<f4").reshape(h, w)
        np.testing.assert_allclose(got, expected, atol=1e-5)

        # 11. border_score
        for r in ((0.1, 0.1, 0.2, 0.2), rect, (0.0, 0.0, 0.2, 0.2), (0.0, 0.0, 0.99, 0.99)):
            with _backend(False):
                py_bs = AUTOCROP._border_score(frame_f32, r)
            self.assertAlmostEqual(py_bs, rs.border_score(frame_u8, r), delta=1e-4)
            self.assertAlmostEqual(py_bs, rs.border_score(frame_f_order, r), delta=1e-4)

        # 12. stillness
        motion = np.abs(frame_f32 - frame3.astype(np.float32))
        for r in (rect, (0.4, 0.55, 0.2, 0.3)):
            with _backend(False):
                py_st = AUTOCROP._stillness(motion, r)
            self.assertAlmostEqual(py_st, rs.stillness(motion, r), delta=1e-5)
        zero_motion = np.zeros_like(motion)
        with _backend(False):
            self.assertAlmostEqual(AUTOCROP._stillness(zero_motion, rect), rs.stillness(zero_motion, rect), delta=1e-5)

        # 13. snap
        loose = (0.02, 225 / 540, 150 / 960, 80 / 540)
        flat = np.full((540, 960), 40, dtype=np.uint8)
        for img, r, tol in [(frame_f32, loose, 0.05), (flat.astype(np.float32), (0.2, 0.2, 0.4, 0.4), 0.03), (frame_f32, None, 0.03)]:
            with _backend(False):
                py_sn = AUTOCROP.snap(img, r, tolerance=tol)
            self._assert_tuple_close("snap", py_sn, rs.snap(img, r, tol), tol=1e-6)

        # 14. camera_edges
        title_frame = frame_f32.copy()
        title_frame[312:332, :169] = 10.0
        for img in (frame_f32, title_frame, np.full((540, 960), 40.0, dtype=np.float32)):
            with _backend(False):
                py_ce = AUTOCROP._camera_edges(img, rect)
            self._assert_tuple_close("camera_edges", py_ce, rs.camera_edges(img, rect), tol=1e-6)

        # 15. select_general_crop
        steady = [(60.0, 232.0, 32.0, 36.0)]
        prep = [frame_f32, frame2.astype(np.float32), frame3.astype(np.float32)]
        with _backend(False):
            with mock.patch.object(
                AUTOCROP, "_face_clusters", return_value=[{"box": steady[0], "frames": 3}]
            ):
                py_rect, _ = AUTOCROP.detect(prep, inset_only=False)
        rs_sel = rs.select_general_crop(prep, steady)
        if py_rect is None:
            self.assertIsNone(rs_sel)
        else:
            self.assertIsNotNone(rs_sel)
            self.assertEqual(rs_sel[0], 0)
            self._assert_tuple_close("select_general_crop", py_rect, rs_sel[1], tol=RECT_TOL)

    def test_stability_1000_calls_and_4_thread_stress(self):
        inset_frame = _picture(960, 540, (0, 217, 169, 95))
        gen_frames = []
        for k in range(3):
            f = _picture(960, 540, (600, 140, 240, 135))
            f[360:460, 100 + k * 40:140 + k * 40] = 155
            gen_frames.append(f)

        inset_face = [(110.0, 60.0, 34.0, 42.0)]
        general_face = [(680.0, 175.0, 48.0, 50.0)]

        def _mock_faces(img, **_kw):
            return inset_face if img.shape[1] == 320 else general_face

        # Use new= instead of side_effect= so MagicMock.call_args_list does not retain frame arrays.
        with mock.patch.object(AUTOCROP, "_faces", new=_mock_faces):
            for _ in range(40):
                AUTOCROP.detect([inset_frame] * 3, inset_only=True)
                AUTOCROP.detect(gen_frames, inset_only=False)
        rss_start = _rss_mb()

        with mock.patch.object(AUTOCROP, "_faces", new=_mock_faces):
            for i in range(1000):
                if i % 2 == 0:
                    rect, conf = AUTOCROP.detect([inset_frame] * 3, inset_only=True)
                    self.assertIsNotNone(rect)
                    self.assertGreaterEqual(conf, 2 / 3)
                else:
                    rect, conf = AUTOCROP.detect(gen_frames, inset_only=False)
                    self.assertIsNotNone(rect)
                    self.assertEqual(conf, 1.0)
        rss_end = _rss_mb()
        if psutil is not None:
            delta = rss_end - rss_start
            self.assertLess(delta, 8.0, f"RSS grew by {delta:.2f} MiB over 1000 calls")
            print(f"\n[Stability 1000 calls] RSS {rss_start:.1f} -> {rss_end:.1f} MiB (delta={delta:+.2f} MiB)")

        # 4-thread concurrent stress test mixing inset_only=True/False.
        def worker(tid: int):
            hits = 0
            for j in range(50):
                if (tid + j) % 2 == 0:
                    r, c = AUTOCROP.detect([inset_frame] * 3, inset_only=True)
                    if r is None or c < 2 / 3:
                        raise AssertionError(f"thread {tid} unexpected inset result: {(r, c)}")
                    hits += 1
                else:
                    r, c = AUTOCROP.detect(gen_frames, inset_only=False)
                    if r is None or c != 1.0:
                        raise AssertionError(f"thread {tid} unexpected general result: {(r, c)}")
            return hits

        with mock.patch.object(AUTOCROP, "_faces", new=_mock_faces):
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                totals = list(pool.map(worker, range(4)))
        self.assertEqual(sum(totals), 100)

    def _verify_fallback_dir(self, target_dir: Path, label: str):
        for pyd in target_dir.glob("_autocrop_rs*.pyd"):
            pyd.unlink()
        for so in target_dir.glob("_autocrop_rs*.so"):
            so.unlink()
        autocrop_py = target_dir / "autocrop.py"
        self.assertTrue(autocrop_py.is_file(), f"{label}: missing autocrop.py")

        script = (
            "import importlib.util, json, logging, sys\n"
            "import numpy as np\n"
            "records = []\n"
            "class H(logging.Handler):\n"
            "    def emit(self, r): records.append((r.levelno, r.getMessage()))\n"
            "logging.getLogger().addHandler(H())\n"
            "logging.getLogger().setLevel(logging.WARNING)\n"
            f"spec = importlib.util.spec_from_file_location('fb_autocrop', r'{autocrop_py}')\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "sys.modules[spec.name] = mod\n"
            "spec.loader.exec_module(mod)\n"
            "f = np.full((540, 960), 28, dtype=np.uint8)\n"
            "f[217:312, 0:169] = 190\n"
            "mod._faces = lambda *a, **k: [(110.0, 60.0, 34.0, 42.0)]\n"
            "rect, conf = mod.detect([f, f.copy(), f.copy()], inset_only=True)\n"
            "sys.stderr.write('JSON:' + json.dumps({\n"
            "    'backend': getattr(mod, 'BACKEND', None),\n"
            "    'rs_is_none': getattr(mod, '_rs', None) is None,\n"
            "    'fallback_reason': getattr(mod, '_fallback_reason', None),\n"
            "    'warnings': [m for lvl, m in records if lvl >= logging.WARNING],\n"
            "    'rect': list(rect) if rect is not None else None,\n"
            "    'conf': conf,\n"
            "}))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"{label}: rc={proc.returncode} stderr={proc.stderr}")
        self.assertEqual(proc.stdout, "", f"{label}: unexpected stdout print spam: {proc.stdout!r}")
        marker = "JSON:"
        self.assertIn(marker, proc.stderr, f"{label}: missing JSON marker in stderr={proc.stderr!r}")
        import json
        payload = json.loads(proc.stderr.split(marker, 1)[1])
        self.assertEqual(payload["backend"], "python", label)
        self.assertTrue(payload["rs_is_none"], label)
        self.assertTrue(payload["fallback_reason"], label)
        self.assertTrue(payload["warnings"], f"{label}: expected logging warning on fallback")
        self.assertIsNotNone(payload["rect"], label)
        self.assertGreaterEqual(payload["conf"], 2 / 3, label)

        # Match reference Python output on identical input.
        frame = _picture(960, 540, (0, 217, 169, 95))
        with _backend(False):
            with mock.patch.object(AUTOCROP, "_faces", return_value=[(110.0, 60.0, 34.0, 42.0)]):
                ref_rect, ref_conf = AUTOCROP.detect([frame] * 3, inset_only=True)
        self._assert_tuple_close(f"{label}:rect", ref_rect, tuple(payload["rect"]), tol=RECT_TOL)
        self.assertAlmostEqual(ref_conf, payload["conf"], delta=CONF_TOL)

    def test_fallback_without_pyd_temp_copy_and_fresh_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy_dir = Path(tmp) / "match_sync_copy"
            shutil.copytree(
                PLUGIN_DIR,
                copy_dir,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            self._verify_fallback_dir(copy_dir, "temp_copy")

            if DIST_ZIP.is_file():
                unzip_dir = Path(tmp) / "fresh_zip"
                with zipfile.ZipFile(DIST_ZIP, "r") as zf:
                    zf.extractall(unzip_dir)
                candidates = list(unzip_dir.rglob("autocrop.py"))
                self.assertTrue(candidates, f"autocrop.py not found in {DIST_ZIP}")
                self._verify_fallback_dir(candidates[0].parent, f"fresh_zip({DIST_ZIP.name})")


if __name__ == "__main__":
    unittest.main()

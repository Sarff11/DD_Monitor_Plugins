"""Paired benchmark harness for plugins/match_sync/autocrop.py (Python vs Rust A2).

Measures uninstrumented detect() latency, speedup (Py/Rs), CPU utilization,
CPU-ms/detect, peak RSS, tracemalloc peak, hit agreement on real match-camera
clips plus synthetic 960x540 batches, and an instrumented exclusive-time
breakdown separating compute, cv2.resize, cv2.cvtColor, and YuNet inference.

Usage:
    py -3.11 tests/bench_match_sync_autocrop.py --backend both --runs 5
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import importlib.util
import json
import os
import platform
import statistics
import sys
import time
import tracemalloc
from collections import defaultdict
from ctypes import wintypes
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import psutil
except ImportError:  # pragma: no cover - optional fallback below
    psutil = None

ROOT = Path(__file__).resolve().parents[1]
AUTOCROP_PATH = ROOT / "plugins" / "match_sync" / "autocrop.py"
DEFAULT_SAMPLES_DIR = Path(r"E:\codex工作区\work\match-camera-samples")
DEFAULT_YUNET_MODEL = Path(
    r"E:\DDMonitorCE\_internal\ddm\assets\cover-focus\face_detection_yunet_2023mar.onnx"
)

FRAME_W = 960
FRAME_H = 540


def load_autocrop_module():
    """Load autocrop.py via importlib.util.spec_from_file_location like tests do."""
    spec = importlib.util.spec_from_file_location("match_sync_autocrop_bench", AUTOCROP_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def configure_yunet(autocrop_mod, model_path: Path) -> None:
    """Monkeypatch autocrop._load_yunet to load the host ONNX model without copying."""
    resolved = model_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"YuNet model not found: {resolved}")

    def _patched_load_yunet():
        weights = np.frombuffer(resolved.read_bytes(), dtype=np.uint8)
        return cv2.FaceDetectorYN.create(
            "onnx",
            weights,
            np.empty(0, dtype=np.uint8),
            (320, 320),
            0.50,
            0.3,
            100,
        )

    autocrop_mod._load_yunet = _patched_load_yunet
    autocrop_mod._model = None
    detector = autocrop_mod._yunet()
    if not detector:
        raise RuntimeError(f"Failed to initialize YuNet detector from {resolved}")


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def memory_snapshot_mb() -> dict[str, float]:
    """Return current RSS and OS peak working set in MiB."""
    if psutil is not None:
        info = psutil.Process(os.getpid()).memory_info()
        rss = float(info.rss) / (1024 * 1024)
        peak = float(getattr(info, "peak_wset", info.rss)) / (1024 * 1024)
        return {"rss_mb": rss, "peak_rss_mb": peak}
    if os.name == "nt":
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return {
                "rss_mb": float(counters.WorkingSetSize) / (1024 * 1024),
                "peak_rss_mb": float(counters.PeakWorkingSetSize) / (1024 * 1024),
            }
    return {"rss_mb": 0.0, "peak_rss_mb": 0.0}


def _to_gray_960x540(frame_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    if gray.shape[1] != FRAME_W or gray.shape[0] != FRAME_H:
        interp = cv2.INTER_AREA if gray.shape[1] > FRAME_W else cv2.INTER_LINEAR
        gray = cv2.resize(gray, (FRAME_W, FRAME_H), interpolation=interp)
    return np.ascontiguousarray(gray, dtype=np.uint8)


def extract_real_batches(samples_dir: Path, batches_per_clip: int = 2) -> list[dict[str, Any]]:
    """Decode 1-2 representative 3-frame grayscale 960x540 groups per .mp4 clip (~150ms apart)."""
    if not samples_dir.is_dir():
        raise FileNotFoundError(f"Samples directory not found: {samples_dir}")
    clips = sorted(samples_dir.glob("*.mp4"))
    if not clips:
        raise FileNotFoundError(f"No .mp4 files found in {samples_dir}")

    batches: list[dict[str, Any]] = []
    for clip in clips:
        cap = cv2.VideoCapture(str(clip))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open clip: {clip}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        decoded: list[tuple[float, np.ndarray]] = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            decoded.append((pos_ms, frame))
        cap.release()

        if len(decoded) < 3:
            raise RuntimeError(f"Clip too short (<3 frames): {clip} ({len(decoded)})")
        step = max(1, int(round(0.15 * fps)))
        if 2 * step >= len(decoded):
            step = max(1, (len(decoded) - 1) // 2)
        max_start = len(decoded) - 1 - 2 * step

        if batches_per_clip <= 1 or max_start <= 0:
            starts = [max(0, max_start // 2)]
        else:
            fracs = [0.20 + 0.45 * i / (batches_per_clip - 1) for i in range(batches_per_clip)]
            starts = sorted({min(max_start, max(0, int(round(max_start * f)))) for f in fracs})

        for idx, start in enumerate(starts):
            indices = [start, start + step, start + 2 * step]
            frames = [_to_gray_960x540(decoded[i][1]) for i in indices]
            ts_ms = [round(decoded[i][0], 1) for i in indices]
            batches.append({
                "name": f"{clip.stem}#{idx}",
                "kind": "real",
                "clip": clip.stem,
                "frame_indices": indices,
                "timestamps_ms": ts_ms,
                "frames": frames,
                "reference": None,
                "anchor": None,
            })
    return batches


def _picture(window: tuple[int, int, int, int], level: int = 190, bg: int = 28) -> np.ndarray:
    frame = np.full((FRAME_H, FRAME_W), bg, dtype=np.uint8)
    x, y, w, h = window
    frame[y:y + h, x:x + w] = level
    return frame


def build_synthetic_batches(autocrop_mod) -> list[dict[str, Any]]:
    """Create deterministic 960x540 uint8 synthetic batches covering key paths."""
    square = _picture((0, 180, 160, 160))
    ratio_4_3 = _picture((0, 230, 130, 97))
    ratio_16_9 = _picture((0, 217, 169, 95))
    flat = np.full((FRAME_H, FRAME_W), 24, dtype=np.uint8)

    anchor_win = (0, 216, 160, 90)
    anchor_frame = _picture(anchor_win)
    saved = (0.0, anchor_win[1] / FRAME_H, anchor_win[2] / FRAME_W, anchor_win[3] / FRAME_H)
    anchor = (saved, autocrop_mod.inset_background(anchor_frame, saved))

    ref_frame = _picture((832, 208, 128, 72))

    gen_frames = []
    for k in range(3):
        f = _picture((600, 140, 240, 135), level=200, bg=30)
        bar_x = 120 + k * 60
        f[80:420, bar_x:bar_x + 40] = 150
        gen_frames.append(f)

    return [
        {
            "name": "syn_inset_square",
            "kind": "synthetic",
            "clip": "synthetic",
            "frames": [square, square.copy(), square.copy()],
            "reference": None,
            "anchor": None,
        },
        {
            "name": "syn_inset_4_3",
            "kind": "synthetic",
            "clip": "synthetic",
            "frames": [ratio_4_3, ratio_4_3.copy(), ratio_4_3.copy()],
            "reference": None,
            "anchor": None,
        },
        {
            "name": "syn_inset_16_9",
            "kind": "synthetic",
            "clip": "synthetic",
            "frames": [ratio_16_9, ratio_16_9.copy(), ratio_16_9.copy()],
            "reference": None,
            "anchor": None,
        },
        {
            "name": "syn_flat_no_face",
            "kind": "synthetic",
            "clip": "synthetic",
            "frames": [flat, flat.copy(), flat.copy()],
            "reference": None,
            "anchor": None,
        },
        {
            "name": "syn_anchor_hit",
            "kind": "synthetic",
            "clip": "synthetic",
            "frames": [anchor_frame, anchor_frame.copy(), anchor_frame.copy()],
            "reference": None,
            "anchor": anchor,
        },
        {
            "name": "syn_reference_match",
            "kind": "synthetic",
            "clip": "synthetic",
            "frames": [ref_frame, ref_frame.copy(), ref_frame.copy()],
            "reference": ref_frame,
            "anchor": None,
        },
        {
            "name": "syn_general_face_cam",
            "kind": "synthetic",
            "clip": "synthetic",
            "frames": gen_frames,
            "reference": None,
            "anchor": None,
        },
    ]


def summarize_ms(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "min": 0.0, "p50": 0.0, "mean": 0.0, "p95": 0.0, "max": 0.0}
    ordered = sorted(values)
    pos = 0.95 * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    p95 = ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)
    return {
        "count": len(ordered),
        "min": ordered[0],
        "p50": statistics.median(ordered),
        "mean": statistics.fmean(ordered),
        "p95": p95,
        "max": ordered[-1],
    }


def _call_detect(autocrop_mod, batch: dict[str, Any], inset_only: bool):
    return autocrop_mod.detect(
        batch["frames"],
        faces=True,
        reference=batch["reference"],
        inset_only=inset_only,
        anchor=batch["anchor"],
    )


@contextlib.contextmanager
def _select_backend(autocrop_mod, backend: str, saved_rs):
    """Toggle autocrop._rs temporarily without losing the loaded native handle."""
    prev_rs = getattr(autocrop_mod, "_rs", None)
    prev_backend = getattr(autocrop_mod, "BACKEND", None)
    try:
        if backend == "python":
            if hasattr(autocrop_mod, "_rs"):
                autocrop_mod._rs = None
            if hasattr(autocrop_mod, "BACKEND"):
                autocrop_mod.BACKEND = "python"
        elif backend == "rust":
            if saved_rs is None:
                raise RuntimeError("Rust backend (_autocrop_rs) is unavailable")
            autocrop_mod._rs = saved_rs
            if hasattr(autocrop_mod, "BACKEND"):
                autocrop_mod.BACKEND = "rust"
        else:
            raise ValueError(f"Unknown backend: {backend}")
        yield
    finally:
        if hasattr(autocrop_mod, "_rs"):
            autocrop_mod._rs = prev_rs
        if prev_backend is not None and hasattr(autocrop_mod, "BACKEND"):
            autocrop_mod.BACKEND = prev_backend


def _empty_accum(backend: str, inset_only: bool, runs: int) -> dict[str, Any]:
    return {
        "backend": backend,
        "runs": runs,
        "inset_only": inset_only,
        "all_ms": [],
        "real_ms": [],
        "syn_ms": [],
        "total_cpu_ms": 0.0,
        "total_wall_ms": 0.0,
        "real_cpu_ms": 0.0,
        "real_wall_ms": 0.0,
        "real_hits": 0,
        "real_total": 0,
        "syn_hits": 0,
        "syn_total": 0,
        "per_batch": {},
    }


def _finalize_accum(acc: dict[str, Any], mem_before: dict[str, float], mem_after: dict[str, float], tm_peak_kb: float) -> dict[str, Any]:
    all_n = len(acc["all_ms"]) or 1
    real_n = len(acc["real_ms"]) or 1
    cpu_pct = (acc["total_cpu_ms"] / acc["total_wall_ms"] * 100.0) if acc["total_wall_ms"] > 0 else 0.0
    real_cpu_pct = (acc["real_cpu_ms"] / acc["real_wall_ms"] * 100.0) if acc["real_wall_ms"] > 0 else 0.0
    return {
        "backend": acc["backend"],
        "runs": acc["runs"],
        "inset_only": acc["inset_only"],
        "all_ms": summarize_ms(acc["all_ms"]),
        "real_ms": summarize_ms(acc["real_ms"]),
        "syn_ms": summarize_ms(acc["syn_ms"]),
        "total_wall_ms": acc["total_wall_ms"],
        "total_cpu_ms": acc["total_cpu_ms"],
        "cpu_util_pct": cpu_pct,
        "cpu_ms_per_detect": acc["total_cpu_ms"] / all_n,
        "real_cpu_util_pct": real_cpu_pct,
        "real_cpu_ms_per_detect": acc["real_cpu_ms"] / real_n,
        "mem_before": mem_before,
        "mem_after": mem_after,
        "tracemalloc_peak_kb": tm_peak_kb,
        "real_hits": acc["real_hits"],
        "real_total": acc["real_total"],
        "syn_hits": acc["syn_hits"],
        "syn_total": acc["syn_total"],
        "per_batch": acc["per_batch"],
    }


def run_uninstrumented_paired(
    autocrop_mod,
    batches: list[dict[str, Any]],
    inset_only: bool,
    runs: int,
    backends: list[str],
    saved_rs,
) -> dict[str, dict[str, Any]]:
    """Measure paired interleaved warm runs across requested backends."""
    real_first = next((b for b in batches if b["kind"] == "real"), batches[0])
    syn_first = next((b for b in batches if b["kind"] == "synthetic"), batches[-1])
    for name in backends:
        with _select_backend(autocrop_mod, name, saved_rs):
            _call_detect(autocrop_mod, real_first, inset_only)
            _call_detect(autocrop_mod, syn_first, inset_only)

    accums = {name: _empty_accum(name, inset_only, runs) for name in backends}
    mem_before = memory_snapshot_mb()

    for run_idx in range(runs):
        # Alternate execution order across rounds to cancel thermal/frequency drift.
        order = backends if (run_idx % 2 == 0) else list(reversed(backends))
        for batch in batches:
            for name in order:
                acc = accums[name]
                with _select_backend(autocrop_mod, name, saved_rs):
                    cpu0 = time.process_time()
                    t0 = time.perf_counter()
                    rect, conf = _call_detect(autocrop_mod, batch, inset_only)
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    cpu_ms = (time.process_time() - cpu0) * 1000.0

                acc["all_ms"].append(wall_ms)
                acc["total_wall_ms"] += wall_ms
                acc["total_cpu_ms"] += cpu_ms
                if batch["kind"] == "real":
                    acc["real_ms"].append(wall_ms)
                    acc["real_wall_ms"] += wall_ms
                    acc["real_cpu_ms"] += cpu_ms
                else:
                    acc["syn_ms"].append(wall_ms)

                if run_idx == 0:
                    hit = rect is not None
                    if batch["kind"] == "real":
                        acc["real_total"] += 1
                        acc["real_hits"] += int(hit)
                    else:
                        acc["syn_total"] += 1
                        acc["syn_hits"] += int(hit)
                    acc["per_batch"][batch["name"]] = {
                        "kind": batch["kind"],
                        "hit": hit,
                        "confidence": float(conf),
                        "rect": [float(v) for v in rect] if rect is not None else None,
                        "ms_runs": [],
                    }
                acc["per_batch"][batch["name"]]["ms_runs"].append(round(wall_ms, 3))

    mem_after = memory_snapshot_mb()

    # Separate tracemalloc pass so allocation tracking never slows latency numbers.
    tm_peaks: dict[str, float] = {}
    for name in backends:
        with _select_backend(autocrop_mod, name, saved_rs):
            tracemalloc.start()
            for batch in batches:
                _call_detect(autocrop_mod, batch, inset_only)
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            tm_peaks[name] = peak_bytes / 1024.0

    return {
        name: _finalize_accum(accums[name], mem_before, mem_after, tm_peaks[name])
        for name in backends
    }


def compare_outputs(py_res: dict[str, Any], rs_res: dict[str, Any]) -> dict[str, Any]:
    total = 0
    agree = 0
    max_rect_diff = 0.0
    max_conf_diff = 0.0
    mismatches: list[str] = []
    for name, p in py_res["per_batch"].items():
        r = rs_res["per_batch"][name]
        total += 1
        if p["hit"] != r["hit"]:
            mismatches.append(f"{name}: hit py={p['hit']} rs={r['hit']}")
            continue
        conf_diff = abs(p["confidence"] - r["confidence"])
        max_conf_diff = max(max_conf_diff, conf_diff)
        if p["rect"] is not None and r["rect"] is not None:
            rect_diff = max(abs(a - b) for a, b in zip(p["rect"], r["rect"]))
            max_rect_diff = max(max_rect_diff, rect_diff)
            if rect_diff <= 0.005 and conf_diff <= 0.01:
                agree += 1
            else:
                mismatches.append(f"{name}: rect_diff={rect_diff:.6f} conf_diff={conf_diff:.6f}")
        elif conf_diff <= 0.01:
            agree += 1
        else:
            mismatches.append(f"{name}: conf_diff={conf_diff:.6f}")
    return {
        "total": total,
        "agree": agree,
        "max_rect_diff": max_rect_diff,
        "max_conf_diff": max_conf_diff,
        "mismatches": mismatches,
    }


class _TimerState:
    """Exclusive-time call stack profiler (single-threaded inside _detector_lock)."""

    def __init__(self) -> None:
        self.stack: list[list[Any]] = []
        self.excl: dict[str, float] = defaultdict(float)
        self.incl: dict[str, float] = defaultdict(float)
        self.calls: dict[str, int] = defaultdict(int)

    def current_name(self) -> str | None:
        return self.stack[-1][0] if self.stack else None

    @contextlib.contextmanager
    def span(self, name: str):
        frame = [name, time.perf_counter(), 0.0]
        self.stack.append(frame)
        try:
            yield
        finally:
            elapsed = (time.perf_counter() - frame[1]) * 1000.0
            self.stack.pop()
            self.incl[name] += elapsed
            self.excl[name] += max(0.0, elapsed - frame[2])
            self.calls[name] += 1
            if self.stack:
                self.stack[-1][2] += elapsed

    def snapshot(self) -> dict[str, Any]:
        total = self.incl.get("detect_total", 0.0)
        rows = {}
        for name in sorted(self.excl, key=lambda k: self.excl[k], reverse=True):
            rows[name] = {
                "calls": self.calls[name],
                "excl_ms": self.excl[name],
                "incl_ms": self.incl[name],
                "pct_of_detect": (self.excl[name] / total * 100.0) if total > 0 else 0.0,
            }
        return {"total_ms": total, "excl_sum_ms": sum(self.excl.values()), "buckets": rows}


class _TimedYuNet:
    def __init__(self, inner, timer: _TimerState) -> None:
        self._inner = inner
        self._timer = timer

    def setInputSize(self, size):
        with self._timer.span("yunet_set_input_size"):
            return self._inner.setInputSize(size)

    def detect(self, image):
        with self._timer.span("yunet_detect"):
            return self._inner.detect(image)

    def __getattr__(self, item):
        return getattr(self._inner, item)


class _TimedCV2:
    def __init__(self, inner, timer: _TimerState) -> None:
        self._inner = inner
        self._timer = timer

    def resize(self, *args, **kwargs):
        caller = self._timer.current_name() or "other"
        with self._timer.span(f"cv2.resize[{caller}]"):
            return self._inner.resize(*args, **kwargs)

    def cvtColor(self, *args, **kwargs):
        caller = self._timer.current_name() or "other"
        with self._timer.span(f"cv2.cvtColor[{caller}]"):
            return self._inner.cvtColor(*args, **kwargs)

    def __getattr__(self, item):
        return getattr(self._inner, item)


class _TimedRust:
    """Thin proxy around _autocrop_rs to capture Rust-side wall time cleanly."""

    def __init__(self, inner, timer: _TimerState) -> None:
        self._inner = inner
        self._timer = timer

    def __getattr__(self, item):
        attr = getattr(self._inner, item)
        if not callable(attr):
            return attr

        def wrapped(*args, **kwargs):
            with self._timer.span(f"rs.{item}"):
                return attr(*args, **kwargs)

        return wrapped


@contextlib.contextmanager
def _instrument_autocrop(autocrop_mod, timer: _TimerState):
    raw_cv2 = autocrop_mod.cv2
    raw_model = autocrop_mod._model
    raw_rs = getattr(autocrop_mod, "_rs", None)
    wrapped_names = [
        "_prepare",
        "_edge_windows",
        "inset_background",
        "_inset_confidence",
        "_face_clusters",
        "_faces",
        "_motion",
        "_border_score",
        "_stillness",
        "snap",
        "_camera_edges",
    ]
    originals = {name: getattr(autocrop_mod, name) for name in wrapped_names if hasattr(autocrop_mod, name)}

    def make_edge_windows(fn):
        def wrapper(gray, transpose):
            label = "_edge_windows(True)" if transpose else "_edge_windows(False)"
            with timer.span(label):
                return fn(gray, transpose)
        return wrapper

    def make_simple(name, fn):
        def wrapper(*args, **kwargs):
            with timer.span(name):
                return fn(*args, **kwargs)
        return wrapper

    def make_faces(fn):
        def wrapper(*args, **kwargs):
            parent = timer.current_name()
            if parent == "_inset_confidence":
                label = "_faces[inset_self]"
            elif parent == "_face_clusters":
                label = "_faces[clusters_self]"
            else:
                label = "_faces[reference_self]"
            with timer.span(label):
                return fn(*args, **kwargs)
        return wrapper

    try:
        autocrop_mod.cv2 = _TimedCV2(raw_cv2, timer)
        if raw_model:
            autocrop_mod._model = _TimedYuNet(raw_model, timer)
        if raw_rs is not None:
            autocrop_mod._rs = _TimedRust(raw_rs, timer)
        for name, fn in originals.items():
            if name == "_edge_windows":
                setattr(autocrop_mod, name, make_edge_windows(fn))
            elif name == "_faces":
                setattr(autocrop_mod, name, make_faces(fn))
            else:
                setattr(autocrop_mod, name, make_simple(name, fn))
        yield
    finally:
        autocrop_mod.cv2 = raw_cv2
        autocrop_mod._model = raw_model
        if hasattr(autocrop_mod, "_rs"):
            autocrop_mod._rs = raw_rs
        for name, fn in originals.items():
            setattr(autocrop_mod, name, fn)


def _group_breakdown(snap: dict[str, Any], inset_only: bool) -> dict[str, float]:
    b = snap["buckets"]
    total = snap["total_ms"] or 1.0
    yunet_ms = sum(v["excl_ms"] for k, v in b.items() if k.startswith("yunet_"))
    rs_ms = sum(v["excl_ms"] for k, v in b.items() if k.startswith("rs."))
    resize_inset_ms = b.get("cv2.resize[_inset_confidence]", {}).get("excl_ms", 0.0)
    resize_all_ms = sum(v["excl_ms"] for k, v in b.items() if k.startswith("cv2.resize["))
    cvtcolor_ms = sum(v["excl_ms"] for k, v in b.items() if k.startswith("cv2.cvtColor["))
    faces_incl_ms = sum(v["incl_ms"] for k, v in b.items() if k.startswith("_faces["))
    pure_compute_ms = max(0.0, total - yunet_ms - resize_all_ms - cvtcolor_ms)
    return {
        "total_ms": total,
        "yunet_ms": yunet_ms,
        "yunet_pct": yunet_ms / total * 100.0,
        "rust_ms": rs_ms,
        "rust_pct": rs_ms / total * 100.0,
        "cvtcolor_ms": cvtcolor_ms,
        "cvtcolor_pct": cvtcolor_ms / total * 100.0,
        "faces_incl_ms": faces_incl_ms,
        "faces_incl_pct": faces_incl_ms / total * 100.0,
        "resize_inset_ms": resize_inset_ms,
        "resize_inset_pct": resize_inset_ms / total * 100.0,
        "resize_all_ms": resize_all_ms,
        "resize_all_pct": resize_all_ms / total * 100.0,
        "pure_compute_ms": pure_compute_ms,
        "pure_compute_pct": pure_compute_ms / total * 100.0,
        "inset_only": inset_only,
    }


def run_instrumented(
    autocrop_mod,
    batches: list[dict[str, Any]],
    inset_only: bool,
    runs: int,
    backend: str,
    saved_rs,
) -> dict[str, Any]:
    timer = _TimerState()
    with _select_backend(autocrop_mod, backend, saved_rs):
        with _instrument_autocrop(autocrop_mod, timer):
            for _ in range(runs):
                for batch in batches:
                    with timer.span("detect_total"):
                        _call_detect(autocrop_mod, batch, inset_only)
    snap = timer.snapshot()
    return {"snapshot": snap, "groups": _group_breakdown(snap, inset_only)}


def _print_mode_report(
    label: str,
    inset_only: bool,
    uninst_by_backend: dict[str, dict[str, Any]],
    inst_by_backend: dict[str, dict[str, Any]],
    comparison: dict[str, Any] | None,
) -> None:
    print(f"\n=== {label} (inset_only={inset_only}) ===")
    for name, u in uninst_by_backend.items():
        print(f"  [{name}] runs={u['runs']}")
        for scope_name, stats in (
            ("Real", u["real_ms"]),
            ("Synth", u["syn_ms"]),
            ("All", u["all_ms"]),
        ):
            print(
                f"    {scope_name:6s} n={stats['count']:3d} | "
                f"p50={stats['p50']:6.2f} ms | mean={stats['mean']:6.2f} ms | "
                f"p95={stats['p95']:6.2f} ms | min={stats['min']:6.2f} ms | max={stats['max']:6.2f} ms"
            )
        print(
            f"    CPU(all): {u['cpu_util_pct']:5.1f}% ({u['cpu_ms_per_detect']:.2f} CPU-ms/detect) | "
            f"CPU(real): {u['real_cpu_util_pct']:5.1f}% ({u['real_cpu_ms_per_detect']:.2f} CPU-ms/detect) | "
            f"RSS: {u['mem_before']['rss_mb']:.1f}->{u['mem_after']['rss_mb']:.1f} MiB | "
            f"PeakWSet: {u['mem_after']['peak_rss_mb']:.1f} MiB | "
            f"tracemalloc: {u['tracemalloc_peak_kb']:.1f} KiB"
        )
        print(
            f"    Hits: real={u['real_hits']}/{u['real_total']}, "
            f"synth={u['syn_hits']}/{u['syn_total']}"
        )

    if "python" in uninst_by_backend and "rust" in uninst_by_backend:
        py_u = uninst_by_backend["python"]
        rs_u = uninst_by_backend["rust"]
        for scope_key, scope_label in (("real_ms", "Real"), ("all_ms", "All")):
            py_p50, rs_p50 = py_u[scope_key]["p50"], rs_u[scope_key]["p50"]
            py_mean, rs_mean = py_u[scope_key]["mean"], rs_u[scope_key]["mean"]
            sp_p50 = py_p50 / rs_p50 if rs_p50 > 0 else 0.0
            sp_mean = py_mean / rs_mean if rs_mean > 0 else 0.0
            pct_p50 = (rs_p50 / py_p50 * 100.0) if py_p50 > 0 else 0.0
            pct_mean = (rs_mean / py_mean * 100.0) if py_mean > 0 else 0.0
            print(
                f"  [Speedup {scope_label}] p50: {py_p50:.2f} -> {rs_p50:.2f} ms "
                f"({sp_p50:.2f}x, {pct_p50:.1f}% of Py) | "
                f"mean: {py_mean:.2f} -> {rs_mean:.2f} ms "
                f"({sp_mean:.2f}x, {pct_mean:.1f}% of Py)"
            )
        if comparison is not None:
            print(
                f"  [Parity] agree={comparison['agree']}/{comparison['total']} | "
                f"max_rect_diff={comparison['max_rect_diff']:.6f} | "
                f"max_conf_diff={comparison['max_conf_diff']:.6f}"
            )
            for item in comparison["mismatches"][:5]:
                print(f"    MISMATCH: {item}")

    for name, inst in inst_by_backend.items():
        g = inst["groups"]
        print(f"  [{name} real-only breakdown] total={g['total_ms']:.1f} ms")
        print(
            f"    compute={g['pure_compute_pct']:5.1f}% ({g['pure_compute_ms']:.1f}ms, "
            f"rust={g['rust_pct']:5.1f}%/{g['rust_ms']:.1f}ms) | "
            f"yunet={g['yunet_pct']:5.1f}% ({g['yunet_ms']:.1f}ms) | "
            f"cvtColor={g['cvtcolor_pct']:5.1f}% ({g['cvtcolor_ms']:.1f}ms) | "
            f"resize={g['resize_all_pct']:5.1f}% ({g['resize_all_ms']:.1f}ms) | "
            f"_faces(incl)={g['faces_incl_pct']:5.1f}%"
        )
        print(f"    {'bucket':34s} {'calls':>6s} {'excl_ms':>9s} {'pct':>7s} {'incl_ms':>9s}")
        for bname, row in list(inst["snapshot"]["buckets"].items())[:14]:
            if row["excl_ms"] < 0.05 and row["incl_ms"] < 0.05:
                continue
            print(
                f"    {bname:34s} {row['calls']:6d} {row['excl_ms']:9.2f} "
                f"{row['pct_of_detect']:6.2f}% {row['incl_ms']:9.2f}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark match_sync/autocrop.py detect().")
    parser.add_argument("--samples-dir", type=Path, default=DEFAULT_SAMPLES_DIR)
    parser.add_argument("--yunet-model", type=Path, default=DEFAULT_YUNET_MODEL)
    parser.add_argument("--runs", type=int, default=3, help="Warm measurement rounds over all batches.")
    parser.add_argument("--batches-per-clip", type=int, default=2, help="3-frame groups per mp4 clip.")
    parser.add_argument("--mode", choices=("inset", "general", "both"), default="both")
    parser.add_argument("--backend", choices=("python", "rust", "both"), default="both")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    if args.runs < 1:
        parser.error("--runs must be >= 1")

    autocrop_mod = load_autocrop_module()
    saved_rs = getattr(autocrop_mod, "_rs", None)
    if args.backend in ("rust", "both") and saved_rs is None:
        reason = getattr(autocrop_mod, "_fallback_reason", "native module missing")
        raise SystemExit(f"ERROR: Rust backend requested (--backend {args.backend}) but unavailable: {reason}")

    configure_yunet(autocrop_mod, args.yunet_model)
    real_batches = extract_real_batches(args.samples_dir, batches_per_clip=args.batches_per_clip)
    syn_batches = build_synthetic_batches(autocrop_mod)
    all_batches = real_batches + syn_batches

    backends = ["python", "rust"] if args.backend == "both" else [args.backend]
    modes = []
    if args.mode in ("inset", "both"):
        modes.append(("inset", True))
    if args.mode in ("general", "both"):
        modes.append(("general", False))

    print(
        f"Env: Python {platform.python_version()} | cv2 {cv2.__version__} | "
        f"numpy {np.__version__} | psutil={'yes' if psutil else 'no'} | "
        f"backend_flag={args.backend} | native_loaded={saved_rs is not None}"
    )
    print(f"Model: {args.yunet_model} ({args.yunet_model.stat().st_size} bytes)")
    print(f"Batches: real={len(real_batches)} ({len({b['clip'] for b in real_batches})} clips), synthetic={len(syn_batches)}")

    results: dict[str, Any] = {
        "env": {
            "python": platform.python_version(),
            "cv2": cv2.__version__,
            "numpy": np.__version__,
            "psutil": bool(psutil),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "cv2_num_threads": int(cv2.getNumThreads()),
            "native_loaded": saved_rs is not None,
        },
        "model": {"path": str(args.yunet_model), "bytes": args.yunet_model.stat().st_size},
        "real_batches": len(real_batches),
        "synthetic_batches": len(syn_batches),
        "runs": args.runs,
        "backend": args.backend,
        "modes": {},
    }

    for mode_name, inset_only in modes:
        uninst_by_backend = run_uninstrumented_paired(
            autocrop_mod, all_batches, inset_only, args.runs, backends, saved_rs
        )
        inst_by_backend = {
            name: run_instrumented(autocrop_mod, real_batches, inset_only, max(1, min(args.runs, 3)), name, saved_rs)
            for name in backends
        }
        comparison = None
        summary: dict[str, Any] = {}
        if "python" in uninst_by_backend and "rust" in uninst_by_backend:
            comparison = compare_outputs(uninst_by_backend["python"], uninst_by_backend["rust"])
            py_u = uninst_by_backend["python"]
            rs_u = uninst_by_backend["rust"]
            for scope_key in ("real_ms", "all_ms"):
                py_p50, rs_p50 = py_u[scope_key]["p50"], rs_u[scope_key]["p50"]
                py_mean, rs_mean = py_u[scope_key]["mean"], rs_u[scope_key]["mean"]
                summary[scope_key] = {
                    "py_p50_ms": py_p50,
                    "rs_p50_ms": rs_p50,
                    "speedup_p50": (py_p50 / rs_p50) if rs_p50 > 0 else 0.0,
                    "rs_pct_of_py_p50": (rs_p50 / py_p50 * 100.0) if py_p50 > 0 else 0.0,
                    "py_mean_ms": py_mean,
                    "rs_mean_ms": rs_mean,
                    "speedup_mean": (py_mean / rs_mean) if rs_mean > 0 else 0.0,
                    "rs_pct_of_py_mean": (rs_mean / py_mean * 100.0) if py_mean > 0 else 0.0,
                }
        _print_mode_report(mode_name, inset_only, uninst_by_backend, inst_by_backend, comparison)
        results["modes"][mode_name] = {
            "uninstrumented": uninst_by_backend,
            "instrumented_real": inst_by_backend,
            "comparison": comparison,
            "speedup": summary,
        }

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nWrote JSON report to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

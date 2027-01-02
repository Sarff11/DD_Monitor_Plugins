"""Benchmark harness for plugins/match_sync/autocrop.py.

Measures uninstrumented detect() latency, CPU utilization, peak RSS, tracemalloc
peak, hit counts on real match-camera clips plus synthetic 960x540 batches, and
an instrumented exclusive-time breakdown separating pure Python/NumPy compute,
cv2.resize, cv2.cvtColor, and YuNet inference.

Usage:
    py -3.11 tests/bench_match_sync_autocrop.py --runs 3 --mode both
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

    # General face-cam frame with moving background outside the camera box.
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
    # Linear interpolation percentile matching common benchmark conventions.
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


def run_uninstrumented(
    autocrop_mod, batches: list[dict[str, Any]], inset_only: bool, runs: int
) -> dict[str, Any]:
    """Measure pure detect() wall time, CPU time, peak RSS, tracemalloc, and hit counts."""
    # Warmup on one real batch and one synthetic batch.
    real_first = next((b for b in batches if b["kind"] == "real"), batches[0])
    syn_first = next((b for b in batches if b["kind"] == "synthetic"), batches[-1])
    _call_detect(autocrop_mod, real_first, inset_only)
    _call_detect(autocrop_mod, syn_first, inset_only)

    all_ms: list[float] = []
    real_ms: list[float] = []
    syn_ms: list[float] = []
    total_cpu_ms = 0.0
    total_wall_ms = 0.0
    real_hits = 0
    real_total = 0
    syn_hits = 0
    syn_total = 0
    per_batch_results: dict[str, dict[str, Any]] = {}

    mem_before = memory_snapshot_mb()
    for run_idx in range(runs):
        for batch in batches:
            cpu0 = time.process_time()
            t0 = time.perf_counter()
            rect, conf = _call_detect(autocrop_mod, batch, inset_only)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            cpu_ms = (time.process_time() - cpu0) * 1000.0

            all_ms.append(wall_ms)
            total_wall_ms += wall_ms
            total_cpu_ms += cpu_ms
            if batch["kind"] == "real":
                real_ms.append(wall_ms)
            else:
                syn_ms.append(wall_ms)

            if run_idx == 0:
                hit = rect is not None
                if batch["kind"] == "real":
                    real_total += 1
                    real_hits += int(hit)
                else:
                    syn_total += 1
                    syn_hits += int(hit)
                per_batch_results[batch["name"]] = {
                    "kind": batch["kind"],
                    "hit": hit,
                    "confidence": round(float(conf), 4),
                    "rect": [round(float(v), 4) for v in rect] if rect is not None else None,
                    "ms_runs": [],
                }
            per_batch_results[batch["name"]]["ms_runs"].append(round(wall_ms, 3))
    mem_after = memory_snapshot_mb()

    # Measure Python heap peak separately so tracemalloc never slows wall latency.
    tracemalloc.start()
    for batch in batches:
        _call_detect(autocrop_mod, batch, inset_only)
    _, tm_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    cpu_pct = (total_cpu_ms / total_wall_ms * 100.0) if total_wall_ms > 0 else 0.0
    return {
        "runs": runs,
        "inset_only": inset_only,
        "all_ms": summarize_ms(all_ms),
        "real_ms": summarize_ms(real_ms),
        "syn_ms": summarize_ms(syn_ms),
        "total_wall_ms": total_wall_ms,
        "total_cpu_ms": total_cpu_ms,
        "cpu_util_pct": cpu_pct,
        "mem_before": mem_before,
        "mem_after": mem_after,
        "tracemalloc_peak_kb": tm_peak_bytes / 1024.0,
        "real_hits": real_hits,
        "real_total": real_total,
        "syn_hits": syn_hits,
        "syn_total": syn_total,
        "per_batch": per_batch_results,
    }


class _TimerState:
    """Exclusive-time call stack profiler (single-threaded inside _detector_lock)."""

    def __init__(self) -> None:
        self.stack: list[list[Any]] = []  # [name, t0, child_elapsed]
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
        excl_sum = sum(self.excl.values())
        rows = {}
        for name in sorted(self.excl, key=lambda k: self.excl[k], reverse=True):
            rows[name] = {
                "calls": self.calls[name],
                "excl_ms": self.excl[name],
                "incl_ms": self.incl[name],
                "pct_of_detect": (self.excl[name] / total * 100.0) if total > 0 else 0.0,
            }
        return {"total_ms": total, "excl_sum_ms": excl_sum, "buckets": rows}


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
        bucket = f"cv2.resize[{caller}]"
        with self._timer.span(bucket):
            return self._inner.resize(*args, **kwargs)

    def cvtColor(self, *args, **kwargs):
        caller = self._timer.current_name() or "other"
        bucket = f"cv2.cvtColor[{caller}]"
        with self._timer.span(bucket):
            return self._inner.cvtColor(*args, **kwargs)

    def __getattr__(self, item):
        return getattr(self._inner, item)


@contextlib.contextmanager
def _instrument_autocrop(autocrop_mod, timer: _TimerState):
    raw_cv2 = autocrop_mod.cv2
    raw_model = autocrop_mod._model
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
    originals = {name: getattr(autocrop_mod, name) for name in wrapped_names}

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
        for name, fn in originals.items():
            setattr(autocrop_mod, name, fn)


def _group_breakdown(snap: dict[str, Any], inset_only: bool) -> dict[str, float]:
    """Aggregate exclusive buckets into YuNet vs cv2.resize vs cv2.cvtColor vs pure compute."""
    b = snap["buckets"]
    total = snap["total_ms"] or 1.0
    yunet_ms = sum(v["excl_ms"] for k, v in b.items() if k.startswith("yunet_"))
    resize_inset_ms = b.get("cv2.resize[_inset_confidence]", {}).get("excl_ms", 0.0)
    resize_bg_ms = b.get("cv2.resize[inset_background]", {}).get("excl_ms", 0.0)
    resize_all_ms = sum(v["excl_ms"] for k, v in b.items() if k.startswith("cv2.resize["))
    cvtcolor_ms = sum(v["excl_ms"] for k, v in b.items() if k.startswith("cv2.cvtColor["))
    faces_incl_ms = sum(v["incl_ms"] for k, v in b.items() if k.startswith("_faces["))
    faces_self_ms = sum(v["excl_ms"] for k, v in b.items() if k.startswith("_faces["))
    pure_compute_ms = max(0.0, total - yunet_ms - resize_all_ms - cvtcolor_ms)
    return {
        "total_ms": total,
        "yunet_ms": yunet_ms,
        "yunet_pct": yunet_ms / total * 100.0,
        "cvtcolor_ms": cvtcolor_ms,
        "cvtcolor_pct": cvtcolor_ms / total * 100.0,
        "faces_self_ms": faces_self_ms,
        "faces_incl_ms": faces_incl_ms,
        "faces_incl_pct": faces_incl_ms / total * 100.0,
        "resize_inset_ms": resize_inset_ms,
        "resize_inset_pct": resize_inset_ms / total * 100.0,
        "resize_bg_ms": resize_bg_ms,
        "resize_all_ms": resize_all_ms,
        "resize_all_pct": resize_all_ms / total * 100.0,
        "pure_compute_ms": pure_compute_ms,
        "pure_compute_pct": pure_compute_ms / total * 100.0,
        "inset_only": inset_only,
    }


def run_instrumented(
    autocrop_mod, batches: list[dict[str, Any]], inset_only: bool, runs: int
) -> dict[str, Any]:
    timer = _TimerState()
    with _instrument_autocrop(autocrop_mod, timer):
        for _ in range(runs):
            for batch in batches:
                with timer.span("detect_total"):
                    _call_detect(autocrop_mod, batch, inset_only)
    snap = timer.snapshot()
    return {"snapshot": snap, "groups": _group_breakdown(snap, inset_only)}


def _print_mode_report(label: str, uninst: dict[str, Any], inst_real: dict[str, Any], inst_all: dict[str, Any]) -> None:
    print(f"\n=== {label} (inset_only={uninst['inset_only']}, runs={uninst['runs']}) ===")
    for scope_name, stats in (("Real batches", uninst["real_ms"]), ("Synthetic", uninst["syn_ms"]), ("All batches", uninst["all_ms"])):
        print(
            f"  {scope_name:12s} n={stats['count']:3d} | "
            f"p50={stats['p50']:6.2f} ms | mean={stats['mean']:6.2f} ms | "
            f"p95={stats['p95']:6.2f} ms | min={stats['min']:6.2f} ms | max={stats['max']:6.2f} ms"
        )
    print(
        f"  CPU util: {uninst['cpu_util_pct']:5.1f}% "
        f"(cpu={uninst['total_cpu_ms']:.1f}ms / wall={uninst['total_wall_ms']:.1f}ms) | "
        f"RSS: {uninst['mem_before']['rss_mb']:.1f} -> {uninst['mem_after']['rss_mb']:.1f} MiB | "
        f"PeakWSet: {uninst['mem_after']['peak_rss_mb']:.1f} MiB | "
        f"tracemalloc peak: {uninst['tracemalloc_peak_kb']:.1f} KiB"
    )
    print(
        f"  Hits: real={uninst['real_hits']}/{uninst['real_total']}, "
        f"synthetic={uninst['syn_hits']}/{uninst['syn_total']}"
    )

    for tag, inst in (("Real-only instrumented breakdown", inst_real), ("All-batches instrumented breakdown", inst_all)):
        g = inst["groups"]
        print(f"  [{tag}] total={g['total_ms']:.1f} ms")
        print(
            f"    Summary: pure_compute={g['pure_compute_pct']:5.1f}% ({g['pure_compute_ms']:.1f}ms) | "
            f"yunet={g['yunet_pct']:5.1f}% ({g['yunet_ms']:.1f}ms) | "
            f"cvtColor={g['cvtcolor_pct']:5.1f}% ({g['cvtcolor_ms']:.1f}ms) | "
            f"cv2.resize={g['resize_all_pct']:5.1f}% ({g['resize_all_ms']:.1f}ms, inset={g['resize_inset_pct']:.1f}%) | "
            f"_faces(incl)={g['faces_incl_pct']:5.1f}% ({g['faces_incl_ms']:.1f}ms)"
        )
        print(f"    {'bucket':34s} {'calls':>6s} {'excl_ms':>9s} {'pct':>7s} {'incl_ms':>9s}")
        for name, row in inst["snapshot"]["buckets"].items():
            if row["excl_ms"] < 0.01 and row["incl_ms"] < 0.01:
                continue
            print(
                f"    {name:34s} {row['calls']:6d} {row['excl_ms']:9.2f} "
                f"{row['pct_of_detect']:6.2f}% {row['incl_ms']:9.2f}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark match_sync/autocrop.py detect().")
    parser.add_argument("--samples-dir", type=Path, default=DEFAULT_SAMPLES_DIR)
    parser.add_argument("--yunet-model", type=Path, default=DEFAULT_YUNET_MODEL)
    parser.add_argument("--runs", type=int, default=3, help="Warm measurement rounds over all batches.")
    parser.add_argument("--batches-per-clip", type=int, default=2, help="3-frame groups per mp4 clip.")
    parser.add_argument("--mode", choices=("inset", "general", "both"), default="both")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    if args.runs < 1:
        parser.error("--runs must be >= 1")

    autocrop_mod = load_autocrop_module()
    configure_yunet(autocrop_mod, args.yunet_model)

    real_batches = extract_real_batches(args.samples_dir, batches_per_clip=args.batches_per_clip)
    syn_batches = build_synthetic_batches(autocrop_mod)
    all_batches = real_batches + syn_batches

    print(
        f"Env: Python {platform.python_version()} | cv2 {cv2.__version__} | "
        f"numpy {np.__version__} | psutil={'yes' if psutil else 'no'}"
    )
    print(f"Model: {args.yunet_model} ({args.yunet_model.stat().st_size} bytes)")
    print(f"Batches: real={len(real_batches)} ({len({b['clip'] for b in real_batches})} clips), synthetic={len(syn_batches)}")

    modes = []
    if args.mode in ("inset", "both"):
        modes.append(("inset", True))
    if args.mode in ("general", "both"):
        modes.append(("general", False))

    results: dict[str, Any] = {
        "env": {
            "python": platform.python_version(),
            "cv2": cv2.__version__,
            "numpy": np.__version__,
            "psutil": bool(psutil),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
        "model": {"path": str(args.yunet_model), "bytes": args.yunet_model.stat().st_size},
        "real_batches": len(real_batches),
        "synthetic_batches": len(syn_batches),
        "runs": args.runs,
        "modes": {},
    }

    for mode_name, inset_only in modes:
        uninst = run_uninstrumented(autocrop_mod, all_batches, inset_only, args.runs)
        inst_real = run_instrumented(autocrop_mod, real_batches, inset_only, args.runs)
        inst_all = run_instrumented(autocrop_mod, all_batches, inset_only, args.runs)
        _print_mode_report(mode_name, uninst, inst_real, inst_all)
        results["modes"][mode_name] = {
            "uninstrumented": uninst,
            "instrumented_real": inst_real,
            "instrumented_all": inst_all,
        }

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nWrote JSON report to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

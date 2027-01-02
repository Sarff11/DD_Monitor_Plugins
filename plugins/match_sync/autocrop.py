"""Find the commentator's camera using local face detections and window edges.

Prefer the host's bundled YuNet model. Source installations without that model
can fall back to OpenCV's Haar classifiers. No frames leave the process.
"""
from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import logging
import os
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

try:  # the host ships opencv-python-headless; keep the module importable anyway
    import cv2
except Exception:  # pragma: no cover - optional at import time
    cv2 = None

FULL = (0.0, 0.0, 1.0, 1.0)

MIN_WIDTH = 0.12
MAX_WIDTH = 0.62
MIN_HEIGHT = 0.10
MAX_HEIGHT = 0.78

# Talkers mount their camera window in many shapes: square face-cams, 4:3 webcams
# and 16:9 broadcast boxes all show up, so every shape is scored.
ASPECTS = (1.0, 1.3, 16.0 / 9.0)
FACINGS = (1.8, 2.4, 3.0, 3.6)
FACING_SLACK = 0.55
DETECT_WIDTH = 720.0
SNAP_TOLERANCE = 0.03
FINAL_SNAP = 0.02
GROW = 0.06
# The camera window barely changes between frames while the game picture moves.
STILL_WEIGHT = 3.0

CASCADES = (
    "haarcascade_frontalface_default.xml",
    "haarcascade_frontalface_alt2.xml",
    "haarcascade_profileface.xml",
)

_saved_cascades = None
_model = None
_logger = logging.getLogger(__name__)

_REQUIRED_NATIVE_FUNCTIONS = (
    "clamp",
    "overlap",
    "nearby",
    "merge_boxes",
    "seed",
    "widen",
    "edge_windows",
    "inset_edge_windows",
    "inset_region_check",
    "region_mean_f32",
    "border_score",
    "stillness",
    "snap",
    "camera_edges",
    "select_general_crop",
)


def _load_native():
    """Load the optional ABI3 Rust extension located beside this module."""
    here = Path(__file__).resolve().parent
    names = ("_autocrop_rs.pyd",) if os.name == "nt" else ("_autocrop_rs.abi3.so", "_autocrop_rs.so")
    path = None
    for name in names:
        candidate = here / name
        if candidate.is_file():
            path = candidate.resolve()
            break
    if path is None:
        raise FileNotFoundError(f"{names[0]} not found in {here}")
    load_path = path
    digest = None
    existing = sys.modules.get("_autocrop_rs")
    if os.name == "nt":
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()[:16]
        if existing is not None and getattr(existing, "_autocrop_rs_sha256", None) == digest:
            return existing
        # Shadow-copy to a content-addressed temp file so Windows DLL mapping never
        # locks the plugin directory during temp cleanup, uninstall, or upgrade.
        try:
            cache_dir = Path(tempfile.gettempdir()) / "match_sync_autocrop_native" / digest
            cached = cache_dir / path.name
            if not (cached.is_file() and cached.stat().st_size == len(raw)):
                cache_dir.mkdir(parents=True, exist_ok=True)
                tmp_file = cache_dir / f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
                try:
                    tmp_file.write_bytes(raw)
                    try:
                        os.replace(tmp_file, cached)
                    except (PermissionError, FileExistsError):
                        if not (cached.is_file() and cached.stat().st_size == len(raw)):
                            raise
                finally:
                    try:
                        if tmp_file.exists():
                            tmp_file.unlink()
                    except OSError:
                        pass
            if cached.is_file() and cached.stat().st_size == len(raw):
                load_path = cached.resolve()
        except OSError:
            load_path = path
    elif existing is not None:
        existing_file = getattr(existing, "__file__", None)
        if existing_file:
            try:
                if Path(existing_file).resolve() == path:
                    return existing
            except OSError:
                pass
    resolved = str(load_path)
    # Windows ExtensionFileLoader requires an absolute path and leaf name "_autocrop_rs"
    # so Python resolves PyInit__autocrop_rs regardless of package context.
    loader = importlib.machinery.ExtensionFileLoader("_autocrop_rs", resolved)
    spec = importlib.util.spec_from_file_location("_autocrop_rs", resolved, loader=loader)
    if spec is None or spec.loader is None:
        raise ImportError(f"failed to create import spec for {resolved}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    missing = [name for name in _REQUIRED_NATIVE_FUNCTIONS if not callable(getattr(module, name, None))]
    if missing:
        raise ImportError(f"missing native functions: {', '.join(missing)}")
    if digest is not None:
        module._autocrop_rs_sha256 = digest
    sys.modules["_autocrop_rs"] = module
    return module


try:
    _rs = _load_native()
    BACKEND = "rust"
    _fallback_reason = None
except Exception as _exc:
    _rs = None
    BACKEND = "python"
    _fallback_reason = str(_exc)
    _logger.warning(
        "match_sync.autocrop: native Rust extension unavailable (%s); falling back to Python implementation",
        _exc,
    )


def _load_yunet():
    """Reuse the offline face model shipped for the host's cover thumbnails."""
    import ddm
    path = (Path(ddm.__file__).resolve().parent / "assets" / "cover-focus"
            / "face_detection_yunet_2023mar.onnx")
    weights = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    return cv2.FaceDetectorYN.create("onnx", weights, np.empty(0, dtype=np.uint8),
                                     (320, 320), .50, .3, 100)


def _yunet():
    global _model
    if _model is None:
        try:
            _model = _load_yunet()
        except (ImportError, OSError, AttributeError, TypeError):
            _model = False
        except Exception as error:
            if cv2 is None or not isinstance(error, cv2.error):
                raise
            _model = False
    return _model


def available():
    """True when a face detector can actually run."""
    return bool(_yunet() or _cascades())


def _cascades():
    global _saved_cascades
    if _saved_cascades is None:
        found = []
        if cv2 is not None:
            for name in CASCADES:
                try:
                    classifier = cv2.CascadeClassifier(cv2.data.haarcascades + name)
                except Exception:  # pragma: no cover - broken install
                    continue
                if not classifier.empty():
                    found.append(classifier)
        _saved_cascades = found
    return _saved_cascades


_detector_lock = threading.Lock()


def stable_change(current, pending, rect, confidence):
    """Return (confirmed, next pending). Reject jitter and single-batch false positives."""
    if rect is None or confidence < 2 / 3 or _overlap(current, rect) >= .82:
        return None, None
    if tuple(current) == FULL:
        # The first batch already requires a face in at least two distinct frames.
        return clamp(rect), None
    if pending is not None and _overlap(pending, rect) >= .65:
        return clamp(rect), None
    return None, rect


def detect(frames, faces=True, reference=None, *, inset_only=False, anchor=None):
    # The detector's input size and cached classifiers are mutable.
    with _detector_lock:
        return _detect(frames, faces, reference, inset_only, anchor)


def _detect(frames, faces=True, reference=None, inset_only=False, anchor=None):
    """Return ``(rect, confidence)`` for the talker camera, or ``(None, 0.0)``.

    ``frames`` is a sequence of grayscale images of the same size. Two or three
    frames a fraction of a second apart are enough. A single frame is ignored.
    """
    prepared = _normalize_frames(frames) if _rs is not None else _prepare(frames)
    if not faces or len(prepared) < 2:
        # One frame cannot separate the talker from a face inside the game.
        return None, 0.0
    if inset_only:
        # Only an embedded webcam counts here. Falling back to a bare face can
        # select the broadcast player's close-up when the commentator looks away.
        return _detect_inset(prepared[-3:], reference, anchor)
    clusters = _face_clusters(prepared)
    if clusters and reference is not None and reference.shape == prepared[-1].shape and _yunet():
        # The same player camera in both broadcasts belongs to the game feed.
        shared = _faces(reference)
        clusters = [c for c in clusters if not any(_overlap(c["box"], b) >= .4 for b in shared)]
    if not clusters:
        return None, 0.0
    current = prepared[-1]
    height, width = current.shape[:2]
    # Every cluster gets a chance: the character in the game picture often looks
    # like a face too, and only the camera window has a real border around the
    # person. A wrong box is worse than no box, so the caller keeps the old crop
    # when nothing scores.
    # A stray face inside the game picture turns up in one frame; the talker turns
    # up in every frame, so only the most persistent clusters are considered.
    steady = [cluster for cluster in clusters if cluster["frames"] == clusters[0]["frames"]]
    if _rs is not None:
        selected = _rs.select_general_crop(
            prepared,
            [tuple(float(value) for value in cluster["box"]) for cluster in steady],
        )
        if selected is None:
            return None, 0.0
        idx, rect = selected
        confidence = min(1.0, float(steady[idx]["frames"]) / max(1.0, float(len(prepared))))
        return rect, confidence
    motion = _motion(prepared)
    candidates = []
    for cluster in steady:
        for aspect in ASPECTS:
            for facing in FACINGS:
                seed = _seed(cluster["box"], facing, aspect, width, height)
                if seed is None:
                    continue
                score = _border_score(current, seed) + STILL_WEIGHT * _stillness(motion, seed)
                candidates.append((score, seed, cluster))
    top = max((entry[0] for entry in candidates), default=0.0)
    if top <= 0.0:
        return None, 0.0
    # Cropping a little wide still shows the whole person; cropping narrow cuts
    # their head off. Among the plausible candidates keep the best scored one.
    near = [entry for entry in candidates if entry[0] >= top * FACING_SLACK]
    _score, rect, cluster = max(near, key=lambda entry: entry[0])
    rect = _widen(rect, GROW)
    rect = snap(current, rect, tolerance=FINAL_SNAP) or rect
    rect = _camera_edges(np.mean(prepared, axis=0), rect)
    confidence = min(1.0, float(cluster["frames"]) / max(1.0, float(len(prepared))))
    return clamp(rect), confidence


def _seams(image):
    """Contrast between two-pixel bands. Limit the effect of individual glyphs."""
    return np.minimum(np.abs(image[2:-1] + image[3:] - image[:-3] - image[1:-2]) * .5, 50.)


def _edge_windows(gray, transpose):
    """Rank three-sided camera insets. Transpose to inspect the top and bottom."""
    if _rs is not None:
        return _rs.edge_windows(_normalize_gray(gray), bool(transpose))
    if transpose:
        gray = gray.T
    height, width = gray.shape
    low = round(width * .11)
    high = round(width * .32)
    if low < 20 or height < 80:
        return []
    widths = np.arange(low, high + 1)
    candidates = []
    for right, side in ((False, gray), (True, gray[:, ::-1])):
        strip = side[:, :high + 2 + low // 2]
        rows = _seams(strip)
        profile = rows[:, 3:low - 3].mean(axis=1)
        peaks = np.flatnonzero((profile[1:-1] >= 11) & (profile[1:-1] > profile[:-2])
                               & (profile[1:-1] >= profile[2:])) + 1
        peaks = np.sort(peaks[profile[peaks].argsort()[-40:]]) + 2
        mirrored = _seams(side[:, -low:]).mean(axis=1)
        # Prefix sums let each proposed edge be measured over its full length.
        sums = rows.cumsum(axis=1)
        horizontal = sums[:, widths - 1] / widths
        beyond = (sums[:, widths + low // 2] - sums[:, widths]) / (low // 2)
        vertical = _seams(strip.T).T[:, widths - 2].cumsum(axis=0)
        tops, bottoms = np.triu_indices(len(peaks), 1)
        sizes = peaks[bottoms] - peaks[tops]
        valid = (sizes >= height * .10) & (sizes <= height * .42)
        top, bottom = peaks[tops[valid]], peaks[bottoms[valid]]
        h = (bottom - top)[:, None]
        first, last = horizontal[top - 2], horizontal[bottom - 2]
        inside = (vertical[bottom - 3] - vertical[top + 1]) / (h - 4)
        ratio = h / widths if transpose else widths / h
        distance = np.minimum(abs(ratio / (4 / 3) - 1), abs(ratio / (16 / 9) - 1))
        extra = np.maximum(beyond[top - 2], beyond[bottom - 2])
        scores = (.39 * (first + last) + .22 * inside) * np.maximum(0., 1 - 4 * distance) - .34 * extra
        # Prefer wide video to subwindows framed by the chair or a monitor.
        scores += np.where(abs(ratio / (16 / 9) - 1) < .055, 5., 0.)
        scores[np.minimum(np.minimum(first, last), inside) < 5] = 0
        # A broadcast's roster normally repeats the same separators on both sides.
        twins = np.minimum(mirrored[top - 2], mirrored[bottom - 2])
        scores -= .4 * twins[:, None]
        taken = []
        for index in scores.max(axis=1).argsort()[::-1]:
            j = scores[index].argmax()
            score = float(scores[index, j])
            if score < 20:
                break
            w = int(widths[j])
            x = width - w if right else 0
            rect = x / width, float(top[index] / height), w / width, float(h[index, 0] / height)
            if any(_overlap(rect, other) >= .70 for other in taken):
                continue
            taken.append(rect)
            if transpose:
                # The centre of the score strip usually carries the active player.
                # A horizontal line continuing outside the box is another HUD cue.
                margin = low // 2
                lo, hi = max(0, top[index] - margin), min(height - 1, bottom[index] + margin)
                continuation = (vertical[hi, j] - vertical[bottom[index] - 1, j]
                                + vertical[top[index], j] - vertical[lo, j]) / (2 * margin)
                score -= .4 * continuation
                if top[index] < height * .5 < bottom[index]:
                    score -= 15
                rect = rect[1], rect[0], rect[3], rect[2]
            candidates.append((score, rect))
            if len(taken) >= 4:
                break
    return candidates


def _region(frame, rect):
    height, width = frame.shape
    x, y, w, h = [round(v * s) for v, s in zip(rect, (width, height, width, height))]
    return np.s_[y:y + h, x:x + w]


def _inset_background_crop(image):
    small = cv2.resize(image.astype(np.float32, copy=False), (32, 18), interpolation=cv2.INTER_AREA)
    return np.concatenate((small[:3].ravel(), small[3:, :5].ravel(), small[3:, -5:].ravel()))


def inset_background(frame, rect):
    """Small border-only sample of a confirmed window. Never persisted."""
    image = frame[_region(frame, rect)]
    return _inset_background_crop(image)


def _inset_confidence(frames, rect, reference, score):
    """Verify a single, persistent face inside the proposed window, not in a roster."""
    last = frames[-1]
    region = _region(last, rect)
    h, w = last[region].shape
    if _rs is not None:
        ref = (_normalize_gray(reference)
               if reference is not None and reference.shape == last.shape else None)
        shared, too_white = _rs.inset_region_check(_normalize_gray(last), ref, rect)
        if shared or too_white:
            return 0.
    else:
        if reference is not None and reference.shape == last.shape:
            if np.abs(reference[region] - last[region]).mean() < 9:
                return 0.
        # Flat white graphics and cartoon badges can resemble faces at small sizes.
        if np.mean(last[region] >= 237) > .36:
            return 0.
    # A small or partly obscured face is easier to find after upscaling the inset.
    # The relaxed threshold is restricted to well-defined, multi-frame windows.
    size = 320, round(320 * h / w)
    previous = []
    for index, frame in enumerate(frames):
        crop_src = frame[region]
        if crop_src.dtype != np.uint8:
            crop_src = crop_src.astype(np.uint8)
        crop = cv2.resize(crop_src, size, interpolation=cv2.INTER_CUBIC)
        boxes = [b for b in _faces(crop, threshold=.5 if score >= 31 else .68)
                 if b[3] >= size[1] * .14]
        if len(boxes) == 1:
            left, top, fw, fh = box = boxes[0]
            if (.085 < (left + fw / 2) / size[0] < .915 and
                    .14 < (top + fh / 2) / size[1] < .72 and fh < size[1] * .78):
                if any(_nearby(other, box) for other in previous):
                    return min(1., 2 / len(frames))
                previous.append(box)
        if not previous and index == len(frames) - 2:
            break
    return 0.


def _detect_inset(frames, reference, anchor):
    if _rs is not None:
        frames_rs = [_normalize_gray(frame) for frame in frames[-3:]]
        windows = _rs.inset_edge_windows(frames_rs)
        if anchor is not None:
            saved, background = anchor
            if any(_rs.overlap(saved, rect) >= .82 for _, rect in windows):
                last = frames_rs[-1]
                ref = (_normalize_gray(reference)
                       if reference is not None and reference.shape == last.shape else None)
                shared, _too_white = _rs.inset_region_check(last, ref, saved)
                if not shared:
                    crop_h, crop_w, buf = _rs.region_mean_f32(frames_rs, saved)
                    crop = (np.frombuffer(buf, dtype=np.float32).reshape(crop_h, crop_w)
                            if crop_h and crop_w else np.empty((crop_h, crop_w), dtype=np.float32))
                    if np.mean(np.abs(_inset_background_crop(crop) - background)) < 15:
                        return saved, 1.
        frames = frames_rs
    else:
        gray = np.mean(frames, axis=0)
        windows = _edge_windows(gray, False) + _edge_windows(gray, True)
        if anchor is not None:
            saved, background = anchor
            if any(_overlap(saved, rect) >= .82 for _, rect in windows):
                # A head turn can hide the face without changing the frame or the room.
                region = _region(gray, saved)
                shared = (reference is not None and reference.shape == gray.shape and
                          np.abs(reference[region] - frames[-1][region]).mean() < 9)
                if not shared and np.mean(np.abs(inset_background(gray, saved) - background)) < 15:
                    return saved, 1.
    windows.sort(reverse=True)
    for score, rect in windows[:7]:
        if score < 22:
            break
        # A row of equally tall boxes aligned along the bottom is the team HUD.
        x, y, w, h = rect
        if y + h >= .999 and sum(abs(oy - y) < .008 and abs(ox - x) > .65 * w
                                  for _, (ox, oy, _, _) in windows) >= 2:
            continue
        # Avoid selecting a fragment of a larger, better supported window.
        if any(better > score + 3 and _overlap(other, rect) > .35
               for better, other in windows):
            continue
        confidence = _inset_confidence(frames, rect, reference, score)
        if confidence:
            return clamp(rect), confidence
    return None, 0.


def _camera_edges(gray, rect):
    """Find long seams around the face, preferring the inside edge of a title strip."""
    if _rs is not None:
        return _rs.camera_edges(_normalize_gray(gray), rect)
    height, width = gray.shape
    x, y, w, h = rect
    left, right = round(x * width), round((x + w) * width)
    top, bottom = round(y * height), round((y + h) * height)

    def edge(image, start, end, target, span, leading):
        inset = round((end - start) * .07)
        region = image[start + inset:end - inset]
        limit = image.shape[1]
        lo, hi = max(2, target - span), min(limit - 1, target + span + 1)
        if hi <= lo or not region.size:
            return target
        # Cap each pixel's contribution so isolated letters cannot dominate a seam.
        diff = np.abs(region[:, lo + 1:hi + 1] - region[:, lo - 2:hi - 2])
        score = np.minimum(diff, 60).mean(axis=0)
        index = int(score.argmax())
        peak = score[index]
        if peak < 23 and min(target, limit - target) < span:
            return 0 if leading else limit
        if peak < 15:
            return target
        if peak > 32:
            strong = np.flatnonzero(score >= max(29, .65 * peak))
            index = int(strong[-1] if leading else strong[0])
        return lo + index

    dx, dy = round((right - left) * .15), round((bottom - top) * .16)
    x0 = edge(gray, top, bottom, left, dx, True)
    x1 = edge(gray, top, bottom, right, dx, False)
    y0 = edge(gray.T, left, right, top, dy, True)
    y1 = edge(gray.T, left, right, bottom, dy, False)
    return x0 / width, y0 / height, (x1 - x0) / width, (y1 - y0) / height


def _motion(frames):
    """Per-pixel change between the oldest and newest frame, or None."""
    if frames is None or len(frames) < 2:
        return None
    first = frames[0].astype(np.float32)
    last = frames[-1].astype(np.float32)
    if first.shape != last.shape:
        return None
    return np.abs(first - last)


def _stillness(motion, rect):
    """1.0 when the box barely changed while the rest of the picture did."""
    if motion is None:
        return 0.0
    if _rs is not None:
        return _rs.stillness(_normalize_gray(motion), rect)
    height, width = motion.shape[:2]
    x, y, w, h = rect
    x0 = max(0, min(width - 1, int(round(x * width))))
    y0 = max(0, min(height - 1, int(round(y * height))))
    x1 = max(x0 + 1, min(width, int(round((x + w) * width))))
    y1 = max(y0 + 1, min(height, int(round((y + h) * height))))
    inside = float(motion[y0:y1, x0:x1].mean())
    reference = float(motion.mean()) * 1.2 + 1.0
    return max(0.0, min(1.0, 1.0 - inside / reference))


def _widen(rect, grow):
    """Grow a crop about its centre, so a slightly short box never cuts a head."""
    if _rs is not None:
        return _rs.widen(rect, float(grow))
    x, y, w, h = rect
    width = min(MAX_WIDTH, w * (1.0 + grow))
    height = min(MAX_HEIGHT, h * (1.0 + grow))
    return clamp((x - (width - w) / 2.0, y - (height - h) / 2.0, width, height))


def _normalize_gray(frame):
    array = np.asarray(frame)
    if array.dtype == np.uint8 or (array.dtype == np.float32 and array.dtype.isnative):
        return array
    return array.astype(np.float32)


def _normalize_frames(frames):
    """Keep 2D same-shape uint8/float32 frames zero-copy for the Rust backend."""
    prepared = []
    for frame in frames or ():
        if frame is None or not getattr(frame, "size", 0):
            continue
        array = np.asarray(frame)
        if array.ndim == 3:
            array = array.mean(axis=2).astype(np.float32)
        elif array.dtype != np.uint8 and not (array.dtype == np.float32 and array.dtype.isnative):
            array = array.astype(np.float32)
        prepared.append(array)
    if not prepared:
        return []
    if len({array.shape[:2] for array in prepared}) > 1:
        smallest = min(prepared, key=lambda array: array.shape[0] * array.shape[1]).shape[:2]
        prepared = [array[:smallest[0], :smallest[1]] for array in prepared]
    return prepared[-5:]


def _prepare(frames):
    prepared = []
    for frame in frames or ():
        if frame is None or not getattr(frame, "size", 0):
            continue
        array = np.asarray(frame)
        if array.ndim == 3:
            array = array.mean(axis=2)
        prepared.append(array.astype(np.float32))
    if not prepared:
        return []
    if len({array.shape[:2] for array in prepared}) > 1:
        smallest = min(prepared, key=lambda array: array.shape[0] * array.shape[1]).shape[:2]
        prepared = [array[:smallest[0], :smallest[1]] for array in prepared]
    return prepared[-5:]


def _nearby(first, second):
    """Same talker across frames even when the box jitters or grows."""
    if _rs is not None:
        return _rs.nearby(first, second)
    fx, fy, fw, fh = first
    sx, sy, sw, sh = second
    dx = (fx + fw / 2.0) - (sx + sw / 2.0)
    dy = (fy + fh / 2.0) - (sy + sh / 2.0)
    reach = 0.75 * max(fw, fh, sw, sh)
    size = min(fw, fh) / max(1.0, max(sw, sh))
    return (dx * dx + dy * dy) ** 0.5 <= reach and 0.50 <= size <= 2.0


def _face_clusters(frames):
    """Faces seen in two or more frames at the same spot, best first."""
    groups = []
    for index, frame in enumerate(frames):
        for face in _faces(frame):
            for group in groups:
                if _overlap(group["box"], face) >= 0.20 or _nearby(group["box"], face):
                    group["boxes"].append(face)
                    group["indices"].add(index)
                    group["box"] = _average(group["boxes"])
                    break
            else:
                groups.append({"box": face, "boxes": [face], "indices": {index}})
    confident = []
    needed = 1 if len(frames) == 1 else 2  # a single frame cannot separate the talker from the game
    for group in groups:
        if len(group["indices"]) < needed:
            continue
        confident.append({"box": group["box"], "frames": len(group["indices"])})
    confident.sort(key=lambda item: (item["frames"], item["box"][2] * item["box"][3]),
                   reverse=True)
    return confident


def _faces(gray, *, threshold=.68):
    detector = _yunet()
    if detector:
        height, width = gray.shape[:2]
        detector.setInputSize((width, height))
        source = gray if gray.dtype == np.uint8 else gray.astype(np.uint8)
        _, boxes = detector.detect(cv2.cvtColor(source, cv2.COLOR_GRAY2BGR))
        # Tiny fixed portraits in team lists are not commentator cameras.
        return [] if boxes is None else [tuple(map(float, box[:4])) for box in boxes
                                          if box[3] >= max(12, height * .043)
                                          and (len(box) < 15 or box[14] >= threshold)]
    cascades = _cascades()
    if not cascades:
        return []
    height, width = gray.shape[:2]
    scale = max(1.0, width / DETECT_WIDTH)
    source = gray if gray.dtype == np.uint8 else np.clip(gray, 0, 255).astype(np.uint8)
    if scale > 1.0:
        source = cv2.resize(source, (int(width / scale), int(height / scale)),
                            interpolation=cv2.INTER_AREA)
    small_h, small_w = source.shape[:2]
    minimum = max(8, int(round(min(small_w, small_h) * 0.035)))
    found = []
    for cascade in cascades:
        for boost in (1.0, 2.0):
            big = source if boost == 1.0 else _boost(source, boost)
            factor = big.shape[1] / float(small_w)
            try:
                boxes = cascade.detectMultiScale(big, scaleFactor=1.06, minNeighbors=4,
                                                 minSize=(minimum, minimum))
            except Exception:  # pragma: no cover - defensive
                continue
            for x, y, w, h in boxes:
                found.append((x / factor * scale, y / factor * scale,
                              w / factor * scale, h / factor * scale))
    return _merge(found)


def _boost(source, factor):
    """Upscale so small broadcast faces clear the cascade's minimum size."""
    return cv2.resize(source, (int(source.shape[1] * factor), int(source.shape[0] * factor)),
                      interpolation=cv2.INTER_CUBIC)


def _merge(boxes):
    """Drop duplicates coming from multiple cascades or scales."""
    if _rs is not None:
        return _rs.merge_boxes(list(boxes))
    merged = []
    for box in sorted(boxes, key=lambda item: item[2] * item[3], reverse=True):
        for kept in merged:
            if _overlap(kept, box) >= 0.35:
                break
        else:
            merged.append(tuple(float(value) for value in box))
    return merged


def _seed(face, facing, aspect, width, height):
    """A window around the face, ``facing`` times its height and ``aspect`` wide."""
    if _rs is not None:
        return _rs.seed(face, float(facing), float(aspect), float(width), float(height))
    x, y, w, h = face
    if w <= 1 or h <= 1:
        return None
    window_h = max(8.0, h * float(facing))
    window_w = window_h * float(aspect)
    if window_w > width * MAX_WIDTH:
        window_w = width * MAX_WIDTH
        window_h = window_w / float(aspect)
    if window_h > height * MAX_HEIGHT:
        window_h = height * MAX_HEIGHT
        window_w = window_h * float(aspect)
    centre_x = x + w / 2.0
    centre_y = y + h / 2.0
    # Shift the window to stay fully inside the frame instead of clipping it:
    # a clipped side has no border to measure, and a camera window never sits
    # half outside the picture anyway.
    left = min(max(centre_x - window_w / 2.0, 0.0), max(0.0, width - window_w))
    top = min(max(centre_y - window_h / 2.0, 0.0), max(0.0, height - window_h))
    return clamp((left / width, top / height, window_w / width, window_h / height))


def _border_score(gray, rect):
    """How strong the step is on the sides of ``rect`` that sit inside the frame.

    A composited camera window has a step on every side; a box drawn inside the
    window (around the head, say) mostly does not. Sides that are clipped by the
    frame edge have no step to measure and are skipped, otherwise a box pushed
    into the corner would score zero just for touching the edge.
    """
    if _rs is not None:
        return _rs.border_score(_normalize_gray(gray), rect)
    height, width = gray.shape[:2]
    x, y, w, h = rect
    x0, y0 = int(round(x * width)), int(round(y * height))
    x1, y1 = int(round((x + w) * width)), int(round((y + h) * height))
    x0, y0 = max(0, min(x0, width - 4)), max(0, min(y0, height - 4))
    x1, y1 = max(x0 + 4, min(x1, width)), max(y0 + 4, min(y1, height))
    band = max(3, int(round(min(x1 - x0, y1 - y0) * 0.03)))
    rows = slice(y0 + band, max(y0 + band + 1, y1 - band))
    cols = slice(x0 + band, max(x0 + band + 1, x1 - band))
    steps = []
    # A window hugging the frame edge has no outside strip to compare against;
    # score the sides that exist, and refuse when fewer than two of them do.
    if x0 - band >= 0:
        steps.append(abs(float(gray[rows, x0:x0 + band].mean())
                         - float(gray[rows, x0 - band:x0].mean())))
    if x1 + band <= width:
        steps.append(abs(float(gray[rows, x1 - band:x1].mean())
                         - float(gray[rows, x1:x1 + band].mean())))
    if y0 - band >= 0:
        steps.append(abs(float(gray[y0:y0 + band, cols].mean())
                         - float(gray[y0 - band:y0, cols].mean())))
    if y1 + band <= height:
        steps.append(abs(float(gray[y1 - band:y1, cols].mean())
                         - float(gray[y1:y1 + band, cols].mean())))
    if len(steps) < 2:
        return 0.0
    return min(steps) + 0.25 * (sum(steps) / len(steps))


def _edges(gray):
    dx = np.zeros_like(gray, dtype=np.float32)
    dy = np.zeros_like(gray, dtype=np.float32)
    dx[:, 1:-1] = np.abs(gray[:, 2:] - gray[:, :-2]) * 0.5
    dy[1:-1, :] = np.abs(gray[2:, :] - gray[:-2, :]) * 0.5
    return dx + dy


def clamp(rect):
    """Keep a crop inside the frame and above the minimum useful size."""
    if _rs is not None:
        return _rs.clamp(rect)
    if rect is None:
        return FULL
    try:
        x, y, w, h = (float(value) for value in rect)
    except (TypeError, ValueError):
        return FULL
    if any(value != value for value in (x, y, w, h)):
        return FULL
    x = min(max(x, 0.0), 1.0)
    y = min(max(y, 0.0), 1.0)
    w = min(w, 1.0 - x)
    h = min(h, 1.0 - y)
    if w <= 0.0 or h <= 0.0:
        return FULL
    w = max(w, min(MIN_WIDTH, 1.0 - x))
    h = max(h, min(MIN_HEIGHT, 1.0 - y))
    return x, y, min(w, 1.0 - x), min(h, 1.0 - y)


def snap(gray, rect, tolerance=SNAP_TOLERANCE):
    """Nudge a crop onto the nearest strong content step on each side."""
    if rect is None:
        return None
    if _rs is not None:
        return _rs.snap(_normalize_gray(gray), rect, float(tolerance))
    height, width = np.asarray(gray).shape[:2]
    x, y, w, h = clamp(rect)
    x0, y0 = int(round(x * width)), int(round(y * height))
    x1, y1 = int(round((x + w) * width)), int(round((y + h) * height))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return (x, y, w, h)
    span = max(2, int(round(tolerance * max(width, height))))
    band = max(2, min(4, (y1 - y0) // 12, (x1 - x0) // 12))
    rows = slice(max(0, y0 + band), min(height, y1 - band))
    cols = slice(max(0, x0 + band), min(width, x1 - band))
    if rows.stop <= rows.start or cols.stop <= cols.start:
        return (x, y, w, h)

    reach = 2 * span + 2
    left_start = max(0, x0 - reach)
    right_stop = min(width, x1 + reach)
    top_start = max(0, y0 - reach)
    bottom_stop = min(height, y1 + reach)
    left = _snap_edge(gray[rows, left_start:min(width, x0 + reach)],
                      x0 - left_start, band, vertical=True)
    right_patch = gray[rows, max(0, x1 - reach):right_stop]
    right = _snap_edge(right_patch, x1 - max(0, x1 - reach), band, vertical=True)
    top = _snap_edge(gray[top_start:min(height, y0 + reach), cols],
                     y0 - top_start, band, vertical=False)
    bottom_patch = gray[max(0, y1 - reach):bottom_stop, cols]
    bottom = _snap_edge(bottom_patch, y1 - max(0, y1 - reach), band, vertical=False)

    if left is not None:
        x0 = left_start + left
    if right is not None:
        x1 = max(0, x1 - reach) + right
    if top is not None:
        y0 = top_start + top
    if bottom is not None:
        y1 = max(0, y1 - reach) + bottom
    x0 = min(max(x0, 0), width - 8)
    y0 = min(max(y0, 0), height - 8)
    x1 = min(max(x1, x0 + 8), width)
    y1 = min(max(y1, y0 + 8), height)
    return clamp((x0 / width, y0 / height, (x1 - x0) / width, (y1 - y0) / height))


def _snap_edge(patch, centre, band, vertical):
    """Index of the strongest mean step near ``centre`` inside ``patch``."""
    patch = np.asarray(patch)
    if patch.size == 0:
        return None
    profile = patch.mean(axis=0 if vertical else 1).astype(np.float32)
    size = profile.size
    scores = []
    for index in range(2, size - 2):
        before = profile[max(0, index - band):index].mean()
        after = profile[index:min(size, index + band)].mean()
        scores.append((abs(float(after - before)), index))
    if not scores:
        return None
    peak = max(value for value, _ in scores)
    if peak < 4.0:
        return None
    nearest = min((entry for entry in scores if entry[0] >= peak * 0.6),
                  key=lambda item: abs(item[1] - centre))
    return nearest[1]


def _overlap(a, b):
    if _rs is not None:
        return _rs.overlap(a, b)
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    return float(inter / (aw * ah + bw * bh - inter)) if inter > 0 else 0.0


def _average(boxes):
    return tuple(float(np.mean([box[i] for box in boxes])) for i in range(4))

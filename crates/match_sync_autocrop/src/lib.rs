use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

const FULL: (f64, f64, f64, f64) = (0.0, 0.0, 1.0, 1.0);
const MIN_WIDTH: f64 = 0.12;
const MIN_HEIGHT: f64 = 0.10;

/// Exact port of `autocrop.clamp`.
fn clamp_raw(x: f64, y: f64, w: f64, h: f64) -> (f64, f64, f64, f64) {
    if x != x || y != y || w != w || h != h {
        return FULL;
    }
    let x = x.max(0.0).min(1.0);
    let y = y.max(0.0).min(1.0);
    let w = w.min(1.0 - x);
    let h = h.min(1.0 - y);
    if w <= 0.0 || h <= 0.0 {
        return FULL;
    }
    let w = w.max(MIN_WIDTH.min(1.0 - x));
    let h = h.max(MIN_HEIGHT.min(1.0 - y));
    (x, y, w.min(1.0 - x), h.min(1.0 - y))
}

/// Exact port of `autocrop._overlap`.
#[inline]
fn overlap_raw(a: (f64, f64, f64, f64), b: (f64, f64, f64, f64)) -> f64 {
    let (ax, ay, aw, ah) = a;
    let (bx, by, bw, bh) = b;
    let x1 = ax.max(bx);
    let y1 = ay.max(by);
    let x2 = (ax + aw).min(bx + bw);
    let y2 = (ay + ah).min(by + bh);
    if x2 <= x1 || y2 <= y1 {
        return 0.0;
    }
    let inter = (x2 - x1) * (y2 - y1);
    if inter > 0.0 {
        inter / (aw * ah + bw * bh - inter)
    } else {
        0.0
    }
}

/// Read-only view of a 2D grayscale image backed by PEP 3118 buffer memory.
/// Avoids copying C-contiguous `float32` buffers while handling `uint8` and
/// arbitrary strided layouts (including Fortran-order and negative strides).
enum Gray2D<'a> {
    F32Slice {
        data: &'a [f32],
        height: usize,
        width: usize,
    },
    F32Strided {
        base: *const u8,
        height: usize,
        width: usize,
        stride_y: isize,
        stride_x: isize,
    },
    U8Owned {
        data: Vec<u8>,
        height: usize,
        width: usize,
    },
}

impl<'a> Gray2D<'a> {
    #[inline]
    fn shape(&self) -> (usize, usize) {
        match *self {
            Gray2D::F32Slice { height, width, .. }
            | Gray2D::F32Strided { height, width, .. }
            | Gray2D::U8Owned { height, width, .. } => (height, width),
        }
    }

    #[inline]
    fn get_f32(&self, r: usize, c: usize) -> f32 {
        match *self {
            Gray2D::F32Slice { data, width, .. } => data[r * width + c],
            Gray2D::F32Strided {
                base,
                stride_y,
                stride_x,
                ..
            } => unsafe {
                let ptr = base.offset(r as isize * stride_y + c as isize * stride_x);
                ptr.cast::<f32>().read_unaligned()
            },
            Gray2D::U8Owned {
                ref data, width, ..
            } => data[r * width + c] as f32,
        }
    }

    #[inline]
    fn get_u8_like_astype(&self, r: usize, c: usize) -> u8 {
        match *self {
            Gray2D::U8Owned {
                ref data, width, ..
            } => data[r * width + c],
            _ => {
                let v = self.get_f32(r, c);
                if v.is_finite() {
                    (v as i64) as u8
                } else {
                    0
                }
            }
        }
    }
}

enum BufferGuard {
    F32(PyBuffer<f32>),
    U8(PyBuffer<u8>),
}

fn acquire_gray_2d(obj: &Bound<'_, PyAny>) -> PyResult<(BufferGuard, usize, usize)> {
    if let Ok(buf) = PyBuffer::<f32>::get(obj) {
        if buf.dimensions() != 2 {
            return Err(PyValueError::new_err("expected a 2D grayscale image"));
        }
        let shape = buf.shape();
        let (h, w) = (shape[0], shape[1]);
        return Ok((BufferGuard::F32(buf), h, w));
    }
    if let Ok(buf) = PyBuffer::<u8>::get(obj) {
        if buf.dimensions() != 2 {
            return Err(PyValueError::new_err("expected a 2D grayscale image"));
        }
        let shape = buf.shape();
        let (h, w) = (shape[0], shape[1]);
        return Ok((BufferGuard::U8(buf), h, w));
    }
    Err(PyTypeError::new_err(
        "expected a 2D float32 or uint8 buffer",
    ))
}

fn with_gray_2d<R>(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    f: impl FnOnce(Gray2D<'_>) -> PyResult<R>,
) -> PyResult<R> {
    let (guard, height, width) = acquire_gray_2d(obj)?;
    match &guard {
        BufferGuard::F32(buf) => {
            if let Some(nn) = buf.as_slice_ptr() {
                // SAFETY: `py` holds the GIL and `buf` stays alive for `f`; no Python
                // callbacks execute inside `f`.
                let data = unsafe { nn.as_ref() };
                f(Gray2D::F32Slice {
                    data,
                    height,
                    width,
                })
            } else {
                let strides = buf.strides();
                f(Gray2D::F32Strided {
                    base: buf.buf_ptr() as *const u8,
                    height,
                    width,
                    stride_y: strides[0],
                    stride_x: strides[1],
                })
            }
        }
        BufferGuard::U8(buf) => {
            let _ = py;
            let mut data = vec![0u8; height * width];
            if let Some(nn) = buf.as_slice_ptr() {
                let src = unsafe { nn.as_ref() };
                data.copy_from_slice(src);
            } else {
                let base = buf.buf_ptr() as *const u8;
                let strides = buf.strides();
                for r in 0..height {
                    for c in 0..width {
                        data[r * width + c] = unsafe {
                            *base.offset(r as isize * strides[0] + c as isize * strides[1])
                        };
                    }
                }
            }
            f(Gray2D::U8Owned {
                data,
                height,
                width,
            })
        }
    }
}

/// Port of `autocrop._edge_windows(gray, transpose)`.
fn edge_windows_impl(gray: Gray2D<'_>, transpose: bool) -> Vec<(f64, (f64, f64, f64, f64))> {
    let (src_h, src_w) = gray.shape();
    let (height, width) = if transpose {
        (src_w, src_h)
    } else {
        (src_h, src_w)
    };
    let low = ((width as f64) * 0.11).round_ties_even() as usize;
    let high = ((width as f64) * 0.32).round_ties_even() as usize;
    if low < 20 || height < 80 || high < low {
        return Vec::new();
    }
    let margin = low / 2;
    let strip_w = (high + 2 + margin).min(width);
    let nw = high - low + 1;
    if strip_w <= high + margin || strip_w <= high + 1 {
        return Vec::new();
    }
    let seam_rows = height - 3;
    let prof_cols = low - 6;

    let mut strip = vec![0.0_f32; height * strip_w];
    let mut mirrored_strip = vec![0.0_f32; height * low];
    let mut sums = vec![0.0_f32; seam_rows * strip_w];
    let mut profile = vec![0.0_f32; seam_rows];
    let mut mirrored = vec![0.0_f32; seam_rows];
    let mut horizontal = vec![0.0_f64; seam_rows * nw];
    let mut beyond = vec![0.0_f32; seam_rows * nw];
    let mut vertical = vec![0.0_f32; height * nw];

    let mut candidates = Vec::new();
    let inv_prof = 1.0_f32 / (prof_cols as f32);
    let inv_low = 1.0_f32 / (low as f32);
    let margin_f32 = margin as f32;
    let h_f64 = height as f64;
    let w_f64 = width as f64;
    let aspect_4_3 = 4.0_f64 / 3.0_f64;
    let aspect_16_9 = 16.0_f64 / 9.0_f64;

    for right in [false, true] {
        // Materialize `strip = side[:, :strip_w]` and `side[:, -low:]` contiguously.
        let mirror_start = width - low;
        if !transpose {
            match gray {
                Gray2D::F32Slice {
                    data,
                    width: gw,
                    ..
                } if !right => {
                    for r in 0..height {
                        let row = &data[r * gw..r * gw + gw];
                        strip[r * strip_w..(r + 1) * strip_w].copy_from_slice(&row[..strip_w]);
                        mirrored_strip[r * low..(r + 1) * low].copy_from_slice(&row[mirror_start..]);
                    }
                }
                _ => {
                    for r in 0..height {
                        let dst = &mut strip[r * strip_w..(r + 1) * strip_w];
                        for c in 0..strip_w {
                            let sc = if right { width - 1 - c } else { c };
                            dst[c] = gray.get_f32(r, sc);
                        }
                        let mdst = &mut mirrored_strip[r * low..(r + 1) * low];
                        for c in 0..low {
                            let sc = if right {
                                width - 1 - (mirror_start + c)
                            } else {
                                mirror_start + c
                            };
                            mdst[c] = gray.get_f32(r, sc);
                        }
                    }
                }
            }
        } else {
            for r in 0..height {
                let dst = &mut strip[r * strip_w..(r + 1) * strip_w];
                for c in 0..strip_w {
                    let sc = if right { width - 1 - c } else { c };
                    dst[c] = gray.get_f32(sc, r);
                }
                let mdst = &mut mirrored_strip[r * low..(r + 1) * low];
                for c in 0..low {
                    let sc = if right {
                        width - 1 - (mirror_start + c)
                    } else {
                        mirror_start + c
                    };
                    mdst[c] = gray.get_f32(sc, r);
                }
            }
        }

        // Horizontal seam strength (`_seams(strip)`), row profile, prefix sums,
        // `horizontal`, and `beyond`.
        for r in 0..seam_rows {
            let r0 = &strip[r * strip_w..(r + 1) * strip_w];
            let r1 = &strip[(r + 1) * strip_w..(r + 2) * strip_w];
            let r2 = &strip[(r + 2) * strip_w..(r + 3) * strip_w];
            let r3 = &strip[(r + 3) * strip_w..(r + 4) * strip_w];
            let srow = &mut sums[r * strip_w..(r + 1) * strip_w];
            let mut acc = 0.0_f32;
            let mut prof_sum = 0.0_f32;
            for c in 0..strip_w {
                let seam = ((r2[c] + r3[c] - r0[c] - r1[c]).abs() * 0.5_f32).min(50.0_f32);
                acc += seam;
                srow[c] = acc;
                if c >= 3 && c < low - 3 {
                    prof_sum += seam;
                }
            }
            profile[r] = prof_sum * inv_prof;

            let hrow = &mut horizontal[r * nw..(r + 1) * nw];
            let brow = &mut beyond[r * nw..(r + 1) * nw];
            for j in 0..nw {
                let w = low + j;
                // NumPy divides float32 `sums` by int64 `widths`, promoting to float64.
                hrow[j] = (srow[w - 1] as f64) / (w as f64);
                brow[j] = (srow[w + margin] - srow[w]) / margin_f32;
            }

            let m0 = &mirrored_strip[r * low..(r + 1) * low];
            let m1 = &mirrored_strip[(r + 1) * low..(r + 2) * low];
            let m2 = &mirrored_strip[(r + 2) * low..(r + 3) * low];
            let m3 = &mirrored_strip[(r + 3) * low..(r + 4) * low];
            let mut msum = 0.0_f32;
            for c in 0..low {
                msum += ((m2[c] + m3[c] - m0[c] - m1[c]).abs() * 0.5_f32).min(50.0_f32);
            }
            mirrored[r] = msum * inv_low;
        }

        // Peak detection (`profile[1:-1]`).
        let mut peaks: Vec<usize> = Vec::new();
        for i in 1..(seam_rows - 1) {
            let p = profile[i];
            if p >= 11.0 && p > profile[i - 1] && p >= profile[i + 1] {
                peaks.push(i);
            }
        }
        if peaks.len() < 2 {
            continue;
        }
        if peaks.len() > 40 {
            peaks.sort_by(|&a, &b| profile[a].total_cmp(&profile[b]));
            peaks.drain(0..(peaks.len() - 40));
        }
        peaks.sort_unstable();
        for p in &mut peaks {
            *p += 2;
        }

        // Vertical seam cumulative sums ONLY for columns `w - 2` (`w in low..=high`).
        for r in 0..height {
            let srow = &strip[r * strip_w..(r + 1) * strip_w];
            let voff = r * nw;
            if r == 0 {
                for j in 0..nw {
                    let c = low + j - 2;
                    vertical[voff + j] =
                        ((srow[c + 2] + srow[c + 3] - srow[c] - srow[c + 1]).abs() * 0.5_f32)
                            .min(50.0_f32);
                }
            } else {
                let poff = (r - 1) * nw;
                for j in 0..nw {
                    let c = low + j - 2;
                    let seam = ((srow[c + 2] + srow[c + 3] - srow[c] - srow[c + 1]).abs()
                        * 0.5_f32)
                        .min(50.0_f32);
                    vertical[voff + j] = vertical[poff + j] + seam;
                }
            }
        }

        // Score valid peak pairs directly without materializing the full (pairs x widths) matrix.
        let min_size = h_f64 * 0.10;
        let max_size = h_f64 * 0.42;
        let mut pair_best: Vec<(f64, usize, usize, usize)> = Vec::new();
        for ti in 0..peaks.len() {
            let top = peaks[ti];
            let t_row = top - 2;
            let t_voff = (top + 1) * nw;
            let t_hoff = t_row * nw;
            let m_top = mirrored[t_row];
            for bi in (ti + 1)..peaks.len() {
                let bottom = peaks[bi];
                let h = bottom - top;
                let h_val = h as f64;
                if h_val < min_size || h_val > max_size {
                    continue;
                }
                let b_row = bottom - 2;
                let b_voff = (bottom - 3) * nw;
                let b_hoff = b_row * nw;
                let twin = m_top.min(mirrored[b_row]) as f64;
                let denom = (h - 4) as f64;

                let mut best_score = f64::NEG_INFINITY;
                let mut best_j = 0usize;
                for j in 0..nw {
                    let w_val = (low + j) as f64;
                    let first = horizontal[t_hoff + j];
                    let last = horizontal[b_hoff + j];
                    let inside = ((vertical[b_voff + j] - vertical[t_voff + j]) as f64) / denom;
                    let ratio = if transpose {
                        h_val / w_val
                    } else {
                        w_val / h_val
                    };
                    let d1 = (ratio / aspect_4_3 - 1.0).abs();
                    let d2 = (ratio / aspect_16_9 - 1.0).abs();
                    let distance = d1.min(d2);
                    let extra = beyond[t_hoff + j].max(beyond[b_hoff + j]) as f64;
                    let mut score = (0.39 * (first + last) + 0.22 * inside)
                        * (1.0 - 4.0 * distance).max(0.0)
                        - 0.34 * extra;
                    if d2 < 0.055 {
                        score += 5.0;
                    }
                    if first.min(last).min(inside) < 5.0 {
                        score = 0.0;
                    }
                    score -= 0.4 * twin;
                    if score > best_score {
                        best_score = score;
                        best_j = j;
                    }
                }
                pair_best.push((best_score, top, bottom, best_j));
            }
        }

        // Descending sort by best row score (matching `scores.max(axis=1).argsort()[::-1]`).
        pair_best.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut taken: Vec<(f64, f64, f64, f64)> = Vec::new();
        for (mut score, top, bottom, j) in pair_best {
            if score < 20.0 {
                break;
            }
            let w = low + j;
            let x = if right { width - w } else { 0 };
            let h = bottom - top;
            let mut rect = (
                (x as f64) / w_f64,
                (top as f64) / h_f64,
                (w as f64) / w_f64,
                (h as f64) / h_f64,
            );
            if taken.iter().any(|&other| overlap_raw(rect, other) >= 0.70) {
                continue;
            }
            taken.push(rect);
            if transpose {
                let lo = top.saturating_sub(margin);
                let hi = (bottom + margin).min(height - 1);
                let continuation = ((vertical[hi * nw + j] - vertical[(bottom - 1) * nw + j]
                    + vertical[top * nw + j]
                    - vertical[lo * nw + j]) as f64)
                    / ((2 * margin) as f64);
                score -= 0.4 * continuation;
                let mid = h_f64 * 0.5;
                if (top as f64) < mid && mid < (bottom as f64) {
                    score -= 15.0;
                }
                rect = (rect.1, rect.0, rect.3, rect.2);
            }
            candidates.push((score, rect));
            if taken.len() >= 4 {
                break;
            }
        }
    }

    candidates
}

#[pyfunction]
fn clamp(rect: &Bound<'_, PyAny>) -> (f64, f64, f64, f64) {
    if rect.is_none() {
        return FULL;
    }
    let Ok((x, y, w, h)) = rect.extract::<(f64, f64, f64, f64)>() else {
        return FULL;
    };
    clamp_raw(x, y, w, h)
}

#[pyfunction]
fn overlap(a: (f64, f64, f64, f64), b: (f64, f64, f64, f64)) -> f64 {
    overlap_raw(a, b)
}

#[pyfunction]
fn edge_windows(
    py: Python<'_>,
    gray: &Bound<'_, PyAny>,
    transpose: bool,
) -> PyResult<Vec<(f64, (f64, f64, f64, f64))>> {
    with_gray_2d(py, gray, |view| Ok(edge_windows_impl(view, transpose)))
}

#[pyfunction]
fn has_tract() -> bool {
    cfg!(feature = "yunet-tract")
}

#[cfg(feature = "yunet-tract")]
mod yunet_tract {
    use super::*;
    use std::collections::HashMap;
    use std::io::Cursor;
    use std::sync::{Arc, Mutex};
    use tract_onnx::prelude::*;

    const OUTPUT_NAMES: [&str; 9] = [
        "cls_8", "cls_16", "cls_32", "obj_8", "obj_16", "obj_32", "bbox_8", "bbox_16", "bbox_32",
    ];
    const STRIDES: [usize; 3] = [8, 16, 32];
    const NMS_THRESHOLD: f32 = 0.3;
    const TOP_K: usize = 100;
    const PRE_NMS_TOP_K: usize = 5000;

    struct YunetState {
        model_bytes: Vec<u8>,
        plans: HashMap<(usize, usize), Arc<TypedRunnableModel>>,
    }

    static YUNET_STATE: Mutex<Option<YunetState>> = Mutex::new(None);

    fn build_plan(model_bytes: &[u8], pad_h: usize, pad_w: usize) -> TractResult<Arc<TypedRunnableModel>> {
        let mut model = tract_onnx::onnx()
            .with_ignore_output_shapes(true)
            .with_ignore_value_info(true)
            .model_for_read(&mut Cursor::new(model_bytes))?;
        model.select_outputs_by_name(OUTPUT_NAMES)?;
        let model = model
            .with_input_fact(0, f32::fact([1, 3, pad_h, pad_w]).into())?
            .into_optimized()?
            .into_runnable()?;
        Ok(model)
    }

    fn run_and_decode(
        plan: &Arc<TypedRunnableModel>,
        input_data: Vec<f32>,
        pad_h: usize,
        pad_w: usize,
        orig_h: usize,
        score_threshold: f32,
    ) -> TractResult<Vec<(f64, f64, f64, f64)>> {
        let input = Tensor::from_shape(&[1, 3, pad_h, pad_w], &input_data)?;
        let outputs = plan.run(tvec!(input.into()))?;

        let mut cands: Vec<(f32, f32, f32, f32, f32)> = Vec::new();
        for (si, &stride) in STRIDES.iter().enumerate() {
            let cls = outputs[si].try_as_plain_ram()?.as_slice::<f32>()?;
            let obj = outputs[3 + si].try_as_plain_ram()?.as_slice::<f32>()?;
            let bbox = outputs[6 + si].try_as_plain_ram()?.as_slice::<f32>()?;
            let cols = pad_w / stride;
            let rows = pad_h / stride;
            let stride_f = stride as f32;
            for r in 0..rows {
                let row_off = r * cols;
                for c in 0..cols {
                    let idx = row_off + c;
                    let cs = cls[idx].clamp(0.0, 1.0);
                    let os = obj[idx].clamp(0.0, 1.0);
                    let score = (cs * os).sqrt();
                    if score < score_threshold {
                        continue;
                    }
                    let b4 = idx * 4;
                    let cx = (c as f32 + bbox[b4]) * stride_f;
                    let cy = (r as f32 + bbox[b4 + 1]) * stride_f;
                    let bw = bbox[b4 + 2].exp() * stride_f;
                    let bh = bbox[b4 + 3].exp() * stride_f;
                    let x1 = cx - bw * 0.5;
                    let y1 = cy - bh * 0.5;
                    cands.push((x1, y1, bw, bh, score));
                }
            }
        }

        cands.sort_by(|a, b| b.4.total_cmp(&a.4));
        if cands.len() > PRE_NMS_TOP_K {
            cands.truncate(PRE_NMS_TOP_K);
        }

        let mut kept: Vec<(f32, f32, f32, f32, f32)> = Vec::new();
        for cand in cands {
            let (x1, y1, bw, bh, _) = cand;
            let mut suppressed = false;
            for &(kx, ky, kw, kh, _) in &kept {
                let ix1 = x1.max(kx);
                let iy1 = y1.max(ky);
                let ix2 = (x1 + bw).min(kx + kw);
                let iy2 = (y1 + bh).min(ky + kh);
                if ix2 > ix1 && iy2 > iy1 {
                    let inter = (ix2 - ix1) * (iy2 - iy1);
                    let union = bw * bh + kw * kh - inter;
                    if union > 0.0 && inter / union > NMS_THRESHOLD {
                        suppressed = true;
                        break;
                    }
                }
            }
            if !suppressed {
                kept.push(cand);
                if kept.len() >= TOP_K {
                    break;
                }
            }
        }

        let min_h = 12.0_f64.max((orig_h as f64) * 0.043);
        Ok(kept
            .into_iter()
            .filter(|&(_, _, _, bh, score)| (bh as f64) >= min_h && score >= score_threshold)
            .map(|(x, y, w, h, _)| (x as f64, y as f64, w as f64, h as f64))
            .collect())
    }

    #[pyfunction]
    pub fn yunet_load(model_bytes: &[u8]) -> PyResult<()> {
        // Validate that the ONNX buffer parses cleanly before caching it.
        tract_onnx::onnx()
            .with_ignore_output_shapes(true)
            .with_ignore_value_info(true)
            .model_for_read(&mut Cursor::new(model_bytes))
            .map_err(|e| PyValueError::new_err(format!("failed to parse YuNet ONNX: {e:#}")))?;
        let mut guard = YUNET_STATE
            .lock()
            .map_err(|_| PyValueError::new_err("YuNet mutex poisoned"))?;
        *guard = Some(YunetState {
            model_bytes: model_bytes.to_vec(),
            plans: HashMap::new(),
        });
        Ok(())
    }

    #[pyfunction]
    #[pyo3(signature = (gray, score_threshold = 0.68))]
    pub fn yunet_detect_gray(
        py: Python<'_>,
        gray: &Bound<'_, PyAny>,
        score_threshold: f32,
    ) -> PyResult<Vec<(f64, f64, f64, f64)>> {
        let (orig_h, _orig_w, pad_h, pad_w, input_data) = with_gray_2d(py, gray, |view| {
            let (h, w) = view.shape();
            if h == 0 || w == 0 {
                return Err(PyValueError::new_err("empty grayscale image"));
            }
            let pad_h = ((h - 1) / 32 + 1) * 32;
            let pad_w = ((w - 1) / 32 + 1) * 32;
            let plane = pad_h * pad_w;
            let mut input = vec![0.0_f32; 3 * plane];
            for r in 0..h {
                let row_off = r * pad_w;
                for c in 0..w {
                    let px = view.get_u8_like_astype(r, c) as f32;
                    input[row_off + c] = px;
                    input[plane + row_off + c] = px;
                    input[2 * plane + row_off + c] = px;
                }
            }
            Ok((h, w, pad_h, pad_w, input))
        })?;

        let plan: Arc<TypedRunnableModel> = py.detach(|| -> PyResult<Arc<TypedRunnableModel>> {
            let mut guard = YUNET_STATE
                .lock()
                .map_err(|_| PyValueError::new_err("YuNet mutex poisoned"))?;
            let state = guard
                .as_mut()
                .ok_or_else(|| PyValueError::new_err("YuNet model not loaded"))?;
            if let Some(plan) = state.plans.get(&(pad_h, pad_w)) {
                return Ok(Arc::clone(plan));
            }
            let plan = build_plan(&state.model_bytes, pad_h, pad_w).map_err(|e| {
                PyValueError::new_err(format!("failed to prepare YuNet plan: {e:#}"))
            })?;
            state.plans.insert((pad_h, pad_w), Arc::clone(&plan));
            Ok(plan)
        })?;

        py.detach(|| run_and_decode(&plan, input_data, pad_h, pad_w, orig_h, score_threshold))
            .map_err(|e| PyValueError::new_err(format!("YuNet inference failed: {e:#}")))
    }
}

#[pymodule(name = "_autocrop_rs")]
fn autocrop_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(clamp, m)?)?;
    m.add_function(wrap_pyfunction!(overlap, m)?)?;
    m.add_function(wrap_pyfunction!(edge_windows, m)?)?;
    m.add_function(wrap_pyfunction!(has_tract, m)?)?;
    #[cfg(feature = "yunet-tract")]
    {
        m.add_function(wrap_pyfunction!(yunet_tract::yunet_load, m)?)?;
        m.add_function(wrap_pyfunction!(yunet_tract::yunet_detect_gray, m)?)?;
    }
    Ok(())
}

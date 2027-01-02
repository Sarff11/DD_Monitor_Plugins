pub const FULL: Rect = (0.0, 0.0, 1.0, 1.0);
pub const MIN_WIDTH: f64 = 0.12;
pub const MAX_WIDTH: f64 = 0.62;
pub const MIN_HEIGHT: f64 = 0.10;
pub const MAX_HEIGHT: f64 = 0.78;
pub const ASPECTS: [f64; 3] = [1.0, 1.3, 16.0 / 9.0];
pub const FACINGS: [f64; 4] = [1.8, 2.4, 3.0, 3.6];
pub const FINAL_SNAP: f64 = 0.02;
pub const GROW: f64 = 0.06;
pub const STILL_WEIGHT: f64 = 3.0;

pub type Rect = (f64, f64, f64, f64);

/// Read-only 2D grayscale image view supporting zero-copy contiguous `u8`/`f32`
/// slices and arbitrary strided layouts (Fortran order, negative strides, views).
#[derive(Clone, Copy)]
pub enum GrayView<'a> {
    U8Slice {
        data: &'a [u8],
        height: usize,
        width: usize,
    },
    F32Slice {
        data: &'a [f32],
        height: usize,
        width: usize,
    },
    U8Strided {
        base: *const u8,
        height: usize,
        width: usize,
        stride_y: isize,
        stride_x: isize,
    },
    F32Strided {
        base: *const u8,
        height: usize,
        width: usize,
        stride_y: isize,
        stride_x: isize,
    },
}

// SAFETY: `GrayView` only exposes immutable reads. When created from PyO3
// `PyBuffer`, the owning buffer guard remains alive on the calling thread's
// stack across synchronous `py.detach(|| ...)` execution, and Python does not
// mutate the buffer concurrently during these read-only numeric passes.
unsafe impl Send for GrayView<'_> {}
unsafe impl Sync for GrayView<'_> {}

impl<'a> GrayView<'a> {
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        match *self {
            GrayView::U8Slice { height, width, .. }
            | GrayView::F32Slice { height, width, .. }
            | GrayView::U8Strided { height, width, .. }
            | GrayView::F32Strided { height, width, .. } => (height, width),
        }
    }

    #[inline]
    pub fn get_f32(&self, r: usize, c: usize) -> f32 {
        match *self {
            GrayView::U8Slice { data, width, .. } => data[r * width + c] as f32,
            GrayView::F32Slice { data, width, .. } => data[r * width + c],
            GrayView::U8Strided {
                base,
                stride_y,
                stride_x,
                ..
            } => unsafe { *base.offset(r as isize * stride_y + c as isize * stride_x) as f32 },
            GrayView::F32Strided {
                base,
                stride_y,
                stride_x,
                ..
            } => unsafe {
                base.offset(r as isize * stride_y + c as isize * stride_x)
                    .cast::<f32>()
                    .read_unaligned()
            },
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        let (h, w) = self.shape();
        h == 0 || w == 0
    }
}

/// Python `round()` semantics (round-half-to-even).
#[inline]
pub fn py_round(value: f64) -> isize {
    value.round_ties_even() as isize
}

/// Match Python slice endpoint normalization (`slice.indices(len)` for step=1).
#[inline]
pub fn py_slice_bound(idx: isize, len: usize) -> usize {
    let l = len as isize;
    let v = if idx < 0 { idx + l } else { idx };
    v.clamp(0, l) as usize
}

/// Compute per-pixel mean in `f32` matching `np.mean([f.astype(np.float32) ...], axis=0)`.
pub fn mean_frames_f32(frames: &[GrayView<'_>]) -> (Vec<f32>, usize, usize) {
    let (height, width) = frames[0].shape();
    let len = height * width;
    let n = frames.len();
    let mut out = vec![0.0_f32; len];
    if n == 1 {
        fill_f32(frames[0], &mut out);
        return (out, height, width);
    }
    let denom = n as f32;
    if n == 2 {
        match (frames[0], frames[1]) {
            (GrayView::U8Slice { data: a, .. }, GrayView::U8Slice { data: b, .. }) => {
                for i in 0..len {
                    out[i] = (a[i] as f32 + b[i] as f32) / denom;
                }
                return (out, height, width);
            }
            (GrayView::F32Slice { data: a, .. }, GrayView::F32Slice { data: b, .. }) => {
                for i in 0..len {
                    out[i] = (a[i] + b[i]) / denom;
                }
                return (out, height, width);
            }
            _ => {}
        }
    } else if n == 3 {
        match (frames[0], frames[1], frames[2]) {
            (
                GrayView::U8Slice { data: a, .. },
                GrayView::U8Slice { data: b, .. },
                GrayView::U8Slice { data: c, .. },
            ) => {
                for i in 0..len {
                    out[i] = (a[i] as f32 + b[i] as f32 + c[i] as f32) / denom;
                }
                return (out, height, width);
            }
            (
                GrayView::F32Slice { data: a, .. },
                GrayView::F32Slice { data: b, .. },
                GrayView::F32Slice { data: c, .. },
            ) => {
                for i in 0..len {
                    out[i] = (a[i] + b[i] + c[i]) / denom;
                }
                return (out, height, width);
            }
            _ => {}
        }
    }
    for &frame in frames {
        match frame {
            GrayView::U8Slice { data, .. } => {
                for i in 0..len {
                    out[i] += data[i] as f32;
                }
            }
            GrayView::F32Slice { data, .. } => {
                for i in 0..len {
                    out[i] += data[i];
                }
            }
            other => {
                for r in 0..height {
                    let off = r * width;
                    for c in 0..width {
                        out[off + c] += other.get_f32(r, c);
                    }
                }
            }
        }
    }
    for v in &mut out {
        *v /= denom;
    }
    (out, height, width)
}

fn fill_f32(frame: GrayView<'_>, out: &mut [f32]) {
    let (height, width) = frame.shape();
    match frame {
        GrayView::U8Slice { data, .. } => {
            for (dst, &src) in out.iter_mut().zip(data.iter()) {
                *dst = src as f32;
            }
        }
        GrayView::F32Slice { data, .. } => {
            out.copy_from_slice(data);
        }
        other => {
            for r in 0..height {
                let off = r * width;
                for c in 0..width {
                    out[off + c] = other.get_f32(r, c);
                }
            }
        }
    }
}

/// Cache-blocked 16x16 transpose from `GrayView` `(h, w)` into row-major `Vec<f32>` `(w, h)`.
pub fn transpose_to_f32(src: GrayView<'_>, dst: &mut Vec<f32>) {
    let (height, width) = src.shape();
    dst.resize(height * width, 0.0_f32);
    const BS: usize = 16;
    match src {
        GrayView::F32Slice { data, .. } => {
            for r0 in (0..height).step_by(BS) {
                let r1 = (r0 + BS).min(height);
                for c0 in (0..width).step_by(BS) {
                    let c1 = (c0 + BS).min(width);
                    for r in r0..r1 {
                        let srow = &data[r * width..r * width + width];
                        for c in c0..c1 {
                            dst[c * height + r] = srow[c];
                        }
                    }
                }
            }
        }
        GrayView::U8Slice { data, .. } => {
            for r0 in (0..height).step_by(BS) {
                let r1 = (r0 + BS).min(height);
                for c0 in (0..width).step_by(BS) {
                    let c1 = (c0 + BS).min(width);
                    for r in r0..r1 {
                        let srow = &data[r * width..r * width + width];
                        for c in c0..c1 {
                            dst[c * height + r] = srow[c] as f32;
                        }
                    }
                }
            }
        }
        other => {
            for r0 in (0..height).step_by(BS) {
                let r1 = (r0 + BS).min(height);
                for c0 in (0..width).step_by(BS) {
                    let c1 = (c0 + BS).min(width);
                    for r in r0..r1 {
                        for c in c0..c1 {
                            dst[c * height + r] = other.get_f32(r, c);
                        }
                    }
                }
            }
        }
    }
}

/// Compute `|first - last|` in `f32` and its mean (`float(motion.mean())`).
pub fn motion_abs_diff(first: GrayView<'_>, last: GrayView<'_>) -> (Vec<f32>, f64) {
    let (height, width) = first.shape();
    let len = height * width;
    let mut motion = vec![0.0_f32; len];
    let mut sum = 0.0_f64;
    match (first, last) {
        (GrayView::U8Slice { data: a, .. }, GrayView::U8Slice { data: b, .. }) => {
            for i in 0..len {
                let d = (a[i] as f32 - b[i] as f32).abs();
                motion[i] = d;
                sum += d as f64;
            }
        }
        (GrayView::F32Slice { data: a, .. }, GrayView::F32Slice { data: b, .. }) => {
            for i in 0..len {
                let d = (a[i] - b[i]).abs();
                motion[i] = d;
                sum += d as f64;
            }
        }
        _ => {
            for r in 0..height {
                let off = r * width;
                for c in 0..width {
                    let d = (first.get_f32(r, c) - last.get_f32(r, c)).abs();
                    motion[off + c] = d;
                    sum += d as f64;
                }
            }
        }
    }
    let mean = if len > 0 { sum / (len as f64) } else { 0.0 };
    (motion, mean)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_py_round_ties_even() {
        assert_eq!(py_round(0.5), 0);
        assert_eq!(py_round(1.5), 2);
        assert_eq!(py_round(2.5), 2);
        assert_eq!(py_round(-0.5), 0);
        assert_eq!(py_round(-1.5), -2);
    }

    #[test]
    fn test_mean_and_transpose() {
        let a = [0u8, 10, 20, 30, 40, 50];
        let b = [10u8, 20, 30, 40, 50, 60];
        let va = GrayView::U8Slice {
            data: &a,
            height: 2,
            width: 3,
        };
        let vb = GrayView::U8Slice {
            data: &b,
            height: 2,
            width: 3,
        };
        let (mean, h, w) = mean_frames_f32(&[va, vb]);
        assert_eq!((h, w), (2, 3));
        assert_eq!(mean, vec![5.0, 15.0, 25.0, 35.0, 45.0, 55.0]);

        let mut t = Vec::new();
        transpose_to_f32(va, &mut t);
        assert_eq!(t, vec![0.0, 30.0, 10.0, 40.0, 20.0, 50.0]);
    }
}

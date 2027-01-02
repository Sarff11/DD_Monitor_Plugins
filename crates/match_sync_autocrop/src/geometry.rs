use crate::core::{
    mean_frames_f32, motion_abs_diff, py_round, py_slice_bound, GrayView, Rect, ASPECTS, FACINGS,
    FINAL_SNAP, FULL, GROW, MAX_HEIGHT, MAX_WIDTH, MIN_HEIGHT, MIN_WIDTH, STILL_WEIGHT,
};

/// Exact port of `autocrop.clamp` on numeric components.
pub fn clamp_raw(x: f64, y: f64, w: f64, h: f64) -> Rect {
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
pub fn overlap(a: Rect, b: Rect) -> f64 {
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

/// Exact port of `autocrop._nearby`.
#[inline]
pub fn nearby(first: Rect, second: Rect) -> bool {
    let (fx, fy, fw, fh) = first;
    let (sx, sy, sw, sh) = second;
    let dx = (fx + fw / 2.0) - (sx + sw / 2.0);
    let dy = (fy + fh / 2.0) - (sy + sh / 2.0);
    let reach = 0.75 * fw.max(fh).max(sw).max(sh);
    let size = fw.min(fh) / (1.0_f64).max(sw.max(sh));
    (dx * dx + dy * dy).sqrt() <= reach && (0.50..=2.0).contains(&size)
}

/// Exact port of `autocrop._merge` (stable descending area sort, IoU < 0.35).
pub fn merge_boxes(boxes: &[Rect]) -> Vec<Rect> {
    let mut sorted = boxes.to_vec();
    sorted.sort_by(|a, b| (b.2 * b.3).total_cmp(&(a.2 * a.3)));
    let mut merged: Vec<Rect> = Vec::new();
    for b in sorted {
        if merged.iter().any(|&kept| overlap(kept, b) >= 0.35) {
            continue;
        }
        merged.push(b);
    }
    merged
}

/// Exact port of `autocrop._seed`.
pub fn seed(face: Rect, facing: f64, aspect: f64, width: f64, height: f64) -> Option<Rect> {
    let (x, y, w, h) = face;
    if w <= 1.0 || h <= 1.0 {
        return None;
    }
    let mut window_h = (8.0_f64).max(h * facing);
    let mut window_w = window_h * aspect;
    if window_w > width * MAX_WIDTH {
        window_w = width * MAX_WIDTH;
        window_h = window_w / aspect;
    }
    if window_h > height * MAX_HEIGHT {
        window_h = height * MAX_HEIGHT;
        window_w = window_h * aspect;
    }
    let centre_x = x + w / 2.0;
    let centre_y = y + h / 2.0;
    let left = (centre_x - window_w / 2.0)
        .max(0.0)
        .min((width - window_w).max(0.0));
    let top = (centre_y - window_h / 2.0)
        .max(0.0)
        .min((height - window_h).max(0.0));
    Some(clamp_raw(
        left / width,
        top / height,
        window_w / width,
        window_h / height,
    ))
}

/// Exact port of `autocrop._widen`.
pub fn widen(rect: Rect, grow: f64) -> Rect {
    let (x, y, w, h) = rect;
    let width = MAX_WIDTH.min(w * (1.0 + grow));
    let height = MAX_HEIGHT.min(h * (1.0 + grow));
    clamp_raw(x - (width - w) / 2.0, y - (height - h) / 2.0, width, height)
}

/// Convention A (`_region`): `[round(x*W) : round(x*W)+round(w*W)]`.
pub fn region_bounds(height: usize, width: usize, rect: Rect) -> (usize, usize, usize, usize) {
    let x = py_round(rect.0 * width as f64);
    let y = py_round(rect.1 * height as f64);
    let w = py_round(rect.2 * width as f64);
    let h = py_round(rect.3 * height as f64);
    let y0 = py_slice_bound(y, height);
    let y1 = py_slice_bound(y + h, height).max(y0);
    let x0 = py_slice_bound(x, width);
    let x1 = py_slice_bound(x + w, width).max(x0);
    (y0, y1, x0, x1)
}

/// Exact port of `_inset_confidence` region checks:
/// returns `(shared_with_reference, too_white)`.
pub fn inset_region_check(
    last: GrayView<'_>,
    reference: Option<GrayView<'_>>,
    rect: Rect,
) -> (bool, bool) {
    let (height, width) = last.shape();
    let (y0, y1, x0, x1) = region_bounds(height, width, rect);
    let count = (y1 - y0) * (x1 - x0);
    if count == 0 {
        return (false, false);
    }
    let shared = match reference {
        Some(ref_view) if ref_view.shape() == last.shape() => {
            let mut sum = 0.0_f64;
            match (ref_view, last) {
                (
                    GrayView::U8Slice { data: rv, .. },
                    GrayView::U8Slice { data: lv, .. },
                ) => {
                    for r in y0..y1 {
                        let off = r * width;
                        for c in x0..x1 {
                            sum += (rv[off + c] as f32 - lv[off + c] as f32).abs() as f64;
                        }
                    }
                }
                (
                    GrayView::U8Slice { data: rv, .. },
                    GrayView::F32Slice { data: lv, .. },
                ) => {
                    for r in y0..y1 {
                        let off = r * width;
                        for c in x0..x1 {
                            sum += (rv[off + c] as f32 - lv[off + c]).abs() as f64;
                        }
                    }
                }
                (
                    GrayView::F32Slice { data: rv, .. },
                    GrayView::U8Slice { data: lv, .. },
                ) => {
                    for r in y0..y1 {
                        let off = r * width;
                        for c in x0..x1 {
                            sum += (rv[off + c] - lv[off + c] as f32).abs() as f64;
                        }
                    }
                }
                (
                    GrayView::F32Slice { data: rv, .. },
                    GrayView::F32Slice { data: lv, .. },
                ) => {
                    for r in y0..y1 {
                        let off = r * width;
                        for c in x0..x1 {
                            sum += (rv[off + c] - lv[off + c]).abs() as f64;
                        }
                    }
                }
                _ => {
                    for r in y0..y1 {
                        for c in x0..x1 {
                            sum += (ref_view.get_f32(r, c) - last.get_f32(r, c)).abs() as f64;
                        }
                    }
                }
            }
            (sum / count as f64) < 9.0
        }
        _ => false,
    };

    let mut white = 0usize;
    match last {
        GrayView::U8Slice { data, .. } => {
            for r in y0..y1 {
                let off = r * width;
                for c in x0..x1 {
                    if data[off + c] >= 237 {
                        white += 1;
                    }
                }
            }
        }
        GrayView::F32Slice { data, .. } => {
            for r in y0..y1 {
                let off = r * width;
                for c in x0..x1 {
                    if data[off + c] >= 237.0 {
                        white += 1;
                    }
                }
            }
        }
        other => {
            for r in y0..y1 {
                for c in x0..x1 {
                    if other.get_f32(r, c) >= 237.0 {
                        white += 1;
                    }
                }
            }
        }
    }
    let too_white = (white as f64) / (count as f64) > 0.36;
    (shared, too_white)
}

/// Crop mean in `f32` using Convention A (`_region`), packed as little-endian bytes.
pub fn region_mean_f32(frames: &[GrayView<'_>], rect: Rect) -> (usize, usize, Vec<u8>) {
    if frames.is_empty() {
        return (0, 0, Vec::new());
    }
    let (height, width) = frames[0].shape();
    let (y0, y1, x0, x1) = region_bounds(height, width, rect);
    let ch = y1 - y0;
    let cw = x1 - x0;
    if ch == 0 || cw == 0 {
        return (0, 0, Vec::new());
    }
    let n = frames.len() as f32;
    let mut vals = vec![0.0_f32; ch * cw];
    for &frame in frames {
        match frame {
            GrayView::U8Slice { data, .. } => {
                for r in 0..ch {
                    let src_off = (y0 + r) * width + x0;
                    let dst_off = r * cw;
                    for c in 0..cw {
                        vals[dst_off + c] += data[src_off + c] as f32;
                    }
                }
            }
            GrayView::F32Slice { data, .. } => {
                for r in 0..ch {
                    let src_off = (y0 + r) * width + x0;
                    let dst_off = r * cw;
                    for c in 0..cw {
                        vals[dst_off + c] += data[src_off + c];
                    }
                }
            }
            other => {
                for r in 0..ch {
                    let dst_off = r * cw;
                    for c in 0..cw {
                        vals[dst_off + c] += other.get_f32(y0 + r, x0 + c);
                    }
                }
            }
        }
    }
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        bytes.extend_from_slice(&(v / n).to_le_bytes());
    }
    (ch, cw, bytes)
}

#[inline]
fn patch_mean_f32(gray: GrayView<'_>, r0: usize, r1: usize, c0: usize, c1: usize) -> f64 {
    let (_, width) = gray.shape();
    let count = (r1 - r0) * (c1 - c0);
    if count == 0 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    match gray {
        GrayView::U8Slice { data, .. } => {
            for r in r0..r1 {
                let off = r * width;
                for c in c0..c1 {
                    sum += data[off + c] as f64;
                }
            }
        }
        GrayView::F32Slice { data, .. } => {
            for r in r0..r1 {
                let off = r * width;
                for c in c0..c1 {
                    sum += data[off + c] as f64;
                }
            }
        }
        other => {
            for r in r0..r1 {
                for c in c0..c1 {
                    sum += other.get_f32(r, c) as f64;
                }
            }
        }
    }
    sum / (count as f64)
}

/// Exact port of `autocrop._border_score` (Convention B rounding, `len(steps) < 2`).
pub fn border_score(gray: GrayView<'_>, rect: Rect) -> f64 {
    let (height, width) = gray.shape();
    if width < 4 || height < 4 {
        return 0.0;
    }
    let (x, y, w, h) = rect;
    let wf = width as f64;
    let hf = height as f64;
    let w_i = width as isize;
    let h_i = height as isize;
    let x0 = py_round(x * wf).max(0).min(w_i - 4);
    let y0 = py_round(y * hf).max(0).min(h_i - 4);
    let x1 = py_round((x + w) * wf).max(x0 + 4).min(w_i);
    let y1 = py_round((y + h) * hf).max(y0 + 4).min(h_i);
    let band = 3_isize.max(py_round(((x1 - x0).min(y1 - y0) as f64) * 0.03));

    let r0 = ((y0 + band).max(0) as usize).min(height);
    let r1 = ((y0 + band + 1).max(y1 - band).max(0) as usize).min(height);
    let c0 = ((x0 + band).max(0) as usize).min(width);
    let c1 = ((x0 + band + 1).max(x1 - band).max(0) as usize).min(width);

    let mut steps = [0.0_f64; 4];
    let mut n = 0usize;
    if x0 - band >= 0 {
        let a = patch_mean_f32(gray, r0, r1, x0 as usize, (x0 + band) as usize);
        let b = patch_mean_f32(gray, r0, r1, (x0 - band) as usize, x0 as usize);
        steps[n] = (a - b).abs();
        n += 1;
    }
    if x1 + band <= w_i {
        let a = patch_mean_f32(gray, r0, r1, (x1 - band) as usize, x1 as usize);
        let b = patch_mean_f32(gray, r0, r1, x1 as usize, (x1 + band) as usize);
        steps[n] = (a - b).abs();
        n += 1;
    }
    if y0 - band >= 0 {
        let a = patch_mean_f32(gray, y0 as usize, (y0 + band) as usize, c0, c1);
        let b = patch_mean_f32(gray, (y0 - band) as usize, y0 as usize, c0, c1);
        steps[n] = (a - b).abs();
        n += 1;
    }
    if y1 + band <= h_i {
        let a = patch_mean_f32(gray, (y1 - band) as usize, y1 as usize, c0, c1);
        let b = patch_mean_f32(gray, y1 as usize, (y1 + band) as usize, c0, c1);
        steps[n] = (a - b).abs();
        n += 1;
    }
    if n < 2 {
        return 0.0;
    }
    let slice = &steps[..n];
    let min_step = slice.iter().copied().fold(f64::INFINITY, f64::min);
    let mean_step = slice.iter().sum::<f64>() / (n as f64);
    min_step + 0.25 * mean_step
}

/// Exact port of `autocrop._stillness` given precomputed `reference = motion.mean() * 1.2 + 1.0`.
pub fn stillness_with_ref(motion: GrayView<'_>, reference: f64, rect: Rect) -> f64 {
    let (height, width) = motion.shape();
    if width == 0 || height == 0 {
        return 0.0;
    }
    let (x, y, w, h) = rect;
    let w_i = width as isize;
    let h_i = height as isize;
    let x0 = py_round(x * width as f64).max(0).min(w_i - 1) as usize;
    let y0 = py_round(y * height as f64).max(0).min(h_i - 1) as usize;
    let x1 = py_round((x + w) * width as f64)
        .max(x0 as isize + 1)
        .min(w_i) as usize;
    let y1 = py_round((y + h) * height as f64)
        .max(y0 as isize + 1)
        .min(h_i) as usize;
    let inside = patch_mean_f32(motion, y0, y1, x0, x1);
    (1.0 - inside / reference).clamp(0.0, 1.0)
}

/// Exact port of `autocrop._stillness`.
pub fn stillness(motion: GrayView<'_>, rect: Rect) -> f64 {
    let (height, width) = motion.shape();
    if width == 0 || height == 0 {
        return 0.0;
    }
    let mean = patch_mean_f32(motion, 0, height, 0, width);
    stillness_with_ref(motion, mean * 1.2 + 1.0, rect)
}

fn snap_edge(
    gray: GrayView<'_>,
    r0: usize,
    r1: usize,
    c0: usize,
    c1: usize,
    centre: isize,
    band: usize,
    vertical: bool,
) -> Option<isize> {
    if r1 <= r0 || c1 <= c0 {
        return None;
    }
    let size = if vertical { c1 - c0 } else { r1 - r0 };
    if size <= 4 {
        return None;
    }
    let mut profile = vec![0.0_f32; size];
    let (_, width) = gray.shape();
    if vertical {
        let count = (r1 - r0) as f32;
        match gray {
            GrayView::U8Slice { data, .. } => {
                for r in r0..r1 {
                    let off = r * width + c0;
                    for j in 0..size {
                        profile[j] += data[off + j] as f32;
                    }
                }
            }
            GrayView::F32Slice { data, .. } => {
                for r in r0..r1 {
                    let off = r * width + c0;
                    for j in 0..size {
                        profile[j] += data[off + j];
                    }
                }
            }
            other => {
                for r in r0..r1 {
                    for j in 0..size {
                        profile[j] += other.get_f32(r, c0 + j);
                    }
                }
            }
        }
        for v in &mut profile {
            *v /= count;
        }
    } else {
        let count = (c1 - c0) as f32;
        match gray {
            GrayView::U8Slice { data, .. } => {
                for i in 0..size {
                    let off = (r0 + i) * width + c0;
                    let mut sum = 0.0_f32;
                    for j in 0..(c1 - c0) {
                        sum += data[off + j] as f32;
                    }
                    profile[i] = sum / count;
                }
            }
            GrayView::F32Slice { data, .. } => {
                for i in 0..size {
                    let off = (r0 + i) * width + c0;
                    let mut sum = 0.0_f32;
                    for j in 0..(c1 - c0) {
                        sum += data[off + j];
                    }
                    profile[i] = sum / count;
                }
            }
            other => {
                for i in 0..size {
                    let mut sum = 0.0_f32;
                    for j in 0..(c1 - c0) {
                        sum += other.get_f32(r0 + i, c0 + j);
                    }
                    profile[i] = sum / count;
                }
            }
        }
    }

    let mut scores = Vec::with_capacity(size - 4);
    let mut peak = 0.0_f64;
    for index in 2..(size - 2) {
        let b0 = index.saturating_sub(band);
        let b_cnt = (index - b0) as f32;
        let mut before = 0.0_f32;
        for &v in &profile[b0..index] {
            before += v;
        }
        before /= b_cnt;

        let a1 = (index + band).min(size);
        let a_cnt = (a1 - index) as f32;
        let mut after = 0.0_f32;
        for &v in &profile[index..a1] {
            after += v;
        }
        after /= a_cnt;

        let val = ((after - before) as f64).abs();
        if val > peak {
            peak = val;
        }
        scores.push((val, index as isize));
    }
    if scores.is_empty() || peak < 4.0 {
        return None;
    }
    let thresh = peak * 0.6;
    let mut best_dist = isize::MAX;
    let mut best_idx = None;
    for (val, idx) in scores {
        if val >= thresh {
            let d = (idx - centre).abs();
            if d < best_dist {
                best_dist = d;
                best_idx = Some(idx);
            }
        }
    }
    best_idx
}

/// Exact port of `autocrop.snap`.
pub fn snap(gray: GrayView<'_>, rect: Option<Rect>, tolerance: f64) -> Option<Rect> {
    let rect = rect?;
    let (height, width) = gray.shape();
    let (x, y, w, h) = clamp_raw(rect.0, rect.1, rect.2, rect.3);
    let wf = width as f64;
    let hf = height as f64;
    let w_i = width as isize;
    let h_i = height as isize;
    let mut x0 = py_round(x * wf);
    let mut y0 = py_round(y * hf);
    let mut x1 = py_round((x + w) * wf);
    let mut y1 = py_round((y + h) * hf);
    if x1 - x0 < 8 || y1 - y0 < 8 {
        return Some((x, y, w, h));
    }
    let span = 2_isize.max(py_round(tolerance * (width.max(height) as f64)));
    let band = 2_isize.max(4_isize.min((y1 - y0) / 12).min((x1 - x0) / 12)) as usize;
    let band_i = band as isize;
    let r0 = (y0 + band_i).max(0).min(h_i) as usize;
    let r1 = (y1 - band_i).max(0).min(h_i) as usize;
    let c0 = (x0 + band_i).max(0).min(w_i) as usize;
    let c1 = (x1 - band_i).max(0).min(w_i) as usize;
    if r1 <= r0 || c1 <= c0 {
        return Some((x, y, w, h));
    }

    let reach = 2 * span + 2;
    let left_start = (x0 - reach).max(0);
    let left_stop = (x0 + reach).min(w_i);
    let right_start = (x1 - reach).max(0);
    let right_stop = (x1 + reach).min(w_i);
    let top_start = (y0 - reach).max(0);
    let top_stop = (y0 + reach).min(h_i);
    let bottom_start = (y1 - reach).max(0);
    let bottom_stop = (y1 + reach).min(h_i);

    let left = snap_edge(
        gray,
        r0,
        r1,
        left_start as usize,
        left_stop.max(left_start) as usize,
        x0 - left_start,
        band,
        true,
    );
    let right = snap_edge(
        gray,
        r0,
        r1,
        right_start as usize,
        right_stop.max(right_start) as usize,
        x1 - right_start,
        band,
        true,
    );
    let top = snap_edge(
        gray,
        top_start as usize,
        top_stop.max(top_start) as usize,
        c0,
        c1,
        y0 - top_start,
        band,
        false,
    );
    let bottom = snap_edge(
        gray,
        bottom_start as usize,
        bottom_stop.max(bottom_start) as usize,
        c0,
        c1,
        y1 - bottom_start,
        band,
        false,
    );

    if let Some(off) = left {
        x0 = left_start + off;
    }
    if let Some(off) = right {
        x1 = right_start + off;
    }
    if let Some(off) = top {
        y0 = top_start + off;
    }
    if let Some(off) = bottom {
        y1 = bottom_start + off;
    }
    x0 = x0.max(0).min(w_i - 8);
    y0 = y0.max(0).min(h_i - 8);
    x1 = x1.max(x0 + 8).min(w_i);
    y1 = y1.max(y0 + 8).min(h_i);
    Some(clamp_raw(
        x0 as f64 / wf,
        y0 as f64 / hf,
        (x1 - x0) as f64 / wf,
        (y1 - y0) as f64 / hf,
    ))
}

fn camera_edge_one(
    gray: GrayView<'_>,
    transposed: bool,
    start: isize,
    end: isize,
    target: isize,
    span: isize,
    leading: bool,
) -> isize {
    let (h, w) = gray.shape();
    let (img_h, limit) = if transposed {
        (w as isize, h as isize)
    } else {
        (h as isize, w as isize)
    };
    let inset = py_round((end - start) as f64 * 0.07);
    let r0 = py_slice_bound(start + inset, img_h as usize);
    let r1 = py_slice_bound(end - inset, img_h as usize);
    let lo = 2_isize.max(target - span);
    let hi = (limit - 1).min(target + span + 1);
    if hi <= lo || r1 <= r0 {
        return target;
    }
    let count = (hi - lo) as usize;
    let rows_len = (r1 - r0) as f32;
    let mut scores = vec![0.0_f32; count];
    if !transposed {
        match gray {
            GrayView::U8Slice { data, width, .. } => {
                for r in r0..r1 {
                    let row = &data[r * width..r * width + width];
                    for (i, s) in scores.iter_mut().enumerate() {
                        let c = (lo as usize) + i;
                        let d = (row[c + 1] as f32 - row[c - 2] as f32).abs();
                        *s += d.min(60.0_f32);
                    }
                }
            }
            GrayView::F32Slice { data, width, .. } => {
                for r in r0..r1 {
                    let row = &data[r * width..r * width + width];
                    for (i, s) in scores.iter_mut().enumerate() {
                        let c = (lo as usize) + i;
                        let d = (row[c + 1] - row[c - 2]).abs();
                        *s += d.min(60.0_f32);
                    }
                }
            }
            other => {
                for r in r0..r1 {
                    for (i, s) in scores.iter_mut().enumerate() {
                        let c = (lo as usize) + i;
                        let d = (other.get_f32(r, c + 1) - other.get_f32(r, c - 2)).abs();
                        *s += d.min(60.0_f32);
                    }
                }
            }
        }
    } else {
        for (i, s) in scores.iter_mut().enumerate() {
            let c = (lo as usize) + i;
            let mut acc = 0.0_f32;
            for r in r0..r1 {
                let d = (gray.get_f32(c + 1, r) - gray.get_f32(c - 2, r)).abs();
                acc += d.min(60.0_f32);
            }
            *s = acc;
        }
    }
    let mut best_i = 0usize;
    let mut peak = f32::NEG_INFINITY;
    for (i, s) in scores.iter_mut().enumerate() {
        *s /= rows_len;
        if *s > peak {
            peak = *s;
            best_i = i;
        }
    }
    let peak64 = peak as f64;
    if peak64 < 23.0 && target.min(limit - target) < span {
        return if leading { 0 } else { limit };
    }
    if peak64 < 15.0 {
        return target;
    }
    if peak64 > 32.0 {
        let thresh = (29.0_f64).max(0.65 * peak64);
        if leading {
            if let Some(last) = scores.iter().rposition(|&s| (s as f64) >= thresh) {
                best_i = last;
            }
        } else if let Some(first) = scores.iter().position(|&s| (s as f64) >= thresh) {
            best_i = first;
        }
    }
    lo + best_i as isize
}

/// Exact port of `autocrop._camera_edges`.
pub fn camera_edges(gray: GrayView<'_>, rect: Rect) -> Rect {
    let (height, width) = gray.shape();
    let wf = width as f64;
    let hf = height as f64;
    let (x, y, w, h) = rect;
    let left = py_round(x * wf);
    let right = py_round((x + w) * wf);
    let top = py_round(y * hf);
    let bottom = py_round((y + h) * hf);
    let dx = py_round((right - left) as f64 * 0.15);
    let dy = py_round((bottom - top) as f64 * 0.16);
    let x0 = camera_edge_one(gray, false, top, bottom, left, dx, true);
    let x1 = camera_edge_one(gray, false, top, bottom, right, dx, false);
    let y0 = camera_edge_one(gray, true, left, right, top, dy, true);
    let y1 = camera_edge_one(gray, true, left, right, bottom, dy, false);
    (
        x0 as f64 / wf,
        y0 as f64 / hf,
        (x1 - x0) as f64 / wf,
        (y1 - y0) as f64 / hf,
    )
}

/// Fused general-mode crop selection (`autocrop._detect` lines 139-160).
pub fn select_general_crop(frames: &[GrayView<'_>], steady_boxes: &[Rect]) -> Option<(usize, Rect)> {
    if frames.len() < 2 || steady_boxes.is_empty() {
        return None;
    }
    let first = frames[0];
    let last = *frames.last().unwrap();
    let (height, width) = last.shape();
    let (motion, motion_mean) = motion_abs_diff(first, last);
    let motion_view = GrayView::F32Slice {
        data: &motion,
        height,
        width,
    };
    let ref_val = motion_mean * 1.2 + 1.0;
    let wf = width as f64;
    let hf = height as f64;

    let mut best_score = 0.0_f64;
    let mut best_idx = 0usize;
    let mut best_seed = None;
    for (idx, &box_rect) in steady_boxes.iter().enumerate() {
        for &aspect in &ASPECTS {
            for &facing in &FACINGS {
                if let Some(s) = seed(box_rect, facing, aspect, wf, hf) {
                    let score = border_score(last, s)
                        + STILL_WEIGHT * stillness_with_ref(motion_view, ref_val, s);
                    if best_seed.is_none() || score > best_score {
                        best_score = score;
                        best_idx = idx;
                        best_seed = Some(s);
                    }
                }
            }
        }
    }
    let seed_rect = best_seed?;
    if best_score <= 0.0 {
        return None;
    }
    let rect = widen(seed_rect, GROW);
    let rect = snap(last, Some(rect), FINAL_SNAP).unwrap_or(rect);
    let (mean, mh, mw) = mean_frames_f32(frames);
    let mean_view = GrayView::F32Slice {
        data: &mean,
        height: mh,
        width: mw,
    };
    let rect = camera_edges(mean_view, rect);
    Some((best_idx, clamp_raw(rect.0, rect.1, rect.2, rect.3)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clamp_and_overlap() {
        assert_eq!(clamp_raw(0.2, 0.2, 0.01, 0.01), (0.2, 0.2, 0.12, 0.10));
        assert_eq!(clamp_raw(f64::NAN, 0.0, 0.2, 0.2), FULL);
        assert_eq!(clamp_raw(0.2, 0.2, 0.0, 0.2), FULL);
        assert!((overlap((0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 0.5, 0.5)) - 0.25).abs() < 1e-12);
        assert_eq!(overlap((0.0, 0.0, 0.2, 0.2), (0.5, 0.5, 0.2, 0.2)), 0.0);
    }

    #[test]
    fn test_nearby_and_merge() {
        assert!(nearby((10.0, 10.0, 40.0, 40.0), (14.0, 12.0, 42.0, 41.0)));
        assert!(!nearby((10.0, 10.0, 40.0, 40.0), (300.0, 300.0, 40.0, 40.0)));
        let merged = merge_boxes(&[
            (0.0, 0.0, 10.0, 10.0),
            (0.0, 0.0, 20.0, 20.0),
            (1.0, 1.0, 19.0, 19.0),
        ]);
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0], (0.0, 0.0, 20.0, 20.0));
    }

    #[test]
    fn test_border_score_requires_two_sides() {
        let img = vec![100.0_f32; 100 * 100];
        let view = GrayView::F32Slice {
            data: &img,
            height: 100,
            width: 100,
        };
        assert_eq!(border_score(view, (0.0, 0.0, 0.04, 0.04)), 0.0);
        // Box hugging full frame has 0 interior sides.
        assert_eq!(border_score(view, (0.0, 0.0, 1.0, 1.0)), 0.0);
    }

    #[test]
    fn test_select_general_crop_smoke() {
        let (h, w) = (200usize, 320usize);
        let mut f1 = vec![40u8; h * w];
        let mut f2 = vec![160u8; h * w];
        // Static bright camera box in top-left.
        for r in 20..120 {
            for c in 20..160 {
                f1[r * w + c] = 200;
                f2[r * w + c] = 200;
            }
        }
        let v1 = GrayView::U8Slice {
            data: &f1,
            height: h,
            width: w,
        };
        let v2 = GrayView::U8Slice {
            data: &f2,
            height: h,
            width: w,
        };
        let res = select_general_crop(&[v1, v2], &[(70.0, 40.0, 30.0, 30.0)]);
        assert!(res.is_some());
        let (idx, rect) = res.unwrap();
        assert_eq!(idx, 0);
        assert!(rect.2 >= MIN_WIDTH && rect.3 >= MIN_HEIGHT);
    }
}

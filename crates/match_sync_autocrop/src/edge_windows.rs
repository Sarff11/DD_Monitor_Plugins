use crate::core::{mean_frames_f32, py_round, transpose_to_f32, GrayView, Rect};
use crate::geometry::overlap;

const ASPECT_4_3: f64 = 4.0 / 3.0;
const ASPECT_16_9: f64 = 16.0 / 9.0;

#[derive(Default)]
struct Scratch {
    profile: Vec<f32>,
    peaks: Vec<usize>,
    row_sums: Vec<f32>,
    horizontal: Vec<f64>,
    beyond: Vec<f32>,
    mirrored: Vec<f32>,
    vertical: Vec<f32>,
    pairs: Vec<(usize, usize, usize, usize)>, // (ti, bi, top, bottom)
    pair_best: Vec<(f64, usize, usize, usize)>,
    transpose_buf: Vec<f32>,
}

/// Optimized peak-first port of `autocrop._edge_windows(gray, transpose)`.
///
/// Key optimization over naive vectorization:
/// 1. Zero-copy read of contiguous `u8`/`f32` images (no full `strip` copy).
/// 2. Compute `profile` across only `low - 6` columns and select `<= 40` peaks first.
/// 3. Compute `sums`/`horizontal`/`beyond`/`mirrored` ONLY on those `<= 40` peak rows
///    (13x-24x less work than evaluating all rows on 960x540 frames).
/// 4. Compute `vertical` prefix sums only across `[lo_start, hi_end]` needed by valid pairs.
pub fn edge_windows(gray: GrayView<'_>, transpose: bool) -> Vec<(f64, Rect)> {
    let mut scratch = Scratch::default();
    let mut out = Vec::new();
    edge_windows_with_scratch(gray, transpose, &mut scratch, &mut out);
    out
}

/// Fused `_detect_inset` fast path: computes `f32` mean once and runs both orientations
/// reusing scratch allocations.
pub fn inset_edge_windows(frames: &[GrayView<'_>]) -> Vec<(f64, Rect)> {
    if frames.is_empty() {
        return Vec::new();
    }
    let (mean, height, width) = mean_frames_f32(frames);
    let view = GrayView::F32Slice {
        data: &mean,
        height,
        width,
    };
    let mut scratch = Scratch::default();
    let mut out = Vec::new();
    edge_windows_with_scratch(view, false, &mut scratch, &mut out);
    edge_windows_with_scratch(view, true, &mut scratch, &mut out);
    out
}

fn edge_windows_with_scratch(
    gray: GrayView<'_>,
    transpose: bool,
    scratch: &mut Scratch,
    candidates: &mut Vec<(f64, Rect)>,
) {
    let (src_h, src_w) = gray.shape();
    if src_h == 0 || src_w == 0 {
        return;
    }
    if transpose {
        // One cache-blocked 16x16 transpose gives contiguous L1-friendly scans for both sides.
        let mut tbuf = std::mem::take(&mut scratch.transpose_buf);
        transpose_to_f32(gray, &mut tbuf);
        let tview = GrayView::F32Slice {
            data: &tbuf,
            height: src_w,
            width: src_h,
        };
        edge_windows_contig(tview, true, scratch, candidates);
        scratch.transpose_buf = tbuf;
    } else {
        edge_windows_contig(gray, false, scratch, candidates);
    }
}

#[inline(always)]
fn seam_at(gray: GrayView<'_>, r: usize, c: usize) -> f32 {
    let a = gray.get_f32(r, c);
    let b = gray.get_f32(r + 1, c);
    let d = gray.get_f32(r + 2, c);
    let e = gray.get_f32(r + 3, c);
    ((d + e - a - b).abs() * 0.5_f32).min(50.0_f32)
}

fn compute_profile(gray: GrayView<'_>, right: bool, low: usize, width: usize, profile: &mut Vec<f32>) {
    let height = gray.shape().0;
    let seam_rows = height - 3;
    let prof_cols = low - 6;
    let inv_prof = 1.0_f32 / (prof_cols as f32);
    profile.clear();
    profile.resize(seam_rows, 0.0_f32);

    match gray {
        GrayView::F32Slice { data, width: gw, .. } => {
            for r in 0..seam_rows {
                let r0 = &data[r * gw..r * gw + gw];
                let r1 = &data[(r + 1) * gw..(r + 2) * gw];
                let r2 = &data[(r + 2) * gw..(r + 3) * gw];
                let r3 = &data[(r + 3) * gw..(r + 4) * gw];
                let mut sum = 0.0_f32;
                if !right {
                    for c in 3..(low - 3) {
                        sum += ((r2[c] + r3[c] - r0[c] - r1[c]).abs() * 0.5_f32).min(50.0_f32);
                    }
                } else {
                    for c in (width - (low - 3))..(width - 3) {
                        sum += ((r2[c] + r3[c] - r0[c] - r1[c]).abs() * 0.5_f32).min(50.0_f32);
                    }
                }
                profile[r] = sum * inv_prof;
            }
        }
        GrayView::U8Slice { data, width: gw, .. } => {
            for r in 0..seam_rows {
                let r0 = &data[r * gw..r * gw + gw];
                let r1 = &data[(r + 1) * gw..(r + 2) * gw];
                let r2 = &data[(r + 2) * gw..(r + 3) * gw];
                let r3 = &data[(r + 3) * gw..(r + 4) * gw];
                let mut sum = 0.0_f32;
                if !right {
                    for c in 3..(low - 3) {
                        let d = (r2[c] as i32 + r3[c] as i32 - r0[c] as i32 - r1[c] as i32).abs();
                        sum += ((d as f32) * 0.5_f32).min(50.0_f32);
                    }
                } else {
                    for c in (width - (low - 3))..(width - 3) {
                        let d = (r2[c] as i32 + r3[c] as i32 - r0[c] as i32 - r1[c] as i32).abs();
                        sum += ((d as f32) * 0.5_f32).min(50.0_f32);
                    }
                }
                profile[r] = sum * inv_prof;
            }
        }
        _ => {
            for r in 0..seam_rows {
                let mut sum = 0.0_f32;
                if !right {
                    for c in 3..(low - 3) {
                        sum += seam_at(gray, r, c);
                    }
                } else {
                    for c in (width - (low - 3))..(width - 3) {
                        sum += seam_at(gray, r, c);
                    }
                }
                profile[r] = sum * inv_prof;
            }
        }
    }
}

fn fill_peak_row_stats(
    gray: GrayView<'_>,
    right: bool,
    width: usize,
    low: usize,
    nw: usize,
    margin: usize,
    strip_w: usize,
    peaks: &[usize],
    row_sums: &mut Vec<f32>,
    horizontal: &mut Vec<f64>,
    beyond: &mut Vec<f32>,
    mirrored: &mut Vec<f32>,
) {
    let k = peaks.len();
    row_sums.resize(strip_w, 0.0_f32);
    horizontal.resize(k * nw, 0.0_f64);
    beyond.resize(k * nw, 0.0_f32);
    mirrored.resize(k, 0.0_f32);

    let margin_f32 = margin as f32;
    let inv_low = 1.0_f32 / (low as f32);
    let m_start = if right { 0 } else { width - low };
    let m_end = m_start + low;

    for (pi, &peak) in peaks.iter().enumerate() {
        let r = peak - 2;
        let mut acc = 0.0_f32;
        match gray {
            GrayView::F32Slice { data, width: gw, .. } => {
                let r0 = &data[r * gw..r * gw + gw];
                let r1 = &data[(r + 1) * gw..(r + 2) * gw];
                let r2 = &data[(r + 2) * gw..(r + 3) * gw];
                let r3 = &data[(r + 3) * gw..(r + 4) * gw];
                if !right {
                    for c in 0..strip_w {
                        acc += ((r2[c] + r3[c] - r0[c] - r1[c]).abs() * 0.5_f32).min(50.0_f32);
                        row_sums[c] = acc;
                    }
                } else {
                    for c in 0..strip_w {
                        let sc = width - 1 - c;
                        acc += ((r2[sc] + r3[sc] - r0[sc] - r1[sc]).abs() * 0.5_f32).min(50.0_f32);
                        row_sums[c] = acc;
                    }
                }
                let mut msum = 0.0_f32;
                for c in m_start..m_end {
                    msum += ((r2[c] + r3[c] - r0[c] - r1[c]).abs() * 0.5_f32).min(50.0_f32);
                }
                mirrored[pi] = msum * inv_low;
            }
            GrayView::U8Slice { data, width: gw, .. } => {
                let r0 = &data[r * gw..r * gw + gw];
                let r1 = &data[(r + 1) * gw..(r + 2) * gw];
                let r2 = &data[(r + 2) * gw..(r + 3) * gw];
                let r3 = &data[(r + 3) * gw..(r + 4) * gw];
                if !right {
                    for c in 0..strip_w {
                        let d = (r2[c] as i32 + r3[c] as i32 - r0[c] as i32 - r1[c] as i32).abs();
                        acc += ((d as f32) * 0.5_f32).min(50.0_f32);
                        row_sums[c] = acc;
                    }
                } else {
                    for c in 0..strip_w {
                        let sc = width - 1 - c;
                        let d =
                            (r2[sc] as i32 + r3[sc] as i32 - r0[sc] as i32 - r1[sc] as i32).abs();
                        acc += ((d as f32) * 0.5_f32).min(50.0_f32);
                        row_sums[c] = acc;
                    }
                }
                let mut msum = 0.0_f32;
                for c in m_start..m_end {
                    let d = (r2[c] as i32 + r3[c] as i32 - r0[c] as i32 - r1[c] as i32).abs();
                    msum += ((d as f32) * 0.5_f32).min(50.0_f32);
                }
                mirrored[pi] = msum * inv_low;
            }
            _ => {
                if !right {
                    for c in 0..strip_w {
                        acc += seam_at(gray, r, c);
                        row_sums[c] = acc;
                    }
                } else {
                    for c in 0..strip_w {
                        acc += seam_at(gray, r, width - 1 - c);
                        row_sums[c] = acc;
                    }
                }
                let mut msum = 0.0_f32;
                for c in m_start..m_end {
                    msum += seam_at(gray, r, c);
                }
                mirrored[pi] = msum * inv_low;
            }
        }

        let hrow = &mut horizontal[pi * nw..(pi + 1) * nw];
        let brow = &mut beyond[pi * nw..(pi + 1) * nw];
        for j in 0..nw {
            let w = low + j;
            // NumPy divides float32 `sums` by int64 `widths`, promoting to float64.
            hrow[j] = (row_sums[w - 1] as f64) / (w as f64);
            brow[j] = (row_sums[w + margin] - row_sums[w]) / margin_f32;
        }
    }
}

fn fill_vertical_range(
    gray: GrayView<'_>,
    right: bool,
    width: usize,
    low: usize,
    nw: usize,
    lo_start: usize,
    hi_end: usize,
    vertical: &mut Vec<f32>,
) {
    let vrows = hi_end - lo_start + 1;
    vertical.resize(vrows * nw, 0.0_f32);
    let col_base = if right {
        width - low - 2
    } else {
        low - 2
    };
    match gray {
        GrayView::F32Slice { data, width: gw, .. } => {
            for vi in 0..vrows {
                let r = lo_start + vi;
                let srow = &data[r * gw..r * gw + gw];
                let voff = vi * nw;
                if vi == 0 {
                    for j in 0..nw {
                        let sc = if right { col_base - j } else { col_base + j };
                        vertical[voff + j] =
                            ((srow[sc + 2] + srow[sc + 3] - srow[sc] - srow[sc + 1]).abs()
                                * 0.5_f32)
                                .min(50.0_f32);
                    }
                } else {
                    let poff = (vi - 1) * nw;
                    for j in 0..nw {
                        let sc = if right { col_base - j } else { col_base + j };
                        let seam = ((srow[sc + 2] + srow[sc + 3] - srow[sc] - srow[sc + 1]).abs()
                            * 0.5_f32)
                            .min(50.0_f32);
                        vertical[voff + j] = vertical[poff + j] + seam;
                    }
                }
            }
        }
        GrayView::U8Slice { data, width: gw, .. } => {
            for vi in 0..vrows {
                let r = lo_start + vi;
                let srow = &data[r * gw..r * gw + gw];
                let voff = vi * nw;
                if vi == 0 {
                    for j in 0..nw {
                        let sc = if right { col_base - j } else { col_base + j };
                        let d = (srow[sc + 2] as i32 + srow[sc + 3] as i32
                            - srow[sc] as i32
                            - srow[sc + 1] as i32)
                            .abs();
                        vertical[voff + j] = ((d as f32) * 0.5_f32).min(50.0_f32);
                    }
                } else {
                    let poff = (vi - 1) * nw;
                    for j in 0..nw {
                        let sc = if right { col_base - j } else { col_base + j };
                        let d = (srow[sc + 2] as i32 + srow[sc + 3] as i32
                            - srow[sc] as i32
                            - srow[sc + 1] as i32)
                            .abs();
                        let seam = ((d as f32) * 0.5_f32).min(50.0_f32);
                        vertical[voff + j] = vertical[poff + j] + seam;
                    }
                }
            }
        }
        _ => {
            for vi in 0..vrows {
                let r = lo_start + vi;
                let voff = vi * nw;
                if vi == 0 {
                    for j in 0..nw {
                        let sc = if right { col_base - j } else { col_base + j };
                        let d = (gray.get_f32(r, sc + 2) + gray.get_f32(r, sc + 3)
                            - gray.get_f32(r, sc)
                            - gray.get_f32(r, sc + 1))
                        .abs();
                        vertical[voff + j] = (d * 0.5_f32).min(50.0_f32);
                    }
                } else {
                    let poff = (vi - 1) * nw;
                    for j in 0..nw {
                        let sc = if right { col_base - j } else { col_base + j };
                        let d = (gray.get_f32(r, sc + 2) + gray.get_f32(r, sc + 3)
                            - gray.get_f32(r, sc)
                            - gray.get_f32(r, sc + 1))
                        .abs();
                        let seam = (d * 0.5_f32).min(50.0_f32);
                        vertical[voff + j] = vertical[poff + j] + seam;
                    }
                }
            }
        }
    }
}

fn edge_windows_contig(
    gray: GrayView<'_>,
    transpose: bool,
    scratch: &mut Scratch,
    candidates: &mut Vec<(f64, Rect)>,
) {
    let (height, width) = gray.shape();
    let low = py_round(width as f64 * 0.11).max(0) as usize;
    let high = py_round(width as f64 * 0.32).max(0) as usize;
    if low < 20 || height < 80 || high < low {
        return;
    }
    let margin = low / 2;
    let strip_w = (high + 2 + margin).min(width);
    let nw = high - low + 1;
    if nw == 0 || strip_w <= high + margin || strip_w <= high + 1 {
        return;
    }
    let seam_rows = height - 3;
    let h_f64 = height as f64;
    let w_f64 = width as f64;
    let min_size = h_f64 * 0.10;
    let max_size = h_f64 * 0.42;

    for right in [false, true] {
        // Pass 1: profile across only `low - 6` columns.
        compute_profile(gray, right, low, width, &mut scratch.profile);

        let peaks = &mut scratch.peaks;
        peaks.clear();
        let profile = &scratch.profile;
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
        for p in peaks.iter_mut() {
            *p += 2;
        }

        // Collect valid pairs first so we know exact `[lo_start, hi_end]` for `vertical`.
        let pairs = &mut scratch.pairs;
        pairs.clear();
        let mut min_top = usize::MAX;
        let mut max_bottom = 0usize;
        for ti in 0..peaks.len() {
            let top = peaks[ti];
            for bi in (ti + 1)..peaks.len() {
                let bottom = peaks[bi];
                let h_val = (bottom - top) as f64;
                if h_val >= min_size && h_val <= max_size {
                    pairs.push((ti, bi, top, bottom));
                    min_top = min_top.min(top);
                    max_bottom = max_bottom.max(bottom);
                }
            }
        }
        if pairs.is_empty() {
            continue;
        }

        // Pass 2: `horizontal`, `beyond`, and `mirrored` ONLY on the `<= 40` peak rows.
        fill_peak_row_stats(
            gray,
            right,
            width,
            low,
            nw,
            margin,
            strip_w,
            peaks,
            &mut scratch.row_sums,
            &mut scratch.horizontal,
            &mut scratch.beyond,
            &mut scratch.mirrored,
        );

        // Pass 3: `vertical` prefix sums ONLY across the row span touched by valid pairs.
        let lo_start = if transpose {
            min_top.saturating_sub(margin)
        } else {
            min_top + 1
        };
        let hi_end = if transpose {
            (max_bottom + margin).min(height - 1)
        } else {
            max_bottom - 3
        };
        fill_vertical_range(
            gray,
            right,
            width,
            low,
            nw,
            lo_start,
            hi_end,
            &mut scratch.vertical,
        );

        let horizontal = &scratch.horizontal;
        let beyond = &scratch.beyond;
        let mirrored = &scratch.mirrored;
        let vertical = &scratch.vertical;

        let pair_best = &mut scratch.pair_best;
        pair_best.clear();
        pair_best.reserve(pairs.len());
        for &(ti, bi, top, bottom) in pairs.iter() {
            let h = bottom - top;
            let h_val = h as f64;
            let denom = (h - 4) as f64;
            let t_hoff = ti * nw;
            let b_hoff = bi * nw;
            let t_voff = (top + 1 - lo_start) * nw;
            let b_voff = (bottom - 3 - lo_start) * nw;
            let twin = mirrored[ti].min(mirrored[bi]) as f64;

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
                let d1 = (ratio / ASPECT_4_3 - 1.0).abs();
                let d2 = (ratio / ASPECT_16_9 - 1.0).abs();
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

        // Descending sort matching `scores.max(axis=1).argsort()[::-1]`.
        pair_best.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut taken: Vec<Rect> = Vec::with_capacity(4);
        for &(mut score, top, bottom, j) in pair_best.iter() {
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
            if taken.iter().any(|&other| overlap(rect, other) >= 0.70) {
                continue;
            }
            taken.push(rect);
            if transpose {
                let lo = top.saturating_sub(margin);
                let hi = (bottom + margin).min(height - 1);
                let cont = ((vertical[(hi - lo_start) * nw + j]
                    - vertical[(bottom - 1 - lo_start) * nw + j]
                    + vertical[(top - lo_start) * nw + j]
                    - vertical[(lo - lo_start) * nw + j]) as f64)
                    / ((2 * margin) as f64);
                score -= 0.4 * cont;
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
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_inset(h: usize, w: usize, r0: usize, r1: usize, c0: usize, c1: usize) -> Vec<u8> {
        let mut img = vec![30u8; h * w];
        for r in r0..r1 {
            for c in c0..c1 {
                img[r * w + c] = 200;
            }
        }
        img
    }

    #[test]
    fn test_flat_frame_empty() {
        let img = vec![120u8; 540 * 960];
        let v = GrayView::U8Slice {
            data: &img,
            height: 540,
            width: 960,
        };
        assert!(edge_windows(v, false).is_empty());
        assert!(edge_windows(v, true).is_empty());
    }

    #[test]
    fn test_left_and_right_insets() {
        let left = make_inset(540, 960, 200, 340, 0, 249);
        let lv = GrayView::U8Slice {
            data: &left,
            height: 540,
            width: 960,
        };
        let res = edge_windows(lv, false);
        assert!(!res.is_empty());
        assert!(res[0].0 > 20.0);
        assert!(res[0].1 .0 < 0.01);

        let right = make_inset(540, 960, 180, 360, 720, 960);
        let rv = GrayView::U8Slice {
            data: &right,
            height: 540,
            width: 960,
        };
        let rres = edge_windows(rv, false);
        assert!(!rres.is_empty());
        assert!(rres[0].1 .0 > 0.70);
    }

    #[test]
    fn test_top_inset_and_fused_mean() {
        let top = make_inset(540, 960, 0, 135, 360, 600);
        let tv = GrayView::U8Slice {
            data: &top,
            height: 540,
            width: 960,
        };
        let res = inset_edge_windows(&[tv, tv]);
        assert!(!res.is_empty());
        assert!(res.iter().any(|(_, r)| r.1 < 0.02));
    }
}

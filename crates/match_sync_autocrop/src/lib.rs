pub mod core;
pub mod edge_windows;
pub mod geometry;

#[cfg(feature = "extension-module")]
mod py_bindings {
    use crate::core::{GrayView, Rect, FULL};
    use crate::edge_windows as ew;
    use crate::geometry as geo;
    use pyo3::buffer::PyBuffer;
    use pyo3::exceptions::{PyTypeError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::types::{PyBytes, PyFloat};

    enum BufferGuard {
        F32(PyBuffer<f32>),
        U8(PyBuffer<u8>),
    }

    fn acquire_guard(obj: &Bound<'_, PyAny>) -> PyResult<(BufferGuard, usize, usize)> {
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

    fn guard_to_view(guard: &BufferGuard, height: usize, width: usize) -> GrayView<'_> {
        match guard {
            BufferGuard::F32(buf) => {
                if let Some(nn) = buf.as_slice_ptr() {
                    // SAFETY: Caller keeps `guard` alive across the read-only pass and
                    // executes no Python code while holding the slice.
                    let data = unsafe { nn.as_ref() };
                    GrayView::F32Slice {
                        data,
                        height,
                        width,
                    }
                } else {
                    let strides = buf.strides();
                    GrayView::F32Strided {
                        base: buf.buf_ptr() as *const u8,
                        height,
                        width,
                        stride_y: strides[0],
                        stride_x: strides[1],
                    }
                }
            }
            BufferGuard::U8(buf) => {
                if let Some(nn) = buf.as_slice_ptr() {
                    // SAFETY: Caller keeps `guard` alive across the read-only pass and
                    // executes no Python code while holding the slice.
                    let data = unsafe { nn.as_ref() };
                    GrayView::U8Slice {
                        data,
                        height,
                        width,
                    }
                } else {
                    let strides = buf.strides();
                    GrayView::U8Strided {
                        base: buf.buf_ptr() as *const u8,
                        height,
                        width,
                        stride_y: strides[0],
                        stride_x: strides[1],
                    }
                }
            }
        }
    }

    fn acquire_guard_list(
        frames: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<(BufferGuard, usize, usize)>> {
        let mut guards = Vec::new();
        let mut expected_shape: Option<(usize, usize)> = None;
        for item in frames.try_iter()? {
            let obj = item?;
            let (guard, h, w) = acquire_guard(&obj)?;
            if let Some(exp) = expected_shape {
                if (h, w) != exp {
                    return Err(PyValueError::new_err(
                        "all frames must share the same (height, width) shape",
                    ));
                }
            } else {
                expected_shape = Some((h, w));
            }
            guards.push((guard, h, w));
        }
        Ok(guards)
    }

    fn extract_py_float(item: &Bound<'_, PyAny>) -> Option<f64> {
        if let Ok(v) = item.extract::<f64>() {
            return Some(v);
        }
        let fobj = item.py().get_type::<PyFloat>().call1((item,)).ok()?;
        fobj.extract::<f64>().ok()
    }

    /// 1. `clamp(rect)` matching Python `autocrop.clamp` including any 4-item iterable.
    #[pyfunction]
    fn clamp(rect: &Bound<'_, PyAny>) -> Rect {
        if rect.is_none() {
            return FULL;
        }
        let Ok(iter) = rect.try_iter() else {
            return FULL;
        };
        let mut vals = [0.0_f64; 4];
        let mut count = 0usize;
        for item in iter {
            let Ok(item) = item else {
                return FULL;
            };
            if count >= 4 {
                return FULL;
            }
            let Some(v) = extract_py_float(&item) else {
                return FULL;
            };
            vals[count] = v;
            count += 1;
        }
        if count != 4 {
            return FULL;
        }
        geo::clamp_raw(vals[0], vals[1], vals[2], vals[3])
    }

    /// 2. `overlap(a, b)`
    #[pyfunction]
    fn overlap(a: Rect, b: Rect) -> f64 {
        geo::overlap(a, b)
    }

    /// 3. `nearby(first, second)`
    #[pyfunction]
    fn nearby(first: Rect, second: Rect) -> bool {
        geo::nearby(first, second)
    }

    /// 4. `merge_boxes(boxes)`
    #[pyfunction]
    fn merge_boxes(boxes: Vec<Rect>) -> Vec<Rect> {
        geo::merge_boxes(&boxes)
    }

    /// 5. `seed(face, facing, aspect, width, height)`
    #[pyfunction]
    fn seed(face: Rect, facing: f64, aspect: f64, width: f64, height: f64) -> Option<Rect> {
        geo::seed(face, facing, aspect, width, height)
    }

    /// 6. `widen(rect, grow)`
    #[pyfunction]
    fn widen(rect: Rect, grow: f64) -> Rect {
        geo::widen(rect, grow)
    }

    /// 7. `edge_windows(gray_2d, transpose)`
    #[pyfunction]
    fn edge_windows(
        py: Python<'_>,
        gray: &Bound<'_, PyAny>,
        transpose: bool,
    ) -> PyResult<Vec<(f64, Rect)>> {
        let (guard, h, w) = acquire_guard(gray)?;
        let view = guard_to_view(&guard, h, w);
        Ok(py.detach(|| ew::edge_windows(view, transpose)))
    }

    /// 8. `inset_edge_windows(frames)`
    #[pyfunction]
    fn inset_edge_windows(
        py: Python<'_>,
        frames: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<(f64, Rect)>> {
        let guards = acquire_guard_list(frames)?;
        if guards.is_empty() {
            return Ok(Vec::new());
        }
        let views: Vec<GrayView<'_>> = guards
            .iter()
            .map(|(g, h, w)| guard_to_view(g, *h, *w))
            .collect();
        Ok(py.detach(|| ew::inset_edge_windows(&views)))
    }

    /// 9. `inset_region_check(last_2d, reference_opt, rect) -> (shared, too_white)`
    #[pyfunction]
    fn inset_region_check(
        py: Python<'_>,
        last: &Bound<'_, PyAny>,
        reference: Option<&Bound<'_, PyAny>>,
        rect: Rect,
    ) -> PyResult<(bool, bool)> {
        let (last_guard, lh, lw) = acquire_guard(last)?;
        let ref_guard = match reference {
            Some(obj) if !obj.is_none() => Some(acquire_guard(obj)?),
            _ => None,
        };
        let last_view = guard_to_view(&last_guard, lh, lw);
        let ref_view = ref_guard
            .as_ref()
            .map(|(g, rh, rw)| guard_to_view(g, *rh, *rw));
        Ok(py.detach(|| geo::inset_region_check(last_view, ref_view, rect)))
    }

    /// 10. `region_mean_f32(frames, rect) -> (h, w, bytes)`
    #[pyfunction]
    fn region_mean_f32<'py>(
        py: Python<'py>,
        frames: &Bound<'py, PyAny>,
        rect: Rect,
    ) -> PyResult<(usize, usize, Bound<'py, PyBytes>)> {
        let guards = acquire_guard_list(frames)?;
        if guards.is_empty() {
            return Ok((0, 0, PyBytes::new(py, &[])));
        }
        let views: Vec<GrayView<'_>> = guards
            .iter()
            .map(|(g, h, w)| guard_to_view(g, *h, *w))
            .collect();
        let (ch, cw, bytes) = py.detach(|| geo::region_mean_f32(&views, rect));
        Ok((ch, cw, PyBytes::new(py, &bytes)))
    }

    /// 11. `border_score(gray_2d, rect)`
    #[pyfunction]
    fn border_score(py: Python<'_>, gray: &Bound<'_, PyAny>, rect: Rect) -> PyResult<f64> {
        let (guard, h, w) = acquire_guard(gray)?;
        let view = guard_to_view(&guard, h, w);
        Ok(py.detach(|| geo::border_score(view, rect)))
    }

    /// 12. `stillness(motion_2d, rect)`
    #[pyfunction]
    fn stillness(py: Python<'_>, motion: &Bound<'_, PyAny>, rect: Rect) -> PyResult<f64> {
        let (guard, h, w) = acquire_guard(motion)?;
        let view = guard_to_view(&guard, h, w);
        Ok(py.detach(|| geo::stillness(view, rect)))
    }

    /// 13. `snap(gray_2d, rect_opt, tolerance=0.03)`
    #[pyfunction]
    #[pyo3(signature = (gray, rect, tolerance = 0.03))]
    fn snap(
        py: Python<'_>,
        gray: &Bound<'_, PyAny>,
        rect: Option<Rect>,
        tolerance: f64,
    ) -> PyResult<Option<Rect>> {
        let (guard, h, w) = acquire_guard(gray)?;
        let view = guard_to_view(&guard, h, w);
        Ok(py.detach(|| geo::snap(view, rect, tolerance)))
    }

    /// 14. `camera_edges(gray_2d, rect)`
    #[pyfunction]
    fn camera_edges(py: Python<'_>, gray: &Bound<'_, PyAny>, rect: Rect) -> PyResult<Rect> {
        let (guard, h, w) = acquire_guard(gray)?;
        let view = guard_to_view(&guard, h, w);
        Ok(py.detach(|| geo::camera_edges(view, rect)))
    }

    /// 15. `select_general_crop(frames, steady_boxes)`
    #[pyfunction]
    fn select_general_crop(
        py: Python<'_>,
        frames: &Bound<'_, PyAny>,
        steady_boxes: Vec<Rect>,
    ) -> PyResult<Option<(usize, Rect)>> {
        let guards = acquire_guard_list(frames)?;
        if guards.len() < 2 || steady_boxes.is_empty() {
            return Ok(None);
        }
        let views: Vec<GrayView<'_>> = guards
            .iter()
            .map(|(g, h, w)| guard_to_view(g, *h, *w))
            .collect();
        Ok(py.detach(|| geo::select_general_crop(&views, &steady_boxes)))
    }

    #[pymodule(name = "_autocrop_rs")]
    fn autocrop_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(clamp, m)?)?;
        m.add_function(wrap_pyfunction!(overlap, m)?)?;
        m.add_function(wrap_pyfunction!(nearby, m)?)?;
        m.add_function(wrap_pyfunction!(merge_boxes, m)?)?;
        m.add_function(wrap_pyfunction!(seed, m)?)?;
        m.add_function(wrap_pyfunction!(widen, m)?)?;
        m.add_function(wrap_pyfunction!(edge_windows, m)?)?;
        m.add_function(wrap_pyfunction!(inset_edge_windows, m)?)?;
        m.add_function(wrap_pyfunction!(inset_region_check, m)?)?;
        m.add_function(wrap_pyfunction!(region_mean_f32, m)?)?;
        m.add_function(wrap_pyfunction!(border_score, m)?)?;
        m.add_function(wrap_pyfunction!(stillness, m)?)?;
        m.add_function(wrap_pyfunction!(snap, m)?)?;
        m.add_function(wrap_pyfunction!(camera_edges, m)?)?;
        m.add_function(wrap_pyfunction!(select_general_crop, m)?)?;
        Ok(())
    }
}

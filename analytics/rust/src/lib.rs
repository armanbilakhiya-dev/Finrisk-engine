pub mod kernel;

#[cfg(feature = "python")]
mod python {
    use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    use crate::kernel::{mc_pnl, Portfolio};

    fn bad(msg: String) -> PyErr {
        PyValueError::new_err(msg)
    }

    /// Same arguments and result as finrisk_analytics.montecarlo.mc_pnl_kernel.
    #[pyfunction]
    #[pyo3(signature = (z, spots, chol, horizon_days, stock_qty, opt_under, opt_is_call,
                        opt_strike, opt_T, opt_sigma, opt_size, opt_value0, rate))]
    #[allow(non_snake_case, clippy::too_many_arguments)]
    fn mc_pnl_kernel<'py>(
        py: Python<'py>,
        z: PyReadonlyArray2<'py, f64>,
        spots: PyReadonlyArray1<'py, f64>,
        chol: PyReadonlyArray2<'py, f64>,
        horizon_days: f64,
        stock_qty: PyReadonlyArray1<'py, f64>,
        opt_under: PyReadonlyArray1<'py, i64>,
        opt_is_call: PyReadonlyArray1<'py, bool>,
        opt_strike: PyReadonlyArray1<'py, f64>,
        opt_T: PyReadonlyArray1<'py, f64>,
        opt_sigma: PyReadonlyArray1<'py, f64>,
        opt_size: PyReadonlyArray1<'py, f64>,
        opt_value0: PyReadonlyArray1<'py, f64>,
        rate: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let spots = spots.as_array().to_vec();
        let n = spots.len();

        let z_view = z.as_array();
        let (n_paths, z_cols) = z_view.dim();
        if z_cols != n {
            return Err(bad(format!("z must have shape (n_paths, {n}), got ({n_paths}, {z_cols})")));
        }
        let chol_view = chol.as_array();
        if chol_view.dim() != (n, n) {
            return Err(bad(format!("chol must have shape ({n}, {n}), got {:?}", chol_view.dim())));
        }
        let stock_qty = stock_qty.as_array().to_vec();
        if stock_qty.len() != n {
            return Err(bad("stock_qty must have one entry per asset".to_string()));
        }

        let under_raw = opt_under.as_array().to_vec();
        let m = under_raw.len();
        let is_call = opt_is_call.as_array().to_vec();
        let strike = opt_strike.as_array().to_vec();
        let t_years = opt_T.as_array().to_vec();
        let sigma = opt_sigma.as_array().to_vec();
        let size = opt_size.as_array().to_vec();
        let value0 = opt_value0.as_array().to_vec();
        for (name, len) in [
            ("opt_is_call", is_call.len()),
            ("opt_strike", strike.len()),
            ("opt_T", t_years.len()),
            ("opt_sigma", sigma.len()),
            ("opt_size", size.len()),
            ("opt_value0", value0.len()),
        ] {
            if len != m {
                return Err(bad(format!("{name} must have length {m}, got {len}")));
            }
        }
        let mut under = Vec::with_capacity(m);
        for &u in &under_raw {
            if u < 0 || (u as usize) >= n {
                return Err(bad("opt_under holds an asset index out of range".to_string()));
            }
            under.push(u as usize);
        }

        let t_new: Vec<f64> = t_years.iter().map(|t| t - horizon_days / 365.0).collect();
        let chol_std = chol_view.as_standard_layout();
        let chol_flat = chol_std.as_slice().ok_or_else(|| bad("chol layout error".to_string()))?;
        let z_std = z_view.as_standard_layout();
        let z_flat = z_std.as_slice().ok_or_else(|| bad("z layout error".to_string()))?;

        let p = Portfolio {
            spots: &spots,
            chol: chol_flat,
            sqrt_h: horizon_days.sqrt(),
            stock_qty: &stock_qty,
            opt_under: &under,
            opt_is_call: &is_call,
            opt_strike: &strike,
            opt_t_new: &t_new,
            opt_sigma: &sigma,
            opt_size: &size,
            opt_value0: &value0,
            rate,
        };
        Ok(mc_pnl(z_flat, n_paths, &p).into_pyarray(py))
    }

    #[pymodule]
    fn finrisk_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(mc_pnl_kernel, m)?)?;
        Ok(())
    }
}

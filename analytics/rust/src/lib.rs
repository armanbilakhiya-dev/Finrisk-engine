pub mod kernel;
pub mod seeded;

#[cfg(feature = "python")]
mod python {
    use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    use crate::kernel::{mc_pnl, Portfolio};
    use crate::seeded::mc_pnl_seeded;

    fn bad(msg: impl Into<String>) -> PyErr {
        PyValueError::new_err(msg.into())
    }

    /// Validated, owned copies of the small input arrays.
    struct Owned {
        spots: Vec<f64>,
        chol: Vec<f64>,
        stock_qty: Vec<f64>,
        under: Vec<usize>,
        is_call: Vec<bool>,
        strike: Vec<f64>,
        t_new: Vec<f64>,
        sigma: Vec<f64>,
        size: Vec<f64>,
        value0: Vec<f64>,
        sqrt_h: f64,
    }

    impl Owned {
        #[allow(non_snake_case, clippy::too_many_arguments)]
        fn build(
            spots: &PyReadonlyArray1<'_, f64>,
            chol: &PyReadonlyArray2<'_, f64>,
            horizon_days: f64,
            stock_qty: &PyReadonlyArray1<'_, f64>,
            opt_under: &PyReadonlyArray1<'_, i64>,
            opt_is_call: &PyReadonlyArray1<'_, bool>,
            opt_strike: &PyReadonlyArray1<'_, f64>,
            opt_T: &PyReadonlyArray1<'_, f64>,
            opt_sigma: &PyReadonlyArray1<'_, f64>,
            opt_size: &PyReadonlyArray1<'_, f64>,
            opt_value0: &PyReadonlyArray1<'_, f64>,
        ) -> PyResult<Self> {
            let spots = spots.as_array().to_vec();
            let n = spots.len();

            let chol_view = chol.as_array();
            if chol_view.dim() != (n, n) {
                return Err(bad(format!("chol must have shape ({n}, {n}), got {:?}", chol_view.dim())));
            }
            let chol_std = chol_view.as_standard_layout();
            let chol_flat = chol_std
                .as_slice()
                .ok_or_else(|| bad("chol layout error"))?
                .to_vec();

            let stock_qty = stock_qty.as_array().to_vec();
            if stock_qty.len() != n {
                return Err(bad("stock_qty must have one entry per asset"));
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
                    return Err(bad("opt_under holds an asset index out of range"));
                }
                under.push(u as usize);
            }
            let t_new = t_years.iter().map(|t| t - horizon_days / 365.0).collect();

            Ok(Self {
                spots,
                chol: chol_flat,
                stock_qty,
                under,
                is_call,
                strike,
                t_new,
                sigma,
                size,
                value0,
                sqrt_h: horizon_days.sqrt(),
            })
        }

        fn portfolio(&self, rate: f64) -> Portfolio<'_> {
            Portfolio {
                spots: &self.spots,
                chol: &self.chol,
                sqrt_h: self.sqrt_h,
                stock_qty: &self.stock_qty,
                opt_under: &self.under,
                opt_is_call: &self.is_call,
                opt_strike: &self.strike,
                opt_t_new: &self.t_new,
                opt_sigma: &self.sigma,
                opt_size: &self.size,
                opt_value0: &self.value0,
                rate,
            }
        }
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
        let n = spots.as_array().len();
        let z_view = z.as_array();
        let (n_paths, z_cols) = z_view.dim();
        if z_cols != n {
            return Err(bad(format!("z must have shape (n_paths, {n}), got ({n_paths}, {z_cols})")));
        }
        let owned = Owned::build(
            &spots, &chol, horizon_days, &stock_qty, &opt_under, &opt_is_call,
            &opt_strike, &opt_T, &opt_sigma, &opt_size, &opt_value0,
        )?;
        let z_std = z_view.as_standard_layout();
        let z_flat = z_std.as_slice().ok_or_else(|| bad("z layout error"))?;
        let p = owned.portfolio(rate);
        Ok(mc_pnl(z_flat, n_paths, &p).into_pyarray(py))
    }

    /// Like mc_pnl_kernel, but the normals are generated inside Rust from `seed`.
    /// Deterministic per seed and independent of thread count.
    #[pyfunction]
    #[pyo3(signature = (n_paths, seed, spots, chol, horizon_days, stock_qty, opt_under,
                        opt_is_call, opt_strike, opt_T, opt_sigma, opt_size, opt_value0,
                        rate, n_threads=None))]
    #[allow(non_snake_case, clippy::too_many_arguments)]
    fn mc_pnl_kernel_seeded<'py>(
        py: Python<'py>,
        n_paths: usize,
        seed: u64,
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
        n_threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let owned = Owned::build(
            &spots, &chol, horizon_days, &stock_qty, &opt_under, &opt_is_call,
            &opt_strike, &opt_T, &opt_sigma, &opt_size, &opt_value0,
        )?;
        let p = owned.portfolio(rate);
        let out = match n_threads {
            None => py.detach(|| mc_pnl_seeded(n_paths, seed, &p)),
            Some(0) => return Err(bad("n_threads must be at least 1")),
            Some(k) => {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(k)
                    .build()
                    .map_err(|e| bad(format!("could not build thread pool: {e}")))?;
                py.detach(|| pool.install(|| mc_pnl_seeded(n_paths, seed, &p)))
            }
        };
        Ok(out.into_pyarray(py))
    }

    #[pymodule]
    fn finrisk_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(mc_pnl_kernel, m)?)?;
        m.add_function(wrap_pyfunction!(mc_pnl_kernel_seeded, m)?)?;
        Ok(())
    }
}

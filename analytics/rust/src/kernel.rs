//! Pure-Rust Monte Carlo kernel. No Python types here, so `cargo test`
//! does not need Python. Mirrors finrisk_analytics.montecarlo.mc_pnl_kernel.

use std::f64::consts::SQRT_2;

/// Standard normal CDF: 0.5 * erfc(-x / sqrt(2)), the identity scipy's ndtr uses.
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * libm::erfc(-x / SQRT_2)
}

/// Black-Scholes price. t <= 0 means expired: intrinsic value.
pub fn bs_price(s: f64, k: f64, t: f64, r: f64, sigma: f64, is_call: bool) -> f64 {
    if t <= 0.0 {
        return if is_call { (s - k).max(0.0) } else { (k - s).max(0.0) };
    }
    let sqrt_t = t.sqrt();
    let d1 = ((s / k).ln() + (r + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t);
    let d2 = d1 - sigma * sqrt_t;
    let disc = (-r * t).exp();
    if is_call {
        s * norm_cdf(d1) - k * disc * norm_cdf(d2)
    } else {
        k * disc * norm_cdf(-d2) - s * norm_cdf(-d1)
    }
}

/// Everything the kernel needs except the random normals.
pub struct Portfolio<'a> {
    pub spots: &'a [f64],
    pub chol: &'a [f64], // n*n, row-major, lower triangular
    pub sqrt_h: f64,
    pub stock_qty: &'a [f64],
    pub opt_under: &'a [usize],
    pub opt_is_call: &'a [bool],
    pub opt_strike: &'a [f64],
    pub opt_t_new: &'a [f64], // years left AFTER the horizon (can be <= 0)
    pub opt_sigma: &'a [f64],
    pub opt_size: &'a [f64],
    pub opt_value0: &'a [f64],
    pub rate: f64,
}

impl Portfolio<'_> {
    /// P&L of one path. `z` holds this path's n normals; `s_t` is scratch space of length n.
    pub fn pnl(&self, z: &[f64], s_t: &mut [f64]) -> f64 {
        let n = self.spots.len();
        for i in 0..n {
            let mut acc = 0.0;
            for j in 0..n {
                acc += self.chol[i * n + j] * z[j];
            }
            s_t[i] = self.spots[i] * (self.sqrt_h * acc).exp();
        }
        let mut stock_sum = 0.0;
        for i in 0..n {
            stock_sum += (s_t[i] - self.spots[i]) * self.stock_qty[i];
        }
        let mut opt_sum = 0.0;
        for i in 0..self.opt_under.len() {
            let v = bs_price(
                s_t[self.opt_under[i]],
                self.opt_strike[i],
                self.opt_t_new[i],
                self.rate,
                self.opt_sigma[i],
                self.opt_is_call[i],
            );
            opt_sum += (v - self.opt_value0[i]) * self.opt_size[i];
        }
        stock_sum + opt_sum
    }
}

/// P&L for every path. `z` is row-major (n_paths, n_assets).
pub fn mc_pnl(z: &[f64], n_paths: usize, p: &Portfolio) -> Vec<f64> {
    let n = p.spots.len();
    let mut s_t = vec![0.0; n];
    let mut out = Vec::with_capacity(n_paths);
    for k in 0..n_paths {
        out.push(p.pnl(&z[k * n..(k + 1) * n], &mut s_t));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cdf_known_values() {
        assert_eq!(norm_cdf(0.0), 0.5);
        assert!((norm_cdf(1.96) - 0.9750021048517795).abs() < 1e-12);
        for x in [-3.0, -0.5, 0.7, 2.2] {
            assert!((norm_cdf(x) + norm_cdf(-x) - 1.0).abs() < 1e-15);
        }
    }

    #[test]
    fn bs_known_call_value() {
        // S=K=100, T=1, r=5%, sigma=20% -> 10.4506 (standard textbook value)
        let c = bs_price(100.0, 100.0, 1.0, 0.05, 0.2, true);
        assert!((c - 10.450583572185565).abs() < 1e-9, "got {c}");
    }

    #[test]
    fn put_call_parity() {
        let (s, k, t, r, sig) = (123.4, 130.0, 0.37, 0.02, 0.31);
        let c = bs_price(s, k, t, r, sig, true);
        let p = bs_price(s, k, t, r, sig, false);
        assert!((c - p - (s - k * (-r * t).exp())).abs() < 1e-12);
    }

    #[test]
    fn expired_is_intrinsic() {
        assert_eq!(bs_price(110.0, 100.0, 0.0, 0.02, 0.3, true), 10.0);
        assert_eq!(bs_price(110.0, 100.0, -0.5, 0.02, 0.3, false), 0.0);
        assert_eq!(bs_price(90.0, 100.0, -0.5, 0.02, 0.3, false), 10.0);
    }

    #[test]
    fn zero_z_gives_only_option_revaluation() {
        // 2 assets, identity chol, one put on asset 1, z = 0 so S_T = spots.
        let spots = [100.0, 50.0];
        let chol = [1.0, 0.0, 0.0, 1.0];
        let p = Portfolio {
            spots: &spots,
            chol: &chol,
            sqrt_h: 1.0,
            stock_qty: &[10.0, 20.0],
            opt_under: &[1],
            opt_is_call: &[false],
            opt_strike: &[55.0],
            opt_t_new: &[0.25],
            opt_sigma: &[0.3],
            opt_size: &[100.0],
            opt_value0: &[6.0],
            rate: 0.02,
        };
        let out = mc_pnl(&[0.0, 0.0], 1, &p);
        let expected = (bs_price(50.0, 55.0, 0.25, 0.02, 0.3, false) - 6.0) * 100.0;
        assert!((out[0] - expected).abs() < 1e-12);
    }
}

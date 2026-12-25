//! Seeded, parallel Monte Carlo: normals are generated inside Rust.
//! Deterministic for a given seed and independent of thread count, because
//! the paths are cut into fixed blocks and each block has its own generator.

use rayon::prelude::*;
use std::f64::consts::PI;

use crate::kernel::Portfolio;

pub const BLOCK_PATHS: usize = 2048;
const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const INV_2_53: f64 = 1.0 / 9007199254740992.0;

fn mix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(GAMMA);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(state: u64) -> Self {
        Self { state }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(GAMMA);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Fill `out` with standard normals (Box-Muller, two per pair of uniforms).
    pub fn fill_normals(&mut self, out: &mut [f64]) {
        let mut i = 0;
        while i < out.len() {
            let u1 = ((self.next_u64() >> 11) + 1) as f64 * INV_2_53; // in (0, 1]
            let u2 = (self.next_u64() >> 11) as f64 * INV_2_53; // in [0, 1)
            let radius = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * PI * u2;
            out[i] = radius * theta.cos();
            if i + 1 < out.len() {
                out[i + 1] = radius * theta.sin();
            }
            i += 2;
        }
    }
}

fn block_rng(seed: u64, block: usize) -> SplitMix64 {
    SplitMix64::new(mix64(mix64(seed) ^ mix64(block as u64 + 1)))
}

/// P&L for n_paths simulated paths. Runs on rayon's current thread pool.
pub fn mc_pnl_seeded(n_paths: usize, seed: u64, p: &Portfolio) -> Vec<f64> {
    let n = p.spots.len();
    let mut out = vec![0.0; n_paths];
    out.par_chunks_mut(BLOCK_PATHS)
        .enumerate()
        .for_each(|(b, chunk)| {
            let mut rng = block_rng(seed, b);
            let mut z = vec![0.0; chunk.len() * n];
            rng.fill_normals(&mut z);
            let mut s_t = vec![0.0; n];
            for (k, slot) in chunk.iter_mut().enumerate() {
                *slot = p.pnl(&z[k * n..(k + 1) * n], &mut s_t);
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn portfolio<'a>(chol: &'a [f64], spots: &'a [f64]) -> Portfolio<'a> {
        Portfolio {
            spots,
            chol,
            sqrt_h: 1.0,
            stock_qty: &[100.0, 50.0],
            opt_under: &[0],
            opt_is_call: &[true],
            opt_strike: &[150.0],
            opt_t_new: &[0.3],
            opt_sigma: &[0.23],
            opt_size: &[100.0],
            opt_value0: &[8.68],
            rate: 0.02,
        }
    }

    #[test]
    fn normals_have_mean_zero_variance_one() {
        let mut rng = SplitMix64::new(12345);
        let mut z = vec![0.0; 1_000_001]; // odd length on purpose
        rng.fill_normals(&mut z);
        let n = z.len() as f64;
        let mean = z.iter().sum::<f64>() / n;
        let var = z.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
        // standard errors are about 1e-3 (mean) and 1.4e-3 (variance): 5 sigma tolerances
        assert!(mean.abs() < 5e-3, "mean {mean}");
        assert!((var - 1.0).abs() < 7e-3, "var {var}");
    }

    #[test]
    fn same_seed_same_result_different_seed_differs() {
        let chol = [0.01, 0.0, 0.004, 0.01];
        let spots = [142.7, 143.5];
        let p = portfolio(&chol, &spots);
        let a = mc_pnl_seeded(5000, 7, &p);
        let b = mc_pnl_seeded(5000, 7, &p);
        let c = mc_pnl_seeded(5000, 8, &p);
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn independent_of_thread_count() {
        let chol = [0.01, 0.0, 0.004, 0.01];
        let spots = [142.7, 143.5];
        let p = portfolio(&chol, &spots);
        let n_paths = 3 * BLOCK_PATHS + 123; // not a multiple of the block size
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| mc_pnl_seeded(n_paths, 99, &p))
        };
        let one = run(1);
        assert_eq!(one.len(), n_paths);
        assert_eq!(one, run(3));
        assert_eq!(one, run(4));
    }
}

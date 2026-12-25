# finrisk_rs: Rust Monte Carlo kernel

A small PyO3 extension module that computes the Monte Carlo P&L kernel used by
`finrisk_analytics.montecarlo`. It is optional: without it the NumPy kernel is used
and everything else works the same.

## What it speeds up, and what it does not

Only the compute-heavy kernel: correlated returns, price shocks and Black-Scholes
revaluation over many paths. It does not change Redis or Python I/O, the worker loop,
or anything else in the tick-to-alert path, so it says nothing about whole-system latency.
Measure the kernel speedup yourself (Task 4) before quoting any factor.

## Build

Needs Rust (rustup), and Python 3.10 or newer. Verified here with Python 3.14, PyO3 0.27
and the numpy crate 0.27.

    source "$HOME/.cargo/env"
    conda deactivate                  # maturin refuses to run with both conda and a venv active
    unset CONDA_PREFIX
    source analytics/.venv/bin/activate
    pip install maturin
    cd analytics/rust
    maturin develop --release

`maturin develop` installs `finrisk_rs` into the active venv. Always use `--release`;
a debug build is much slower.

## Test

    cd analytics/rust && cargo test                              # CDF, pricing, generator, thread independence
    cd analytics && python -m pytest tests/test_rust_parity.py   # Rust against the NumPy kernel

The parity tests skip themselves when `finrisk_rs` is not installed.

## Use from Python

    from finrisk_analytics.montecarlo import mc_pnl_kernel, kernel_backend
    kernel_backend()          # "rust" or "numpy"

`mc_pnl_kernel` picks the backend. Set `FINRISK_USE_RUST=0` to force NumPy.

The module also exposes two functions directly:

- `finrisk_rs.mc_pnl_kernel(z, spots, chol, horizon_days, stock_qty, opt_under, opt_is_call,
  opt_strike, opt_T, opt_sigma, opt_size, opt_value0, rate)` takes the normals `z` from the
  caller, so it can be compared with the NumPy kernel to about 1e-11.
- `finrisk_rs.mc_pnl_kernel_seeded(n_paths, seed, spots, chol, horizon_days, stock_qty,
  opt_under, opt_is_call, opt_strike, opt_T, opt_sigma, opt_size, opt_value0, rate,
  n_threads=None)` generates the normals inside Rust and runs in parallel with rayon.

## Things to know

- The seeded function uses its own generator (SplitMix64 plus Box-Muller), so for a given
  seed it does not produce NumPy's numbers. It agrees with NumPy statistically, not path by
  path. It is fine for Monte Carlo and is not a cryptographic generator.
- Seeded results are deterministic for a seed and do not depend on the thread count: paths
  are cut into fixed blocks of 2048 and each block has its own generator. `n_threads` exists
  to test that and to benchmark scaling.
- Shape and length mismatches raise `ValueError`, as in NumPy. A wrong dtype or array
  dimension raises `TypeError` from the argument conversion.
- Options with `opt_T - horizon_days/365 <= 0` are valued at intrinsic value, same as NumPy.
  The wrapper `monte_carlo_var` drops options already expired at `as_of` before calling.

"""Rust kernel vs the NumPy reference. Skipped where finrisk_rs is not built."""
import numpy as np
import pytest

finrisk_rs = pytest.importorskip("finrisk_rs")

from finrisk_analytics.montecarlo import mc_pnl_kernel_numpy


def make_inputs(rng, n_assets, n_opts, horizon=1.0):
    a = rng.normal(size=(n_assets, n_assets))
    cov = (a @ a.T + np.eye(n_assets)) * 1e-5          # positive definite
    spots = rng.uniform(50.0, 400.0, n_assets)
    under = rng.integers(0, n_assets, n_opts).astype(np.int64)
    return dict(
        spots=spots,
        chol=np.linalg.cholesky(cov),
        horizon_days=horizon,
        stock_qty=rng.integers(-200, 200, n_assets).astype(np.float64),
        opt_under=under,
        opt_is_call=rng.random(n_opts) < 0.5,
        opt_strike=spots[under] * rng.uniform(0.8, 1.2, n_opts),
        opt_T=rng.uniform(0.02, 1.0, n_opts),
        opt_sigma=rng.uniform(0.1, 0.6, n_opts),
        opt_size=rng.integers(-5, 6, n_opts) * 100.0,
        opt_value0=rng.uniform(0.0, 20.0, n_opts),
        rate=0.02,
    )


def both(z, kw):
    return mc_pnl_kernel_numpy(z, **kw), finrisk_rs.mc_pnl_kernel(z, **kw)


def assert_parity(a, b):
    assert a.shape == b.shape
    np.testing.assert_allclose(b, a, rtol=1e-9, atol=1e-9)


# ---------- exact parity: caller supplies z ----------

@pytest.mark.parametrize("n_assets,n_opts,horizon",
                         [(1, 0, 1.0), (1, 2, 1.0), (2, 1, 1.0),
                          (3, 4, 10.0), (5, 3, 1.0), (4, 6, 5.0)])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_parity_random_portfolios(n_assets, n_opts, horizon, seed):
    rng = np.random.default_rng(seed)
    kw = make_inputs(rng, n_assets, n_opts, horizon)
    z = rng.standard_normal((5_000, n_assets))
    assert_parity(*both(z, kw))


def test_parity_expired_and_expiring_options():
    """opt_T <= 0 passed straight in, and T exactly equal to the horizon (T_new == 0)."""
    rng = np.random.default_rng(5)
    kw = make_inputs(rng, 3, 5, 1.0)
    kw["opt_T"] = np.array([0.0, -0.3, 1.0 / 365.0, 0.001, 0.5])
    kw["opt_is_call"] = np.array([True, False, True, False, True])
    z = rng.standard_normal((5_000, 3))
    assert_parity(*both(z, kw))


def test_parity_non_contiguous_z():
    rng = np.random.default_rng(6)
    kw = make_inputs(rng, 3, 2)
    z_fortran = rng.standard_normal((3, 4_000)).T            # not C-contiguous
    z_strided = rng.standard_normal((8_000, 3))[::2]         # strided rows
    for z in (z_fortran, z_strided):
        assert not z.flags["C_CONTIGUOUS"]
        assert_parity(*both(z, kw))


def test_zero_paths_gives_empty_result():
    kw = make_inputs(np.random.default_rng(7), 3, 2)
    a, b = both(np.zeros((0, 3)), kw)
    assert a.shape == b.shape == (0,)


# ---------- validation: same ValueError cases as the NumPy kernel ----------

# each entry breaks one input; `or z` returns z because dict.update returns None
BAD_CASES = {
    "z_columns":      lambda kw, z: z[:, :2],
    "chol_shape":     lambda kw, z: kw.update(chol=kw["chol"][:2, :2]) or z,
    "stock_qty_len":  lambda kw, z: kw.update(stock_qty=kw["stock_qty"][:2]) or z,
    "opt_is_call":    lambda kw, z: kw.update(opt_is_call=kw["opt_is_call"][:1]) or z,
    "opt_strike":     lambda kw, z: kw.update(opt_strike=kw["opt_strike"][:1]) or z,
    "opt_T":          lambda kw, z: kw.update(opt_T=kw["opt_T"][:1]) or z,
    "opt_sigma":      lambda kw, z: kw.update(opt_sigma=kw["opt_sigma"][:1]) or z,
    "opt_size":       lambda kw, z: kw.update(opt_size=kw["opt_size"][:1]) or z,
    "opt_value0":     lambda kw, z: kw.update(opt_value0=kw["opt_value0"][:1]) or z,
    "opt_under_high": lambda kw, z: kw.update(opt_under=np.array([0, 3])) or z,
    "opt_under_neg":  lambda kw, z: kw.update(opt_under=np.array([-1, 0])) or z,
}


@pytest.mark.parametrize("case", sorted(BAD_CASES))
def test_validation_raises_value_error_in_both(case):
    rng = np.random.default_rng(9)
    kw = make_inputs(rng, 3, 2)
    z = BAD_CASES[case](kw, rng.standard_normal((100, 3)))
    with pytest.raises(ValueError):
        mc_pnl_kernel_numpy(z, **kw)
    with pytest.raises(ValueError):
        finrisk_rs.mc_pnl_kernel(z, **kw)


def test_wrong_dtype_or_ndim_raises_instead_of_panicking():
    """NumPy says ValueError here; PyO3's argument conversion says TypeError. A panic
    would surface as pyo3_runtime.PanicException, which this does not catch."""
    rng = np.random.default_rng(10)
    kw = make_inputs(rng, 3, 2)
    z = rng.standard_normal((100, 3))
    with pytest.raises((TypeError, ValueError)):
        finrisk_rs.mc_pnl_kernel(z.astype(np.float32), **kw)
    with pytest.raises((TypeError, ValueError)):
        finrisk_rs.mc_pnl_kernel(z[:, 0], **kw)


# ---------- seeded version ----------

def seeded(n_paths, seed, kw, **extra):
    return finrisk_rs.mc_pnl_kernel_seeded(n_paths, seed, **kw, **extra)


def test_seeded_reproducible_and_seed_sensitive():
    kw = make_inputs(np.random.default_rng(11), 3, 3)
    a = seeded(10_000, 5, kw)
    assert a.shape == (10_000,) and a.dtype == np.float64
    assert np.array_equal(a, seeded(10_000, 5, kw))
    assert not np.array_equal(a, seeded(10_000, 6, kw))


def test_seeded_independent_of_thread_count():
    kw = make_inputs(np.random.default_rng(12), 4, 3)
    n = 7_000                                  # not a multiple of the 2048-path block
    ref = seeded(n, 77, kw, n_threads=1)
    for threads in (2, 3, None):
        assert np.array_equal(ref, seeded(n, 77, kw, n_threads=threads))


def test_seeded_edge_cases():
    kw = make_inputs(np.random.default_rng(13), 2, 1)
    assert seeded(0, 1, kw).shape == (0,)
    with pytest.raises(ValueError):
        seeded(10, 1, kw, n_threads=0)
    kw_bad = dict(kw, chol=kw["chol"][:1, :1])
    with pytest.raises(ValueError):
        seeded(10, 1, kw_bad)


def test_seeded_matches_numpy_statistically():
    """Different random streams, so compare distributions, not paths.

    Standard error of a sample quantile: sqrt(p(1-p)/N) / f(q), with the density f(q)
    estimated from the NumPy sample. The difference of two independent estimates has
    sqrt(2) times that error; allow 4 of those. Seeds are fixed, so the test is
    deterministic and the 4-sigma margin is only there to rule out a lucky pass.
    """
    rng = np.random.default_rng(2024)
    kw = make_inputs(rng, 3, 3, 1.0)
    n = 1_000_000
    ref = mc_pnl_kernel_numpy(rng.standard_normal((n, 3)), **kw)
    got = seeded(n, 11, kw)

    p = 0.05
    q_ref, q_got = np.quantile(ref, p), np.quantile(got, p)
    h = 0.05 * ref.std()
    density = np.mean(np.abs(ref - q_ref) < h) / (2 * h)
    se_q = np.sqrt(p * (1 - p) / n) / density
    assert abs(q_got - q_ref) < 4 * np.sqrt(2) * se_q

    se_mean = ref.std() / np.sqrt(n)
    assert abs(got.mean() - ref.mean()) < 4 * np.sqrt(2) * se_mean


# ---------- wrapper level: same seed, both backends ----------

from finrisk_analytics.montecarlo import kernel_backend, monte_carlo_var
from test_montecarlo_var import AS_OF, HIST, PRICES, REAL_CONFIG    # reuse existing fixtures


@pytest.mark.parametrize("as_of", ["2017-12-01", AS_OF])   # put alive / put already expired
@pytest.mark.parametrize("horizon", [1, 10])
def test_wrapper_same_seed_both_backends(monkeypatch, as_of, horizon):
    out = {}
    for flag, backend in (("0", "numpy"), ("1", "rust")):
        monkeypatch.setenv("FINRISK_USE_RUST", flag)
        assert kernel_backend() == backend
        out[flag] = monte_carlo_var(REAL_CONFIG, PRICES, as_of, HIST,
                                    n_paths=50_000, horizon_days=horizon, seed=3)
    for key in ("var", "expected_shortfall"):
        assert out["1"][key] == pytest.approx(out["0"][key], rel=1e-9)
    assert out["1"]["n_paths"] == out["0"]["n_paths"] == 50_000

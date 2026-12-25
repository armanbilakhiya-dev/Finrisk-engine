"""mc_pnl_kernel picks Rust or NumPy. These tests run with or without finrisk_rs built."""
import sys

import numpy as np
import pytest

from finrisk_analytics import montecarlo as mc


def small_inputs():
    rng = np.random.default_rng(3)
    z = rng.standard_normal((2_000, 2))
    kw = dict(
        spots=np.array([100.0, 50.0]),
        chol=np.linalg.cholesky(np.array([[1.0, 0.3], [0.3, 2.0]]) * 1e-4),
        horizon_days=1,
        stock_qty=np.array([10.0, -5.0]),
        opt_under=np.array([0]),
        opt_is_call=np.array([True]),
        opt_strike=np.array([105.0]),
        opt_T=np.array([0.2]),
        opt_sigma=np.array([0.3]),
        opt_size=np.array([100.0]),
        opt_value0=np.array([2.0]),
        rate=0.02,
    )
    return z, kw


def test_env_zero_forces_numpy(monkeypatch):
    monkeypatch.setenv("FINRISK_USE_RUST", "0")
    z, kw = small_inputs()
    assert mc.kernel_backend() == "numpy"
    assert np.array_equal(mc.mc_pnl_kernel(z, **kw), mc.mc_pnl_kernel_numpy(z, **kw))


def test_missing_module_falls_back_to_numpy(monkeypatch):
    monkeypatch.delenv("FINRISK_USE_RUST", raising=False)
    monkeypatch.setitem(sys.modules, "finrisk_rs", None)   # makes `import finrisk_rs` fail
    z, kw = small_inputs()
    assert mc.kernel_backend() == "numpy"
    assert np.array_equal(mc.mc_pnl_kernel(z, **kw), mc.mc_pnl_kernel_numpy(z, **kw))


def test_default_uses_rust_when_built(monkeypatch):
    pytest.importorskip("finrisk_rs")
    monkeypatch.delenv("FINRISK_USE_RUST", raising=False)
    z, kw = small_inputs()
    assert mc.kernel_backend() == "rust"
    np.testing.assert_allclose(mc.mc_pnl_kernel(z, **kw),
                               mc.mc_pnl_kernel_numpy(z, **kw), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("flag", ["0", "1"])
def test_value_errors_are_the_same_on_both_backends(monkeypatch, flag):
    monkeypatch.setenv("FINRISK_USE_RUST", flag)
    z, kw = small_inputs()
    with pytest.raises(ValueError):
        mc.mc_pnl_kernel(z[:, :1], **kw)                     # wrong z columns
    with pytest.raises(ValueError):
        mc.mc_pnl_kernel(z, **dict(kw, opt_under=np.array([2])))   # index out of range
    with pytest.raises(ValueError):
        mc.mc_pnl_kernel(z, **dict(kw, opt_strike=np.array([1.0, 2.0])))

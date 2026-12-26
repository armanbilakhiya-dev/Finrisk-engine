"""Benchmark the Monte Carlo kernel: NumPy vs Rust (finrisk_rs).

Run from analytics/:   python benchmarks/bench_montecarlo.py [--threads N] [--reps 20]

Inputs are captured from monte_carlo_var itself (a spy replaces the kernel for one tiny
call), so the benchmark runs on exactly the arrays production code builds.

What is timed (seconds, time.perf_counter, warm-up discarded):
  numpy_kernel         NumPy kernel, given z                      (z generation NOT included)
  rust_kernel          Rust parity kernel, given the same z       (like for like with the above)
  numpy_with_normals   NumPy generates z, then runs the kernel
  rust_seeded          Rust generates its own normals in parallel, then the kernel
                       (different random generator than NumPy, so compare VaR statistically)
"""
import argparse
import gc
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ANALYTICS = ROOT / "analytics"
sys.path.insert(0, str(ANALYTICS))

SIZES = [10_000, 100_000, 1_000_000]
AS_OF = "2017-09-15"      # both options are alive on this date
PARITY_TOL = 1e-8


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception:
        return ""


def read_first(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def machine_info(threads_label):
    lscpu = sh("lscpu")
    model = next((ln.split(":", 1)[1].strip() for ln in lscpu.splitlines()
                  if ln.startswith("Model name")), "unknown")
    cores = next((ln.split(":", 1)[1].strip() for ln in lscpu.splitlines()
                  if ln.startswith("Core(s) per socket")), "?")
    return {
        "date": datetime.now().isoformat(timespec="seconds"),
        "cpu_model": model,
        "physical_cores": cores,
        "logical_cpus": os.cpu_count(),
        "governor": read_first("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "power_profile": sh("powerprofilesctl get"),
        "epp": read_first("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference"),
        "ac_online": sh("cat /sys/class/power_supply/AC*/online"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": __import__("scipy").__version__,
        "rustc": sh("rustc --version"),
        "git_commit": sh(f"git -C {ROOT} rev-parse --short HEAD"),
        "git_dirty": bool(sh(f"git -C {ROOT} status --porcelain")),
        "rayon_threads_requested": threads_label,
        "openblas_threads_env": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
    }


def capture_kernel_args():
    """Run monte_carlo_var once with a spy kernel and return the real kernel arguments."""
    import finrisk_analytics.montecarlo as mc

    config = json.loads((ROOT / "config" / "portfolio.json").read_text())
    history = pd.read_csv(ANALYTICS / "data" / "history_daily.csv",
                          index_col=0, parse_dates=True)
    row = history.loc[:pd.Timestamp(AS_OF)].iloc[-1]
    prices = {t: float(row[t]) for t in history.columns}

    captured = {}
    original = mc.mc_pnl_kernel

    def spy(*args):
        captured["args"] = args
        return mc.mc_pnl_kernel_numpy(*args)

    mc.mc_pnl_kernel = spy
    try:
        mc.monte_carlo_var(config, prices, AS_OF, history, n_paths=1000, seed=0)
    finally:
        mc.mc_pnl_kernel = original
    return mc, captured["args"]


def timeit(fn, reps, warmup=3):
    for _ in range(warmup):
        fn()
    gc.collect()
    gc.disable()
    times = []
    try:
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
    finally:
        gc.enable()
    a = np.array(times)
    return {"median_s": float(np.median(a)), "p95_s": float(np.percentile(a, 95)),
            "min_s": float(a.min()), "reps": len(times), "times_s": times}


def var_es(pnl, conf=0.95):
    var = float(np.percentile(pnl, (1 - conf) * 100))
    return var, float(pnl[pnl <= var].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=None,
                    help="rayon threads for the seeded Rust kernel (sets RAYON_NUM_THREADS)")
    ap.add_argument("--reps", type=int, default=20, help="repetitions (10k paths uses 5x)")
    args = ap.parse_args()

    if args.threads is not None:
        os.environ["RAYON_NUM_THREADS"] = str(args.threads)   # must precede first rayon use
    label = args.threads if args.threads is not None else "default"

    try:
        import finrisk_rs as rs
    except ImportError:
        sys.exit("finrisk_rs is not installed: build it first (analytics/rust/README.md)")

    mc, kargs = capture_kernel_args()
    rest = list(kargs[1:])                 # everything except z
    rest[2] = float(rest[2])               # horizon_days
    rest[-1] = float(rest[-1])             # rate
    n_assets = len(rest[0])
    n_opts = len(rest[4])
    print(f"assets={n_assets} live options={n_opts} backend threads={label}")
    assert n_assets == 2 and n_opts == 2, "expected the real 2 stocks + 2 options portfolio"

    # 1. Parity first: a speed number is meaningless if the answers differ.
    z = np.random.default_rng(1).standard_normal((100_000, n_assets))
    diff = float(np.max(np.abs(mc.mc_pnl_kernel_numpy(z, *rest) - rs.mc_pnl_kernel(z, *rest))))
    print(f"parity: max |numpy - rust| over 100,000 paths = {diff:.3e}")
    if diff > PARITY_TOL:
        sys.exit(f"parity check FAILED ({diff:.3e} > {PARITY_TOL:.0e}); not timing anything")

    results = {}
    for n in SIZES:
        reps = args.reps * 5 if n <= 10_000 else args.reps
        z = np.random.default_rng(2).standard_normal((n, n_assets))
        row = {}
        row["numpy_kernel"] = timeit(lambda: mc.mc_pnl_kernel_numpy(z, *rest), reps)
        row["rust_kernel"] = timeit(lambda: rs.mc_pnl_kernel(z, *rest), reps)

        def numpy_with_normals():
            zz = np.random.default_rng(3).standard_normal((n, n_assets))
            return mc.mc_pnl_kernel_numpy(zz, *rest)

        row["numpy_with_normals"] = timeit(numpy_with_normals, reps)
        row["rust_seeded"] = timeit(lambda: rs.mc_pnl_kernel_seeded(n, 12345, *rest), reps)

        v_np, es_np = var_es(numpy_with_normals())
        v_rs, es_rs = var_es(rs.mc_pnl_kernel_seeded(n, 12345, *rest))
        row["answers"] = {"numpy_var": v_np, "numpy_es": es_np,
                          "rust_seeded_var": v_rs, "rust_seeded_es": es_rs,
                          "var_rel_diff": abs(v_rs - v_np) / abs(v_np)}
        results[str(n)] = row

    out = {"meta": machine_info(label), "as_of": AS_OF, "parity_max_abs_diff": diff,
           "results": results}
    path = ANALYTICS / "benchmarks" / "raw" / f"montecarlo_threads_{label}.json"
    path.write_text(json.dumps(out, indent=1))

    print(f"\n{'paths':>9} {'np kernel':>10} {'rs kernel':>10} {'speedup':>8} "
          f"{'np+normals':>11} {'rs seeded':>10} {'speedup':>8}   (median ms)")
    for n, r in results.items():
        m = {k: r[k]["median_s"] * 1e3 for k in
             ("numpy_kernel", "rust_kernel", "numpy_with_normals", "rust_seeded")}
        print(f"{int(n):>9,} {m['numpy_kernel']:>10.2f} {m['rust_kernel']:>10.2f} "
              f"{m['numpy_kernel'] / m['rust_kernel']:>7.1f}x "
              f"{m['numpy_with_normals']:>11.2f} {m['rust_seeded']:>10.2f} "
              f"{m['numpy_with_normals'] / m['rust_seeded']:>7.1f}x")
    print(f"\nVaR(95%) at 1,000,000 paths: numpy {results['1000000']['answers']['numpy_var']:.2f}"
          f"  rust seeded {results['1000000']['answers']['rust_seeded_var']:.2f}"
          f"  (relative diff {results['1000000']['answers']['var_rel_diff']:.4%})")
    print(f"raw numbers written to {path}")


if __name__ == "__main__":
    main()

### Benchmarks

Measured on one laptop (Intel(R) Core(TM) i5-6200U CPU @ 2.30GHz, 2 cores / 4 threads), with the publisher, workers, Redis and Postgres all on the same machine. Method and limits: [`analytics/benchmarks/RESULTS.md`](analytics/benchmarks/RESULTS.md).

| What | Result |
|---|---|
| Monte Carlo kernel, Rust vs NumPy (1,000,000 paths, identical inputs) | 2.1x faster |
| Monte Carlo, Rust generating its own normals (4 threads) vs NumPy | 4.5x faster |
| Analytics worker capacity (Redis in, Redis out) | about 217 ticks/s |
| Tick-to-metric latency p95 at 150 ticks/s | 5 ms |
| Tick-to-metric latency p95 at 200 ticks/s | 58 ms |
| End-to-end sustained rate (analytics worker + backend worker + Postgres) | about 28 ticks/s |
| Tick-to-alert-evaluation latency p95 at 20 ticks/s | 44 ms |

Tick-to-alert is measured to the moment the alert rule is evaluated, not delivery to a browser. The end-to-end limit is the backend worker's per-message database write, not the analytics worker. Numbers come from a single laptop and should not be read as typical of other hardware.

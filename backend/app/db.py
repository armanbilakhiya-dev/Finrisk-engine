import os
import psycopg2
from contextlib import contextmanager
from psycopg2 import pool
from app.schemas import PortfolioMetricsUpdate


def get_db_connection():
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "127.0.0.1"),
        port=int(os.getenv("POSTGRES_PORT", 5433)),
        user=os.getenv("POSTGRES_USER", "finrisk_user"),
        password=os.getenv("POSTGRES_PASSWORD", "finrisk_pass"),
        dbname=os.getenv("POSTGRES_DB", "finrisk_db"),
    )


_db_pool = None


def get_db_pool() -> pool.ThreadedConnectionPool:
    global _db_pool
    if _db_pool is None:
        _db_pool = pool.ThreadedConnectionPool(
            minconn=1,
            maxconn=10,
            host=os.getenv("POSTGRES_HOST", "127.0.0.1"),
            port=int(os.getenv("POSTGRES_PORT", 5433)),
            user=os.getenv("POSTGRES_USER", "finrisk_user"),
            password=os.getenv("POSTGRES_PASSWORD", "finrisk_pass"),
            dbname=os.getenv("POSTGRES_DB", "finrisk_db"),
        )
    return _db_pool


@contextmanager
def get_pooled_connection():
    db_pool = get_db_pool()
    conn = db_pool.getconn()
    try:
        yield conn
    except Exception:
        if not conn.closed:
            conn.rollback()
        raise
    finally:
        db_pool.putconn(conn, close=bool(conn.closed))


def init_db() -> None:
    with get_pooled_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS metrics_history (
                    id SERIAL PRIMARY KEY,
                    portfolio_id TEXT NOT NULL,
                    live_pnl DOUBLE PRECISION NOT NULL,
                    var_1d DOUBLE PRECISION NOT NULL,
                    total_delta DOUBLE PRECISION NOT NULL,
                    recorded_at TIMESTAMPTZ DEFAULT NOW()
                );
            """)
        conn.commit()


def save_metrics_snapshot(metrics: PortfolioMetricsUpdate) -> None:
    with get_pooled_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO metrics_history (portfolio_id, live_pnl, var_1d, total_delta)
                VALUES (%s, %s, %s, %s);
                """,
                (
                    metrics.portfolio_id,
                    metrics.live_pnl,
                    metrics.var_1d,
                    metrics.total_delta,
                ),
            )
        conn.commit()


def get_metrics_history(
    portfolio_id: str,
    limit: int = 50,
) -> list[dict]:
    with get_pooled_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT portfolio_id, live_pnl, var_1d, total_delta, recorded_at
                FROM metrics_history
                WHERE portfolio_id = %s
                ORDER BY recorded_at DESC
                LIMIT %s;
                """,
                (portfolio_id, limit),
            )
            rows = cur.fetchall()

    history = []

    for r in rows:
        history.append({
            "portfolio_id": r[0],
            "live_pnl": r[1],
            "var_1d": r[2],
            "total_delta": r[3],
            "recorded_at": r[4].isoformat(),
        })

    return history
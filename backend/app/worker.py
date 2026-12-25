import redis
from app.schemas import PortfolioMetricsUpdate
from app.replay import get_redis_client
from app.alerts import evaluate_portfolio_rules
from app.db import init_db, save_metrics_snapshot


def run_worker(stream_name: str = "portfolio_metrics") -> None:
    client = get_redis_client()
    init_db()
    last_id = "0-0"
    print(f"Worker listening on stream: {stream_name}...")

    try:
        while True:
            try:
                response = client.xread(
                    streams={stream_name: last_id},
                    count=10,
                    block=5000
                )
            except redis.exceptions.TimeoutError:
                continue

            if not response:
                continue

            for stream, messages in response:
                for msg_id, data in messages:
                    metrics = PortfolioMetricsUpdate.model_validate_json(data["payload"])
                    save_metrics_snapshot(metrics)
                    evaluate_portfolio_rules(client, metrics)
                    print(
                        f"Saved & checked [{msg_id}] -> "
                        f"{metrics.portfolio_id} | PnL: {metrics.live_pnl}"
                    )
                    last_id = msg_id

    except KeyboardInterrupt:
        print("Worker stopped by user.")

    finally:
        client.close()


if __name__ == "__main__":
    run_worker()
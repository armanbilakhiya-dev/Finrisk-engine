from unittest.mock import MagicMock, patch
import redis
from app.worker import run_worker


def test_worker_continues_on_xread_timeout():
    mock_client = MagicMock()
    mock_client.xread.side_effect = [
        redis.exceptions.TimeoutError("Timeout reading from socket"),
        KeyboardInterrupt(),
    ]

    with patch("app.worker.get_redis_client", return_value=mock_client), \
         patch("app.worker.init_db"):
        run_worker()

    assert mock_client.xread.call_count == 2
    mock_client.close.assert_called_once()
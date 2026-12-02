from unittest.mock import Mock

import pytest

from models import runtime


def test_cuda_detection_failure_is_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(
        runtime.ct2, "get_cuda_device_count", Mock(side_effect=RuntimeError("driver unavailable"))
    )

    assert not runtime.is_cuda_available()

    assert "CUDA device count check failed: driver unavailable" in caplog.text

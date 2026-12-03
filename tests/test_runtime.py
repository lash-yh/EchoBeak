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


def test_get_supported_compute_types_cuda_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime.ct2, "get_cuda_device_count", lambda: 2)
    query = Mock(return_value={"float16", "int8_float16"})
    monkeypatch.setattr(runtime.ct2, "get_supported_compute_types", query)

    assert runtime.get_supported_compute_types("cuda", index=1) == {
        "cuda": ["float16", "int8_float16"],
    }
    query.assert_called_once_with(device="cuda", device_index=1)


def test_get_supported_compute_types_cuda_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime.ct2, "get_cuda_device_count", lambda: 0)
    query = Mock()
    monkeypatch.setattr(runtime.ct2, "get_supported_compute_types", query)

    assert runtime.get_supported_compute_types("cuda") == {}
    query.assert_not_called()


def test_get_supported_compute_types_cuda_query_failure_is_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(runtime.ct2, "get_cuda_device_count", lambda: 1)
    query = Mock(side_effect=RuntimeError("driver unavailable"))
    monkeypatch.setattr(runtime.ct2, "get_supported_compute_types", query)

    assert runtime.get_supported_compute_types("cuda") == {}
    assert "CUDA compute type query failed: driver unavailable" in caplog.text


def test_get_supported_compute_types_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime.ct2, "get_supported_compute_types", lambda device: {"float32", "int8"})

    assert runtime.get_supported_compute_types("cpu") == {"cpu": ["float32", "int8"]}


def test_get_supported_compute_types_invalid_device() -> None:
    with pytest.raises(ValueError, match="Dispositivo no soportado"):
        runtime.get_supported_compute_types("gpu")

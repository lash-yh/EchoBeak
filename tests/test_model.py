from unittest.mock import Mock

import pytest

from configuration.profiles import Profile
from errors import TranscriptionError
from models import model as model_manager
from models import runtime


@pytest.fixture
def cuda_library(monkeypatch: pytest.MonkeyPatch) -> Mock:
    load_library = Mock()
    monkeypatch.setattr(runtime.ct2, "get_cuda_device_count", lambda: 1)
    monkeypatch.setattr(
        runtime.ct2,
        "get_supported_compute_types",
        Mock(side_effect=lambda device, device_index=0: {"float16"} if device == "cuda" else {"int8"}),
    )
    monkeypatch.setattr(model_manager.ctypes, "CDLL", load_library)
    return load_library


def test_autoload_whisper_model_uses_cpu_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Mock()
    create_model = Mock(return_value=model)
    load_library = Mock()
    monkeypatch.setattr(runtime.ct2, "get_cuda_device_count", lambda: 0)
    monkeypatch.setattr(model_manager, "WhisperModel", create_model)
    monkeypatch.setattr(model_manager.ctypes, "CDLL", load_library)

    with model_manager.autoload_whisper_model() as loaded:
        assert loaded is model

    create_model.assert_called_once_with("small", device="cpu", compute_type="int8")
    load_library.assert_not_called()
    model.model.unload_model.assert_called_once_with(to_cpu=False)


@pytest.mark.parametrize(
    "supported,compute_type",
    [
        ({"float32"}, "float32"),
        ({"float32", "float16"}, "float16"),
        ({"float32", "float16", "int8_float16"}, "int8_float16"),
    ],
)
def test_autoload_whisper_model_uses_gpu_and_unloads_model(
    monkeypatch: pytest.MonkeyPatch, cuda_library: Mock, supported: set[str], compute_type: str,
) -> None:
    model = Mock()
    create_model = Mock(return_value=model)
    monkeypatch.setattr(
        runtime.ct2, "get_supported_compute_types", Mock(return_value=supported)
    )
    monkeypatch.setattr(model_manager, "WhisperModel", create_model)

    with model_manager.autoload_whisper_model() as loaded:
        assert loaded is model
        model.model.unload_model.assert_not_called()

    create_model.assert_called_once_with("medium", device="cuda", compute_type=compute_type)
    cuda_library.assert_called_once_with("libcublas.so.12", mode=model_manager.ctypes.RTLD_GLOBAL)
    model.model.unload_model.assert_called_once_with(to_cpu=False)


def test_missing_cublas_falls_back_to_cpu(
    monkeypatch: pytest.MonkeyPatch, cuda_library: Mock, caplog: pytest.LogCaptureFixture,
) -> None:
    cuda_library.side_effect = OSError("libcublas.so.12 missing")
    create_model = Mock(return_value=Mock())
    monkeypatch.setattr(model_manager, "WhisperModel", create_model)

    with model_manager.autoload_whisper_model() as loaded:
        assert loaded is create_model.return_value

    create_model.assert_called_once_with("small", device="cpu", compute_type="int8")
    assert "libcublas.so.12 missing" in caplog.text


@pytest.mark.parametrize(
    "gpu_error",
    [RuntimeError("CUDA failed"), OSError("CUDA library missing"), ValueError("unsupported FP16")],
)
def test_gpu_load_failure_falls_back_to_cpu(
    monkeypatch: pytest.MonkeyPatch, cuda_library: Mock, gpu_error: Exception,
) -> None:
    cpu_model = Mock()

    def create_model(size: str, *, device: str, compute_type: str) -> object:
        if device == "cuda":
            raise gpu_error
        assert (size, device, compute_type) == ("small", "cpu", "int8")
        return cpu_model

    create = Mock(side_effect=create_model)
    monkeypatch.setattr(model_manager, "WhisperModel", create)

    with model_manager.autoload_whisper_model() as loaded:
        assert loaded is cpu_model

    assert create.call_count == 2
    cuda_library.assert_called_once()


@pytest.mark.parametrize(
    "cuda_result",
    [
        pytest.param(RuntimeError("CUDA capability query failed"), id="query-failure"),
        pytest.param(set(), id="empty"),
        pytest.param({"bfloat16"}, id="no-preferred-type"),
    ],
)
def test_autoload_skips_cuda_without_a_preferred_compute_type(
    monkeypatch: pytest.MonkeyPatch, cuda_library: Mock, caplog: pytest.LogCaptureFixture,
    cuda_result: set[str] | RuntimeError,
) -> None:
    cpu_model = Mock()

    def query_compute_types(device: str, device_index: int = 0) -> set[str]:
        if device == "cpu":
            return {"float32"}
        if isinstance(cuda_result, RuntimeError):
            raise cuda_result
        return cuda_result

    create = Mock(return_value=cpu_model)
    monkeypatch.setattr(runtime.ct2, "get_supported_compute_types", query_compute_types)
    monkeypatch.setattr(model_manager, "WhisperModel", create)

    with model_manager.autoload_whisper_model() as loaded:
        assert loaded is cpu_model

    create.assert_called_once_with("small", device="cpu", compute_type="default")
    cuda_library.assert_not_called()
    cpu_model.model.unload_model.assert_called_once_with(to_cpu=False)
    assert "No preferred CUDA compute type reported" in caplog.text


def test_cuda_detection_failure_uses_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    def detection_error() -> int:
        raise RuntimeError("CUDA driver unavailable")

    create_model = Mock(return_value=Mock())
    monkeypatch.setattr(runtime.ct2, "get_cuda_device_count", detection_error)
    monkeypatch.setattr(model_manager, "WhisperModel", create_model)

    with model_manager.autoload_whisper_model():
        pass

    create_model.assert_called_once_with("small", device="cpu", compute_type="int8")


def test_gpu_usage_error_does_not_start_cpu(
    monkeypatch: pytest.MonkeyPatch, cuda_library: Mock,
) -> None:
    create_model = Mock(return_value=Mock())
    monkeypatch.setattr(model_manager, "WhisperModel", create_model)

    with pytest.raises(RuntimeError, match="transcription failed"):
        with model_manager.autoload_whisper_model():
            raise RuntimeError("transcription failed")

    create_model.assert_called_once_with("medium", device="cuda", compute_type="float16")
    cuda_library.assert_called_once()
    create_model.return_value.model.unload_model.assert_called_once_with(to_cpu=False)


def test_model_cleanup_failure_is_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    model = Mock()
    model.model.unload_model.side_effect = RuntimeError("model unload failed")
    monkeypatch.setattr(model_manager, "WhisperModel", Mock(return_value=model))

    with model_manager.whisper_model("small", "cpu", "int8"):
        pass

    model.model.unload_model.assert_called_once_with(to_cpu=False)
    assert "Failed to unload CTranslate2 model: model unload failed" in caplog.text


@pytest.mark.parametrize("device,compute_type", [("cpu", "int8"), ("cuda", "float16"), ("cpu", "auto")])
def test_load_whisper_model_uses_profile_settings(
    monkeypatch: pytest.MonkeyPatch, cuda_library: Mock, device: str, compute_type: str,
) -> None:
    profile = Profile("entrevista", "large-v3", device, compute_type, 7)
    model = Mock()
    create_model = Mock(return_value=model)
    monkeypatch.setattr(model_manager, "WhisperModel", create_model)
    monkeypatch.setattr(runtime.ct2, "get_supported_compute_types", lambda *args, **kwargs: {"float16", "int8"})

    with model_manager.load_whisper_model(profile) as loaded:
        assert loaded is model
        model.model.unload_model.assert_not_called()

    create_model.assert_called_once_with("large-v3", device=device, compute_type=compute_type)
    model.model.unload_model.assert_called_once_with(to_cpu=False)


@pytest.mark.parametrize("device,compute_type,reason", [
    ("cpu", "float16", "compute_type"),
    ("cuda", "float16", "no disponible"),
])
def test_profile_reports_incompatible_settings_before_loading(
    monkeypatch: pytest.MonkeyPatch, device: str, compute_type: str, reason: str,
) -> None:
    monkeypatch.setattr(model_manager, "get_supported_compute_types", lambda device: {"cpu": ["int8"]})
    create_model = Mock()
    monkeypatch.setattr(model_manager, "WhisperModel", create_model)

    with pytest.raises(TranscriptionError, match=f"entrevista.*{reason}"):
        with model_manager.load_whisper_model(Profile("entrevista", "medium", device, compute_type, 5)):
            pytest.fail("Unexpected model")

    create_model.assert_not_called()


def test_profile_reports_cuda_loading_failure(monkeypatch: pytest.MonkeyPatch, cuda_library: Mock) -> None:
    profile = Profile("entrevista", "medium", "cuda", "float16", 5)
    failure = RuntimeError("CUDA library missing")
    create_model = Mock(side_effect=failure)
    monkeypatch.setattr(model_manager, "WhisperModel", create_model)

    with pytest.raises(TranscriptionError, match="entrevista.*CUDA library missing") as caught:
        with model_manager.load_whisper_model(profile):
            pytest.fail("Unexpected model")

    assert caught.value.__cause__ is failure
    create_model.assert_called_once_with("medium", device="cuda", compute_type="float16")


def test_load_whisper_model_cpu_profile_works_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    profile = Profile("entrevista", "small", "cpu", "int8", 5)
    model = Mock()
    create_model = Mock(return_value=model)
    monkeypatch.setattr(runtime.ct2, "get_cuda_device_count", lambda: 0)
    monkeypatch.setattr(runtime.ct2, "get_supported_compute_types", lambda device: {"int8", "float32"})
    monkeypatch.setattr(model_manager, "WhisperModel", create_model)

    with model_manager.load_whisper_model(profile) as loaded:
        assert loaded is model

    create_model.assert_called_once_with("small", device="cpu", compute_type="int8")


def test_autoload_whisper_model_cpu_uses_default_without_int8(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Mock()
    create_model = Mock(return_value=model)
    monkeypatch.setattr(runtime.ct2, "get_cuda_device_count", lambda: 0)
    monkeypatch.setattr(runtime.ct2, "get_supported_compute_types", lambda device: {"float32"})
    monkeypatch.setattr(model_manager, "WhisperModel", create_model)

    with model_manager.autoload_whisper_model() as loaded:
        assert loaded is model

    create_model.assert_called_once_with("small", device="cpu", compute_type="default")

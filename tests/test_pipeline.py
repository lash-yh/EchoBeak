from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import main as pipeline
from configuration import manager, storage
from configuration.profiles import Profile
from errors import AudioConversionError, NoiseReductionError, TranscriptionError
from processor import transcriber
from utils import paths as output_paths


@pytest.fixture(autouse=True)
def isolate_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "CONFIG_FILE", tmp_path / "config" / "profiles.toml")
    monkeypatch.setattr(pipeline.shutil, "which", Mock(return_value="/usr/bin/ffmpeg"))


@pytest.mark.parametrize("suffix", [".wav", ".mp4"])
def test_missing_ffmpeg_stops_before_model_loading_and_processing(
    tmp_path, monkeypatch, suffix,
):
    source = tmp_path / f"source{suffix}"
    source.write_bytes(b"original")
    output = tmp_path / "result.md"
    which = Mock(return_value=None)
    load_model = Mock()
    convert = Mock()
    monkeypatch.setattr(pipeline.shutil, "which", which)
    monkeypatch.setattr(pipeline, "autoload_whisper_model", load_model)
    monkeypatch.setattr(pipeline, "convert_to_wav_16_mono", convert)

    with pytest.raises(AudioConversionError, match="ffmpeg not found in PATH"):
        pipeline.transcribe_file(source, output)

    which.assert_called_once_with("ffmpeg")
    load_model.assert_not_called()
    convert.assert_not_called()
    assert source.read_bytes() == b"original"
    assert not output.exists()


def test_pipeline_accumulates_timestamps_and_preserves_text(tmp_path, make_wav, monkeypatch):
    source = make_wav(tmp_path / "source.wav")
    temporary_paths = []

    def convert(path, directory, *, keep_wave=False):
        temporary_paths.append(directory)
        return [make_wav(directory / "a.wav", 2.25), make_wav(directory / "b.wav", 1)]

    monkeypatch.setattr(pipeline, "convert_to_wav_16_mono", convert)
    monkeypatch.setattr(transcriber, "reduce_noise", lambda path, directory: path)
    model = Mock()
    model.supported_languages = ["es", "en", "ja"]
    model.transcribe.side_effect = [
        (iter([SimpleNamespace(start=0.5, end=1.5, text=" primera frase")]), None),
        (iter([SimpleNamespace(start=0.25, end=0.75, text=" canción")]), None),
    ]
    closed = []

    @contextmanager
    def load_model():
        try:
            yield model
        finally:
            closed.append(True)

    monkeypatch.setattr(pipeline, "autoload_whisper_model", load_model)
    output = pipeline.transcribe_file(source, tmp_path / "result.md", language="es")
    assert output.read_text(encoding="utf-8") == (
        "[0.50s -> 1.50s]  primera frase\n[2.50s -> 3.00s]  canción\n"
    )
    assert all(call.kwargs["language"] == "es" for call in model.transcribe.call_args_list)
    assert all(call.kwargs["beam_size"] == 5 for call in model.transcribe.call_args_list)
    assert closed == [True]
    assert source.is_file()
    assert all(not directory.exists() for directory in temporary_paths)


@pytest.mark.parametrize("stage", ["load", "call", "iterate", "clean"])
@pytest.mark.parametrize("keep_wave", [False, True])
def test_pipeline_failures_preserve_cause_and_cleanup(
    tmp_path, make_wav, monkeypatch, stage, keep_wave
):
    source = make_wav(tmp_path / "source.wav")
    output = tmp_path / "result.md"
    output.write_text("existing", encoding="utf-8")
    temporary_paths = []
    failure = NoiseReductionError("noise failed") if stage == "clean" else RuntimeError("model failed")

    def convert(path, directory, *, keep_wave=False):
        temporary_paths.append(directory)
        return [make_wav(directory / "part.wav")]

    def clean(path, directory):
        if stage == "clean":
            raise failure
        return path

    def segments():
        yield SimpleNamespace(start=0, end=0.5, text="partial")
        raise failure

    model = Mock()
    model.supported_languages = ["es", "en", "ja"]
    model.transcribe = Mock(side_effect=failure) if stage == "call" else Mock(return_value=(segments(), None))
    closed = []

    @contextmanager
    def load_model():
        if stage == "load":
            raise failure
        try:
            yield model
        finally:
            closed.append(True)

    monkeypatch.setattr(pipeline, "convert_to_wav_16_mono", convert)
    monkeypatch.setattr(transcriber, "reduce_noise", clean)
    monkeypatch.setattr(pipeline, "autoload_whisper_model", load_model)
    saved_audio = tmp_path / "EchoBeak-Transcription"
    monkeypatch.setattr(output_paths, "_ECHOBEAK_DIR", saved_audio)
    expected = NoiseReductionError if stage == "clean" else TranscriptionError
    with pytest.raises(expected) as caught:
        pipeline.transcribe_file(source, output, noise_reduce=True, keep_wave=keep_wave)
    assert (caught.value is failure) if stage == "clean" else (caught.value.__cause__ is failure)
    assert source.is_file()
    assert output.read_text(encoding="utf-8") == "existing"
    assert not (tmp_path / "result-(1).md").exists()
    assert all(directory.exists() == keep_wave for directory in temporary_paths)
    if keep_wave and stage != "load":
        assert temporary_paths == [saved_audio]
        assert (saved_audio / "part.wav").is_file()
        assert not (saved_audio / "transcript.md").exists()
    assert closed == ([] if stage == "load" else [True])


def test_cli_returns_failure(tmp_path, make_wav, monkeypatch):
    source = make_wav(tmp_path / "source.wav")
    monkeypatch.setattr(
        pipeline, "create_name_trans_path", lambda name, **kwargs: tmp_path / "result.md"
    )
    monkeypatch.setattr(pipeline, "transcribe_file", Mock(side_effect=TranscriptionError("failed")))
    assert pipeline.main([str(source), "result"]) == 1


@pytest.mark.parametrize("options,language", [([], None), (["--language", "es"], "es")])
def test_cli_passes_language_to_pipeline(tmp_path, make_wav, monkeypatch, options, language):
    source = make_wav(tmp_path / "source.wav")
    output = tmp_path / "result.md"
    transcribe = Mock(return_value=output)
    monkeypatch.setattr(pipeline, "create_name_trans_path", lambda name, **kwargs: output)
    monkeypatch.setattr(pipeline, "transcribe_file", transcribe)

    assert pipeline.main([str(source), "result", *options]) == 0
    transcribe.assert_called_once_with(
        source, output, language=language, noise_reduce=False, keep_wave=False
    )


@pytest.mark.parametrize(
    "profile_language,cli_language,expected_language",
    [("es", [], "es"), ("es", ["--language", "en"], "en"), (None, [], None)],
)
def test_cli_loads_the_active_profile_and_uses_its_options(
    tmp_path, make_wav, monkeypatch, profile_language, cli_language, expected_language,
):
    source = make_wav(tmp_path / "source.wav")
    profile = Profile("entrevista", "medium", "cpu", "int8", 7, profile_language)
    manager.create_profile(profile)
    manager.set_active_profile(profile.name_profile)
    model = Mock(supported_languages=["es", "en"])
    model.transcribe.return_value = (iter([]), None)
    automatic_loader = Mock()

    @contextmanager
    def load_model(selected_profile):
        assert selected_profile == profile
        yield model

    monkeypatch.setattr(pipeline, "autoload_whisper_model", automatic_loader)
    monkeypatch.setattr(pipeline, "load_whisper_model", load_model)
    monkeypatch.setattr(pipeline, "convert_to_wav_16_mono", lambda *args, **kwargs: [source])

    assert pipeline.main([str(source), "result", "-o", str(tmp_path), *cli_language]) == 0
    automatic_loader.assert_not_called()
    model.transcribe.assert_called_once_with(str(source), beam_size=7, language=expected_language)
    assert (tmp_path / "result.md").is_file()


@pytest.mark.parametrize(
    "contents,expected_error",
    [
        pytest.param(b'active_profile = "missing"\n', "active_profile", id="missing-active-profile"),
        pytest.param(b'[profiles.entrevista]\nmodel_size = "sma', "TOML inválido", id="truncated-toml"),
        pytest.param(b'[profiles."caf\xc3', "TOML inválido", id="truncated-utf8"),
    ],
)
def test_cli_reports_invalid_profiles_before_loading_a_model(
    tmp_path, make_wav, monkeypatch, caplog, contents, expected_error,
):
    source = make_wav(tmp_path / "source.wav")
    original_audio = source.read_bytes()
    storage.CONFIG_FILE.parent.mkdir()
    storage.CONFIG_FILE.write_bytes(contents)
    automatic_loader = Mock()
    profile_loader = Mock()
    convert = Mock()
    monkeypatch.setattr(pipeline, "autoload_whisper_model", automatic_loader)
    monkeypatch.setattr(pipeline, "load_whisper_model", profile_loader)
    monkeypatch.setattr(pipeline, "convert_to_wav_16_mono", convert)

    assert pipeline.main([str(source), "result", "-o", str(tmp_path)]) == 1
    assert expected_error in caplog.text
    assert "Traceback" not in caplog.text
    automatic_loader.assert_not_called()
    profile_loader.assert_not_called()
    convert.assert_not_called()
    assert storage.CONFIG_FILE.read_bytes() == contents
    assert source.read_bytes() == original_audio
    assert not (tmp_path / "result.md").exists()


@pytest.mark.parametrize("option", ["-o", "--output-dir"])
@pytest.mark.parametrize("path_kind", ["absolute", "relative"])
def test_cli_publishes_in_selected_directory(
    tmp_path, make_wav, monkeypatch, option, path_kind,
):
    source = make_wav(tmp_path / "source.wav")
    original = source.read_bytes()
    monkeypatch.chdir(tmp_path)
    default_dir = tmp_path / "default"
    monkeypatch.setattr(output_paths, "_ECHOBEAK_DIR", default_dir)
    directory = tmp_path / "custom transcripts" / "nested"
    argument = {
        "absolute": str(directory),
        "relative": "custom transcripts/nested",
    }[path_kind]
    model = Mock()
    model.transcribe.side_effect = lambda *args, **kwargs: (
        iter([SimpleNamespace(start=0, end=1, text=" canción")]), None
    )

    @contextmanager
    def load_model():
        yield model

    monkeypatch.setattr(pipeline, "autoload_whisper_model", load_model)
    monkeypatch.setattr(pipeline, "convert_to_wav_16_mono", lambda *args, **kwargs: [source])
    for _ in range(2):
        assert pipeline.main([str(source), "meeting", option, argument]) == 0
    for name in ["meeting.md", "meeting-(1).md"]:
        assert (directory / name).read_text(encoding="utf-8") == (
            "[0.00s -> 1.00s]  canción\n"
        )
    assert source.read_bytes() == original
    assert not default_dir.exists()


@pytest.mark.parametrize("nested", [False, True])
def test_cli_rejects_file_as_output_directory_before_loading_model(
    tmp_path, make_wav, monkeypatch, nested,
):
    source = make_wav(tmp_path / "source.wav")
    destination = tmp_path / "occupied"
    destination.write_text("existing", encoding="utf-8")
    load_model = Mock()
    monkeypatch.setattr(pipeline, "autoload_whisper_model", load_model)
    output_dir = destination / "nested" if nested else destination

    assert pipeline.main([str(source), "meeting", "-o", str(output_dir)]) == 1
    load_model.assert_not_called()
    assert destination.read_text(encoding="utf-8") == "existing"


def test_draft_write_failure_closes_model_and_keeps_io_error(tmp_path, make_wav, monkeypatch):
    from io import StringIO
    from pathlib import Path

    source = make_wav(tmp_path / "source.wav")
    failure = OSError("disk full")
    closed = []
    original_open = Path.open

    class FailingDraft(StringIO):
        def write(self, text):
            raise failure

    def open_file(path, *args, **kwargs):
        if path.name == "transcript.md" and args and args[0] == "w":
            return FailingDraft()
        return original_open(path, *args, **kwargs)

    model = Mock()
    model.supported_languages = ["es", "en", "ja"]
    model.transcribe.return_value = (
        iter([SimpleNamespace(start=0, end=1, text="text")]), None
    )

    @contextmanager
    def load_model():
        try:
            yield model
        finally:
            closed.append(True)

    monkeypatch.setattr(pipeline, "convert_to_wav_16_mono", lambda *args, **kwargs: [source])
    monkeypatch.setattr(transcriber, "reduce_noise", lambda path, directory: path)
    monkeypatch.setattr(pipeline, "autoload_whisper_model", load_model)
    monkeypatch.setattr(Path, "open", open_file)
    with pytest.raises(OSError) as caught:
        pipeline.transcribe_file(source, tmp_path / "output.md")
    assert caught.value is failure
    assert closed == [True]
    assert source.is_file()
    assert not (tmp_path / "output.md").exists()


@pytest.mark.parametrize("noise_reduce", [False, True, "stationary", "non-stationary"])
@pytest.mark.parametrize("keep_wave", [False, True])
def test_processed_chunks_follow_retention_option(
    tmp_path, make_wav, monkeypatch, noise_reduce, keep_wave
):
    source = make_wav(tmp_path / "source.wav")
    paths = []
    cleaned = []

    def convert(path, directory, *, keep_wave=False):
        paths.extend([make_wav(directory / "a.wav"), make_wav(directory / "b.wav")])
        return paths

    def clean(path, directory):
        result = make_wav(directory / f"clean-{path.name}")
        cleaned.append(result)
        return result

    cleaner = Mock(side_effect=clean)
    stationary_cleaner = Mock(side_effect=clean)
    calls = 0

    def transcribe(path, **kwargs):
        nonlocal calls
        if calls:
            assert paths[0].exists() == keep_wave
            if noise_reduce:
                assert cleaned[0].exists() == keep_wave
        expected = cleaned[calls] if noise_reduce else paths[calls]
        assert path == str(expected)
        assert expected.is_file()
        calls += 1

        def segments():
            assert expected.is_file()
            yield SimpleNamespace(start=0, end=1, text="text")
            assert expected.is_file()

        return segments(), None

    @contextmanager
    def load_model():
        yield SimpleNamespace(transcribe=transcribe)
        assert all(path.exists() == keep_wave for path in paths + cleaned)

    monkeypatch.setattr(pipeline, "convert_to_wav_16_mono", convert)
    monkeypatch.setattr(transcriber, "reduce_noise", cleaner)
    monkeypatch.setattr(transcriber, "reduce_noise_stationary", stationary_cleaner)
    monkeypatch.setattr(pipeline, "autoload_whisper_model", load_model)
    saved_audio = tmp_path / "EchoBeak-Transcription"
    monkeypatch.setattr(output_paths, "_ECHOBEAK_DIR", saved_audio)
    pipeline.transcribe_file(
        source, tmp_path / "out.md", noise_reduce=noise_reduce, keep_wave=keep_wave
    )
    assert cleaner.call_count == (2 if noise_reduce and noise_reduce != "stationary" else 0)
    assert stationary_cleaner.call_count == (2 if noise_reduce == "stationary" else 0)
    assert source.is_file()
    if keep_wave:
        assert all(path.parent == saved_audio for path in paths + cleaned)
        assert set(saved_audio.iterdir()) == set(paths + cleaned)
    else:
        assert not saved_audio.exists()


@pytest.mark.parametrize("keep_wave", [False, True])
def test_target_source_stays_in_place_with_audio_retention(
    tmp_path, make_wav, monkeypatch, keep_wave
):
    source = make_wav(tmp_path / "source.wav")
    original = source.read_bytes()
    saved_audio = tmp_path / "EchoBeak-Transcription"
    monkeypatch.setattr(output_paths, "_ECHOBEAK_DIR", saved_audio)
    cleaned = []

    def clean(path, directory):
        assert path == source
        cleaned.append(make_wav(directory / "cleaned.wav"))
        return cleaned[-1]

    model = Mock()
    model.transcribe.return_value = (
        iter([SimpleNamespace(start=0, end=1, text="text")]), None
    )

    @contextmanager
    def load_model():
        yield model

    monkeypatch.setattr(pipeline, "autoload_whisper_model", load_model)
    monkeypatch.setattr(transcriber, "reduce_noise", clean)
    pipeline.transcribe_file(
        source, tmp_path / "out.md", noise_reduce=True, keep_wave=keep_wave
    )
    assert source.read_bytes() == original
    assert cleaned[0].exists() == keep_wave
    if keep_wave:
        assert list(saved_audio.iterdir()) == cleaned


@pytest.mark.parametrize("options,noise_reduce", [
    ([], False),
    (["--noise-reduce"], "non-stationary"),
    (["--noise-reduce", "stationary"], "stationary"),
    (["--noise-reduce", "non-stationary"], "non-stationary"),
])
@pytest.mark.parametrize("keep_wave", [False, True])
def test_cli_passes_audio_options(
    tmp_path, make_wav, monkeypatch, options, noise_reduce, keep_wave,
):
    source = make_wav(tmp_path / "source.wav")
    output = tmp_path / "out.md"
    transcribe = Mock(return_value=output)
    monkeypatch.setattr(pipeline, "create_name_trans_path", lambda name, **kwargs: output)
    monkeypatch.setattr(pipeline, "transcribe_file", transcribe)
    options = options + (["--keep-wave"] if keep_wave else [])
    assert pipeline.main([str(source), "out", *options]) == 0
    transcribe.assert_called_once_with(
        source, output, language=None, noise_reduce=noise_reduce, keep_wave=keep_wave
    )


def test_cli_rejects_invalid_noise_mode_before_processing(tmp_path, make_wav, monkeypatch):
    source = make_wav(tmp_path / "source.wav")
    load_model = Mock()
    convert = Mock()
    monkeypatch.setattr(pipeline, "autoload_whisper_model", load_model)
    monkeypatch.setattr(pipeline, "convert_to_wav_16_mono", convert)

    with pytest.raises(SystemExit) as caught:
        pipeline.main([str(source), "out", "--noise-reduce", "invalid"])

    assert caught.value.code == 2
    load_model.assert_not_called()
    convert.assert_not_called()


@pytest.mark.parametrize("language,supported", [("jap", ["ja", "en"]), ("es", ["en"])])
def test_invalid_language_stops_before_audio_processing(
    tmp_path, make_wav, monkeypatch, caplog, language, supported
):
    source = make_wav(tmp_path / "source.wav")
    output = tmp_path / "out.md"
    model = Mock(supported_languages=supported)
    closed = []

    @contextmanager
    def load_model():
        try:
            yield model
        finally:
            closed.append(True)

    convert = Mock()
    cleaner = Mock()
    monkeypatch.setattr(pipeline, "autoload_whisper_model", load_model)
    monkeypatch.setattr(pipeline, "convert_to_wav_16_mono", convert)
    monkeypatch.setattr(transcriber, "reduce_noise", cleaner)
    monkeypatch.setattr(pipeline, "create_name_trans_path", lambda name, **kwargs: output)
    assert pipeline.main([str(source), "out", "--language", language, "--noise-reduce"]) == 1
    convert.assert_not_called()
    cleaner.assert_not_called()
    model.transcribe.assert_not_called()
    assert closed == [True]
    assert source.is_file()
    assert not output.exists()
    assert repr(language) in caplog.text
    assert ", ".join(supported) in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


@pytest.mark.parametrize("stage", ["call", "iterate"])
def test_library_language_rejection_is_reported_and_cleaned(
    tmp_path, make_wav, monkeypatch, caplog, stage
):
    source = make_wav(tmp_path / "source.wav")
    output = tmp_path / "out.md"
    failure = ValueError("'ja' is not a valid language code (accepted language codes: en)")
    model = Mock(supported_languages=["ja"])
    temporary = []
    closed = []

    def convert(path, directory, *, keep_wave=False):
        temporary.append(directory)
        return [make_wav(directory / "part.wav")]

    def segments():
        yield SimpleNamespace(start=0, end=1, text="partial")
        raise failure

    if stage == "call":
        model.transcribe.side_effect = failure
    else:
        model.transcribe.side_effect = lambda *args, **kwargs: (segments(), None)

    @contextmanager
    def load_model():
        try:
            yield model
        finally:
            closed.append(True)

    monkeypatch.setattr(pipeline, "autoload_whisper_model", load_model)
    monkeypatch.setattr(pipeline, "convert_to_wav_16_mono", convert)
    monkeypatch.setattr(pipeline, "create_name_trans_path", lambda name, **kwargs: output)
    with pytest.raises(pipeline.UnsupportedLanguageError) as caught:
        pipeline.transcribe_file(source, output, language="ja")
    assert caught.value.__cause__ is failure
    assert pipeline.main([str(source), "out", "--language", "ja"]) == 1
    assert "Código de idioma no aceptado por la biblioteca" in caplog.text
    assert all(record.exc_info is None for record in caplog.records)
    assert closed == [True, True]
    assert all(not directory.exists() for directory in temporary)
    assert source.is_file()
    assert not output.exists()

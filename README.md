# EchoBeak

Transcribe one audio or video file locally with [faster-whisper](https://github.com/SYSTRAN/faster-whisper). The pipeline checks the MIME type, converts the file to 16 kHz mono 16-bit WAV, splits audio longer than twenty minutes, optionally applies stationary or non-stationary noise reduction, and writes a timestamped Markdown transcript to `~/EchoBeak-Transcription` by default. Use `-o DIR` or `--output-dir DIR` to choose another transcript directory.

## Pipeline

```
input path + transcript name
  → validate the paths and check for ffmpeg
  → read the active profile, load the model, and validate the selected language
  → MIME check
  → ffmpeg (WAV 16 kHz mono s16), or the file itself when it already matches
  → twenty-minute split when the audio is longer than 1200 seconds
  → optional noise reduction (--noise-reduce)
  → faster-whisper
  → <output-dir>/<name>.md (default: ~/EchoBeak-Transcription)
```

1. **Input** — the command takes one audio or video path and a transcript file name. It checks the source and destination and requires `ffmpeg` on `PATH` before loading the model.
2. **Model setup** — EchoBeak reads the active profile and loads its model, or selects a model automatically with beam size 5 when no profile is active. Use `--language CODE` or pass `language=` to `transcribe_file()` to override the profile language. Whisper detects the language when none is specified. An invalid profile file or a language absent from the loaded model's supported list stops the run with status 1 before conversion. The language error lists the supported codes.
3. **Conversion** — `python-magic` requires an `audio/*` or `video/*` MIME type. A PCM WAV that is already 16 kHz, mono, and 16-bit skips conversion. Other accepted files are converted with `ffmpeg` (`-vn -ac 1 -ar 16000 -sample_fmt s16`).
4. **Splitting** — audio longer than twenty minutes is cut into consecutive WAV parts, with a shorter final part when needed. Timestamps use cumulative offsets across parts.
5. **Noise reduction** — disabled by default. Use `--noise-reduce stationary` or `--noise-reduce non-stationary` to write a cleaned WAV for each part. `--noise-reduce` without a value uses non-stationary reduction.
6. **Transcription and publication** — Whisper segments are written to a temporary Markdown draft, one `[start -> end] text` line per segment. EchoBeak copies the draft to the selected output directory only after transcription succeeds.

By default, EchoBeak deletes generated WAVs and the Markdown draft when the run ends. With `--keep-wave`, it saves generated WAVs from conversion, splitting, and noise reduction in `~/EchoBeak-Transcription` with unique names. Completed WAVs are kept even if transcription fails. EchoBeak cleans up incomplete conversion or noise-reduction output and preserves the source file.

## Requirements

- Python 3.13+
- [uv](https://docs.astral.sh/uv/)
- The `ffmpeg` executable on `PATH` for conversion and splitting
- The system `libmagic` library used by `python-magic`

## Setup

```bash
uv sync
```

For CUDA on Linux, install the `gpu` dependency group and export the cuBLAS and
cuDNN library paths from the repository root. The paths below use the project's
Python 3.13 environment. Run the export in the same shell before `uv run`.

```bash
uv sync --group gpu
export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/nvidia/cublas/lib:$PWD/.venv/lib/python3.13/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH"
```

On Linux, `autoload_whisper_model()` tries to load `libcublas.so.12` after
selecting a supported CUDA compute type. If loading the library fails, EchoBeak
logs a warning and switches to the CPU model.

See [A J Greengrove's write-up on the Linux CUDA loading failure](https://ajgreengrove.com/posts/faster_whisper_cut_oci_container_buildtime_nonbreaking/).

## Usage

```bash
uv run src/main.py ~/recordings/meeting.mp4 meeting
```

To specify Spanish instead of automatic language detection:

```bash
uv run src/main.py ~/recordings/meeting.mp4 meeting --language es
```

To choose the transcript directory:

```bash
uv run src/main.py ~/recordings/meeting.mp4 meeting --output-dir ~/Documents/transcripts
```

To choose the noise reduction mode:

```bash
uv run src/main.py ~/recordings/meeting.mp4 meeting --noise-reduce stationary
uv run src/main.py ~/recordings/meeting.mp4 meeting --noise-reduce non-stationary
```

`--noise-reduce` without a value still enables non-stationary reduction. Omit the
option to disable reduction. Place this option after the input path and transcript
name when using it without a value.

For stationary noise reduction from Python, use `reduce_noise_stationary()` from
`processor.cleaner` (with `src` on `PYTHONPATH`):

```python
from pathlib import Path
from processor.cleaner import reduce_noise_stationary

cleaned_path = reduce_noise_stationary(Path("recording.wav"), Path("/tmp"))
```

The function returns the path of a generated mono WAV and preserves the source
file. `transcribe_file()` and `transcript_lines()` also accept
`noise_reduce="stationary"` or `noise_reduce="non-stationary"`; `True` still selects
non-stationary reduction and `False` disables it.

To keep generated WAV files:

```bash
uv run src/main.py ~/recordings/meeting.mp4 meeting --keep-wave
```

Arguments:

| Argument | Meaning |
|---|---|
| `input_path` | Path to one audio or video file |
| `-o DIR`, `--output-dir DIR` | Transcript directory (default: `~/EchoBeak-Transcription`). Accepts relative paths and `~`; missing directories are created. This option does not change where `--keep-wave` saves WAV files. |
| `--keep-wave` | Keep generated WAV files in `~/EchoBeak-Transcription` (deleted by default). Can be combined with `--noise-reduce`. |
| `--noise-reduce [MODE]` | Choose `stationary` or `non-stationary`. Without a value, use `non-stationary`; omitted, disable reduction. |
| `--language CODE` | Audio language code, such as `es` (Spanish) or `en` (English). An explicit code takes priority over the active profile's language. If neither specifies a language, the model detects it. |
| `name` | Use a single transcript filename. After stripping an optional `.md` suffix, the CLI rejects empty names, `.`, `..`, and names containing `/` or `\`. `meeting` and `meeting.md` both produce `meeting.md`. |

The transcript is saved as `<output-dir>/meeting.md`, using `~/EchoBeak-Transcription` when no directory is specified. The directory is created when needed. When that name is already taken, the new file is `meeting-(1).md`, then `meeting-(2).md`, and so on. A destination that is a file or cannot be created stops the run before loading the model.

**Example logs on stderr**

```
2026-10-20 10:00:00,000 [INFO] Loading model in CPU with int8
2026-10-20 10:00:01,000 [INFO] Model loaded successfully: small (cpu, int8)
2026-10-20 10:00:01,100 [INFO] Transcribing: temp-3f2a1b9c-4d5e-6789-abcd-ef0123456789.wav
2026-10-20 10:00:12,000 [INFO] Transcription saved to /home/user/EchoBeak-Transcription/meeting.md
```

**Example Markdown transcript**

```
[0.00s -> 3.20s] Hola, esto es una prueba de transcripción.
[3.20s -> 6.50s] El sistema funciona correctamente.
```

Conversion, noise-reduction, transcription, and configuration failures exit with status 1. The CLI logs configuration and language errors as messages. Existing transcripts are preserved.

Run the command once per file to transcribe several recordings.

## Project structure

```
EchoBeak/
├── src/
│   ├── configuration/          # Public profile API, validation, and TOML storage
│   ├── errors.py               # Configuration and audio-processing errors
│   ├── main.py                 # CLI and pipeline
│   ├── models/
│   │   ├── __init__.py
│   │   ├── model.py            # Model lifetime, model selection, GPU loading fallback
│   │   └── runtime.py          # CUDA detection and supported compute types
│   ├── processor/
│   │   ├── chunks.py           # Audio chunks and cumulative timestamp offsets
│   │   ├── cleaner.py          # Stationary and non-stationary noise reduction
│   │   ├── converter.py        # MIME check, ffmpeg conversion, twenty-minute splitting
│   │   └── transcriber.py      # Chunk transcription, timestamps, processed audio cleanup
│   └── utils/
│       ├── paths.py            # Generated WAV paths and shared output directory
│       └── transcripts.py      # Transcript names, collisions, and publication
├── tests/
│   ├── conftest.py
│   ├── test_chunks.py
│   ├── test_configuration.py
│   ├── test_cleaner.py
│   ├── test_converter.py
│   ├── test_model.py
│   ├── test_pipeline.py
│   ├── test_runtime.py
│   ├── test_transcriber.py
│   └── test_transcripts.py
├── AGENTS.md
├── pyproject.toml
├── uv.lock
├── LICENSE
└── README.md
```

## Model selection

Without an active profile, `autoload_whisper_model()` in `src/models/model.py` chooses the model at runtime.

- When CTranslate2 reports a CUDA device, EchoBeak loads `medium` with the first
  supported type in this order: `int8_float16`, `float16`, `float32`.
- If CUDA detection, the compute type query, or model loading fails, or if CUDA
  offers none of those types, EchoBeak loads `small` on CPU with `int8` when
  supported and `default` otherwise.

With an active profile, `load_whisper_model(profile)` uses the selected model, device, and compute type. A device compatibility or model loading failure reports which profile failed and stops transcription.

Loading a model by name may download its files on first use. A profile's `model_size` can also point to a local model directory.

An error while transcribing stops the run. CTranslate2 unloads the model when the
run finishes or exits on an error.

## Transcription profiles

The CLI reads profiles from `~/.config/echobeak/profiles.toml`. The `configuration` Python API creates the file on the first successful write. Each write validates a temporary copy and checks that its profiles and active selection match the intended configuration before replacing the file. Profiles contain a model name or path, a device (`cpu` or `cuda`), a CTranslate2 compute type, a positive beam size, and an optional language code. Omit `language` in TOML or use `None` in Python for language detection.

To create and activate a profile, start Python with `PYTHONPATH=src uv run python` from the repository root and run the following code.

```python
from configuration import Profile, create_profile, set_active_profile

profile = Profile("interview", "small", "cpu", "int8", beam_size=7, language="es")
create_profile(profile)
set_active_profile(profile.name_profile)
```

- Use `list_profiles()` to list names, `get_profile(name)` to read a profile, and `get_active_profile()` to read the current selection.
- Use `update_profile(name, beam_size=9)` to change a profile and `delete_profile(name)` to remove one. Deleting the active profile clears the selection. Use `clear_active_profile()` to switch back to automatic selection while keeping the profile.
- All profile operations accept `path=Path(...)` to read or write a separate TOML file from Python.

The API reports duplicate names with `ProfileAlreadyExistsError`, missing profiles with `ProfileNotFoundError`, and invalid settings with `InvalidConfigurationError`.

## Tests

`pytest` is included in the project dependencies and configured in `pyproject.toml` (`pythonpath = ["src"]`, `testpaths = ["tests"]`):

```bash
uv run pytest
uv run python -m compileall src
```

The automated suite mocks model loading and does not require a GPU or downloaded Whisper models. Syntax compilation alone does not verify an end-to-end transcription.

## Dependencies

| Package | Purpose |
|---|---|
| `faster-whisper` | CTranslate2-based Whisper inference |
| `ctranslate2` | CUDA detection, compute type queries, and model unloading |
| `av` | PyAV, a dependency of `faster-whisper` also listed in EchoBeak's `dev` group |
| `filelock` | Serialization of profile writes across processes |
| `noisereduce` | Stationary and non-stationary noise reduction |
| `soundfile` | WAV read/write for noise reduction |
| `python-magic` | MIME type detection |
| `tomlkit` | Profile configuration with preserved TOML comments and formatting |
| `pytest` | Automated tests |
| `nvidia-cublas-cu12` | cuBLAS from the optional `gpu` group |
| `nvidia-cudnn-cu12` | cuDNN from the optional `gpu` group |

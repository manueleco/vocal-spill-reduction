# Vocal spill reduction

A local Python tool for reducing piano bleed in a vocal microphone. It uses a second microphone recorded during the same performance. The output follows the vocal input sample for sample, so you can audition it beside the original in a DAW.

**What you need** is a pair of dry mono recordings with the same sample rate, start and frame count. Check transients near the start, middle and end before processing. A later performance on the same instrument will not work as a reference.

The algorithm runs on CPU using NumPy and SciPy. It needs no weights, account, hosted inference or DAW plug-ins. This repository contains the two-microphone method only. A commercial stem separator is a separate processing option outside this codebase.

## Quick start

Use a virtual environment with Python 3.11 or newer. The test suite creates its own signals. No recordings are distributed.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_vocal_spill
python vocal_spill.py vocal.wav piano.wav comparison.wav --strength 0.6
```

The input order is vocal microphone, piano microphone, new output. Use a location outside the project bundle. Start at 0.6 for a conservative pass. Try 1.0, the command default, for stronger attenuation. Zero bypasses the mask. Commands report validation errors in Spanish.

The output is a mono 32-bit floating-point WAV at the original rate. The signal has no added normalization or limiter. Check the peak before converting to integer PCM. Place the new file at the same sample as the input. The output file does not inherit timecode, markers or metadata.

## Python API

```python
import soundfile as sf
from vocal_spill import separate

voice, sr = sf.read("vocal.wav", dtype="float32")
piano, reference_rate = sf.read("piano.wav", dtype="float32")
if sr != reference_rate:
    raise ValueError("Both inputs need the same sample rate")
processed = separate(voice, piano, sr, strength=0.6)
difference = voice - processed
```

Listen to the difference at a safe level. Recognizable syllables in the difference are a reason to reduce the strength. Check held vowels, consonants, breath and the transition from accompaniment to exposed voice. A large reduction during a pause cannot tell you how much spill was removed under the singing.

## Signal path

1. Check for duplicate or incompatible signals. A relative-phase concentration test catches some mismatched pairs. A short clip or a sustained tone can still pass with incorrect alignment.
2. Analyze overlapping Hann windows with a hop of one eighth of a frame. At 44.1 kHz each frame contains 4,096 samples. Estimate the piano transfer magnitude from lower quantiles of spectral ratios where the reference is active.
3. Track spectral peaks across neighboring frames. Combine their persistence with short-term cross-channel coherence and the ratio of observed to expected energy.
4. Reduce attenuation near a candidate foreground harmonic series and in high-frequency bands that may carry consonants. Smooth the gain mask, keep the vocal-channel phase and reconstruct with normalized overlap-add.

The two microphones can share room reflections and vocal harmonics. The mask can leave piano behind or thin a sustained note. Existing clipping cannot be reversed. Processing runs in spectral blocks but keeps the full waveforms in RAM.

## Reproducible test

The seeded fixture contains a harmonic sweep, inharmonic test tones, filtered noise and delayed cross-talk. The clean target is available by construction. The suite also checks sample alignment, block boundaries, invalid inputs, silence, unrelated signals and safe file creation.

| Strength | Error RMS change | Interference-only level change | Target interval level vs clean | Estimated lag |
|---|---:|---:|---:|---:|
| 0.6 | −12.67 dB | −16.14 dB | −0.36 dB | 0 samples |
| 1.0 | −12.25 dB | −26.74 dB | −0.58 dB | 0 samples |

Error change is 20 log10 of RMS(processed − clean) divided by RMS(input − clean). A more negative value means less error. In this example the weaker mask gives lower overall error while the stronger mask removes more interference in the gap. These are measurements on one synthetic fixture. They do not predict performance on a particular recording.

## Local files and privacy

The command reads two files and creates one new WAV. It refuses to overwrite an existing destination, including a final symbolic link. On POSIX systems the requested output mode is 0600. A failed write can leave a partial output. Working files remain until you remove them. Use a private, unsynchronized directory and audio you have permission to process. Installing dependencies may contact the package index. The processor sends no audio or telemetry over the network.

## Uso en español

Pon primero la voz y después el micrófono de piano de la misma toma. Comprueba que coincidan el inicio, la frecuencia y la duración de ambos archivos mono. Empieza con la intensidad 0.6 y conserva el original. Escucha también la diferencia para detectar pérdidas de voz. Si la referencia contiene mucho canto o las fuentes comparten armónicos, puede quedar piano o cambiar el timbre. El programa guarda un WAV flotante local y conserva el número de muestras. Colócalo en la posición del original.

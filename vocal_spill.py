"""Attenuate piano spill on a simultaneous, sample-aligned mono vocal mic."""
import argparse
import os
from pathlib import Path

import numpy as np
from scipy import fft, ndimage as nd


def _smooth(x, n, axis=0):
    return nd.uniform_filter1d(x, n, axis=axis, mode="nearest")


def _check_pair(a, b, win, step):
    """Reject clear mismatches via the concentration of the relative phase.

    The statistic subtracts the diagonal term so uncorrelated phases have
    expectation zero. Sparse evidence is inconclusive, especially on short
    regions. Stationary sounds may pass the test even at the wrong offset.
    """
    size = len(win)
    count = min(900, len(a) // size)
    if count < 20:
        return
    idx = np.linspace(0, len(a)-size, count, dtype=int)
    def spectrum(signal):
        samples = np.lib.stride_tricks.sliding_window_view(signal, size)[idx]
        return fft.rfft(samples * win)[:, 3:round(3600/step)]
    X, R = spectrum(a), spectrum(b)
    x, r = np.abs(X), np.abs(R)
    active = ((r > np.maximum(.09 * r.max(axis=0), .003 * r.max()))
              & (x > 1e-4 * x.max()))
    n = active.sum(axis=0)
    weights = np.where(n >= 5, r.max(axis=0), 0.)
    if np.sum(n[n >= 5]) < 150 or not np.any(weights):
        return
    phase = (X * R.conj()) / np.maximum(x*r, 1e-24)
    power = np.abs((phase * active).sum(axis=0))**2
    coherence = np.sum(weights * (power - n)) / np.sum(weights * n * (n-1))
    if coherence < .009:
        raise ValueError("Coherencia insuficiente. Comprueba la pareja y su alineación.")


def _calibrate(v, p, win, step):
    """Estimate the lower transfer mode from prominent reference cells."""
    count = min(len(v), 900)
    indices = np.linspace(0, len(v) - 1, count, dtype=int)
    x = np.abs(fft.rfft(v[indices] * win))
    r = np.abs(fft.rfft(p[indices] * win))
    noise = max(float(r.max()) * 1e-5, 1e-8)
    # Keep quiet and missing piano frames out of the calibration.
    active = np.max(r, axis=1) > noise * 100
    if not active.any():
        return None
    r, x = r[active], x[active]
    peaks = r.max(axis=0)
    strong = (r > np.maximum(peaks * .09, noise * 10)) & (x > noise * .05)
    anchor = strong & (r > r.max() * .012) & (np.arange(r.shape[1]) * step < 2700)
    if not anchor.any():
        anchor = strong
    if not anchor.any():
        return None
    ratios = x / (r + noise)
    base = float(np.quantile(ratios[anchor], .24))
    # Compare neighbouring frequencies to regularize bins where the voice
    # dominates both microphones or the reference has a narrow notch.
    prominent = np.where(strong, ratios, np.inf)
    n = strong.sum(axis=0)
    prominent.sort(axis=0)
    raw = prominent[(.26 * np.maximum(n - 1, 0)).astype(int), np.arange(len(n))]
    raw = np.where(n >= min(4, len(r)), raw, base)
    local = np.log(np.clip(raw, base * .18, base * 2.8))
    broad = nd.median_filter(local, size=2 * round(72 / step) + 1, mode="nearest")
    model = np.exp(.6 * local + .4 * broad)
    return model, noise


def _harmonics(amp, expected, hz):
    """Find a foreground harmonic series from peaks in excess of the spill."""
    step = hz[1]
    end = int(5500 / step)
    v = amp[:, :end]
    excess = np.maximum(0, v - 2.4 * expected[:, :end])
    peaks = nd.maximum_filter1d(v, 5, axis=1) == v
    salience = np.sqrt(excess * peaks / (v.max(axis=1, keepdims=True) + 1e-12))
    salience = nd.maximum_filter1d(salience, 3, axis=1)
    f0 = np.arange(90, 840, step / 3, dtype=np.float32)
    series = np.arange(1, 7, dtype=np.float32)
    grid = np.rint(f0[:, None] * series / step).astype(int)
    partials = salience[:, grid]
    scores = (partials / np.sqrt(series)).sum(axis=2)
    scores *= (partials[:, :, 0] > .13) & ((partials > .15).sum(axis=2) >= 3)
    scores = _smooth(scores, 3)
    fundamental = f0[np.argmax(scores, axis=1), None]
    confidence = np.clip((scores.max(axis=1, keepdims=True) - .55) * 2, 0, 1)
    h = np.rint(hz[:end] / fundamental)
    spread = 1.75 * step + .008 * hz[:end]
    return confidence * (h >= 1) * np.maximum(0, 1 - np.abs(h * fundamental - hz[:end]) / spread)


def _gain(X, R, freq, model, noise, strength):
    x, r = np.abs(X), np.abs(R)
    # Follow the ridges of the piano for neighbouring frames, tolerating
    # one bin of drift and spreading the evidence to both shoulders.
    peaks = (nd.maximum_filter1d(r, 5, axis=1) == r) & (r > noise * 4)
    ridge = nd.maximum_filter1d(peaks.view(np.uint8), 3, axis=1)
    persistence = _smooth(ridge.astype(np.float32), 9)
    persistence = nd.maximum_filter1d(persistence, 3, axis=1)
    # Power and cross-power over the same short time window. A coherent
    # component alone cannot identify its microphone of origin.
    cross = X * R.conj()
    xp, rp = _smooth(x*x, 11), _smooth(r*r, 11)
    np.maximum(xp, 0, out=xp)
    np.maximum(rp, 0, out=rp)
    coh = (_smooth(cross.real, 11)**2 + _smooth(cross.imag, 11)**2)
    coh /= (xp + noise**2) * (rp + noise**2)
    np.clip(coh, 0, 1, out=coh)
    # Adapt to movement, while preventing loud vowels from rewriting
    # the calibration. The direct and trailing reference share a mask.
    expected = (.60*r + .40*np.sqrt(np.maximum(rp, 0))) * model
    update = np.clip(x / (expected + noise), .62, 1.6)
    weight = (r / (r + 6*noise)) * coh * np.minimum(1, 1.6 * expected / (x + noise))
    joint = _smooth(weight * update, 29)
    scale = (joint + .24) / (_smooth(weight, 29) + .24)
    expected *= scale
    # A monotone soft mask in the spectral ratio. Foreground bins have
    # little attenuation even if a small amount leaks into the piano mic.
    ratio = np.minimum(x / (expected + noise), 9)
    evidence = np.minimum(1, .50 + .39 * coh + .20 * persistence)
    amount = evidence / (1 + (ratio / 1.88)**4)
    amount *= expected / (expected + 2 * noise)
    guard = _harmonics(x, expected, freq)
    amount[:, :guard.shape[1]] *= 1 - .68 * guard
    # Soften the treatment of breath and frication, especially when
    # the reference does not support a stable tonal component.
    high = np.clip((freq - 2900) / 3000, 0, 1)
    amount *= 1 - high * (.72 - .37 * persistence)
    amount = nd.gaussian_filter(amount, sigma=(1.4, .72), mode="nearest")
    return np.exp(-3.42 * strength * amount)


def separate(voice, piano, sr, strength=1.0):
    """Return a float32 mono signal. Inputs are aligned floating-point PCM.

    A strength of 0 bypasses the mask. Try 0.6 for mixing and 1 for a
    rehearsal guide. The caller must check alignment and common provenance.
    """
    if not isinstance(sr, (int, np.integer)) or not 16000 <= sr <= 96000:
        raise ValueError("Se requiere una frecuencia entera entre 16 y 96 kHz.")
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("La intensidad debe estar entre 0 y 1.")
    a, b = np.asarray(voice), np.asarray(piano)
    if a.ndim != 1 or a.size == 0 or a.shape != b.shape:
        raise ValueError("Las entradas deben ser mono, no vacías y de igual duración.")
    if a.dtype.kind != 'f' or b.dtype.kind != 'f':
        raise ValueError("Usa PCM de coma flotante.")
    a, b = a.astype('f', copy=False), b.astype('f', copy=False)
    if any(not np.isfinite(y).all() or np.max(np.abs(y)) > 64 for y in (a, b)):
        raise ValueError("Señal fuera del rango de trabajo o no finita.")
    if not strength or not np.any(a) or np.max(np.abs(b)) < 1e-7:
        return a.copy()
    aa = np.einsum('i,i->', a, a, dtype='d')
    bb = np.einsum('i,i->', b, b, dtype='d')
    ab = np.einsum('i,i->', a, b, dtype='d')
    if a.size > 1 and abs(ab) >= .99995 * np.sqrt(aa * bb):
        raise ValueError("La referencia coincide con el micrófono vocal.")
    size = 2 ** round(np.log2(sr * .09))
    hop = size // 8
    win = np.hanning(size + 1)[:-1].astype('f')
    freq = fft.rfftfreq(size, 1/sr).astype('f')
    _check_pair(a, b, win, freq[1])
    def frames(y):
        padded = np.pad(y, (size // 2, size // 2 + hop - 1))
        return np.lib.stride_tricks.sliding_window_view(padded, size)[::hop]
    v, p = frames(a), frames(b)
    calibration = _calibrate(v,p,win,freq[1])
    if calibration is None:
        return a.copy()
    out = np.zeros((len(v)-1) * hop + size, dtype='f')
    norm = np.zeros_like(out)
    # The 48-frame margin exceeds the maximum mask radius. Only the core
    # frames of each tile contribute to the global overlap-add.
    for start in range(0, len(v), 256):
        stop = min(start + 256, len(v))
        lo, hi = max(0,start-48), min(len(v),stop+48)
        tile = slice(start - lo, stop - lo)
        X = fft.rfft(v[lo:hi]*win)
        R = fft.rfft(p[lo:hi]*win)
        mask = _gain(X,R,freq,*calibration,float(strength))
        rows = fft.irfft(X[tile]*mask[tile]) * win
        for offset, row in enumerate(rows):
            i = (start + offset)*hop
            out[i:i+size] += row
            norm[i:i+size] += win*win
    full = slice(size//2, size//2 + len(a))
    result = out[full] / norm[full]
    if not np.isfinite(result).all():
        raise ValueError("Se ha detectado una muestra no finita.")
    return result


def main(argv=None):
    """Read two mono recordings and write one private, new float WAV."""
    import soundfile as sf
    parser = argparse.ArgumentParser(
        description="Atenúa piano en una voz con una referencia mono alineada. "
        "El procesamiento es local. El WAV queda en la carpeta elegida hasta que "
        "lo elimines. Evita las carpetas sincronizadas para mantenerlo en el equipo.")
    parser.add_argument("voice", type=Path)
    parser.add_argument("piano", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--strength", type=float, default=1.0)
    args = parser.parse_args(argv)
    if args.out.suffix.lower() != '.wav':
        raise ValueError("El destino debe tener extensión WAV.")
    if any(s.lower().endswith('.logicx') for s in args.out.resolve().parts):
        raise ValueError("Elige un destino fuera del proyecto.")
    if not all(p.is_file() for p in (args.voice, args.piano)):
        raise ValueError("Se requieren dos archivos locales.")
    if os.path.lexists(args.out):
        raise FileExistsError("Ya existe el destino. Elige un WAV nuevo.")
    x, ref = sf.info(args.voice), sf.info(args.piano)
    if (x.channels != 1 or ref.channels != 1 or x.samplerate != ref.samplerate
            or x.frames != ref.frames):
        raise ValueError("Comprueba canales, frecuencia y número de muestras.")
    voice, sr = sf.read(args.voice, dtype='float32')
    piano, sr_ref = sf.read(args.piano, dtype='float32')
    if sr != sr_ref:
        raise ValueError("Las frecuencias no coinciden.")
    y = separate(voice, piano, sr, args.strength)
    # Exclusive creation also rejects a final symlink introduced after validation.
    fd = os.open(args.out, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, 'wb') as stream:
        sf.write(stream, y, sr, format="WAV", subtype="FLOAT")
    print(f"{len(y)} muestras mono a {sr} Hz. Pico de muestra {np.max(np.abs(y)):.6f} FS.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        # Keep library errors, which may contain full local paths, off the terminal.
        reason = str(exc) if isinstance(exc, (ValueError, FileExistsError)) and not getattr(exc, "filename", None) else "Comprueba los archivos y los permisos del destino."
        raise SystemExit(reason) from None

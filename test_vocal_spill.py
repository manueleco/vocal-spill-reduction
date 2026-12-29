"""Reproducible, non-musical fixtures for the paired microphone separator."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import signal
import soundfile as sf

from vocal_spill import main, separate


def rms(z):
    return float(np.mean(np.square(z, dtype='d'))**.5)


def db_ratio(x, ref):
    return 20*np.log10(max(rms(x), 1e-12) / max(rms(ref), 1e-12))


def delayed(x, lag):
    return np.pad(x, (lag, 0))[:len(x)]


def fixture(sr=44100, duration=13.7):
    """Independent chirp, inharmonic test tones, breath noise and cross-talk."""
    rng = np.random.default_rng(44)
    t = np.arange(round(sr*duration)) / sr
    phase = 2*np.pi*(197*t + 1.7*t*t + .12*np.sin(2*np.pi*4.3*t))
    dry = .087*(np.sin(phase) + .47*np.sin(phase*2) + .31*np.sin(phase*3)
                + .19*np.sin(phase*5))
    dry *= np.clip(np.minimum(t-2, 10.1-t)*7, 0, 1)
    breath = signal.sosfilt(signal.butter(4, 3600, fs=sr, btype="high", output="sos"),
                            rng.standard_normal(len(t))) * .011
    dry += breath * np.clip(np.minimum(t-10.4, 11.6-t)*50, 0, 1)
    r = np.zeros_like(t)
    for i, hz in enumerate((129.28, 246.31, 365.87, 509.26, 883.5, 1718.94, 3012.98)):
        r += (.136/(1+i*.7) * np.sin(2*np.pi*hz*t)
              * (.7+.3*np.sin(2*np.pi*(.3+i*.017)*t)))
    leak = (.19*delayed(r, 94) + .064*delayed(r, 422) - .035*delayed(r, 801))
    leak *= 1+.17*np.sin(2*np.pi*.28*t)
    leak += .00024*rng.standard_normal(len(t))
    ref = r + .11*delayed(dry, 157)
    return tuple(x.astype('f') for x in (dry, dry+leak, ref))


class BleedTest(unittest.TestCase):
    def test_quality(self):
        sr = 44100
        clean, x, r = fixture(sr)
        saved = x.copy()
        idx = slice(int(10.5*sr), int(11.5*sr))
        high = signal.butter(4, 4400, btype="highpass", fs=sr, output="sos")
        prev = 0
        for strength in (.6, 1):
            y = separate(x, r, sr, strength)
            self.assertEqual(y.shape, x.shape)
            self.assertEqual(y.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(y)))
            self.assertTrue(np.array_equal(x, saved))
            delta = db_ratio(y-clean, x-clean)
            piano_gap = db_ratio(y[:sr*2], x[:sr*2])
            voice = slice(3*sr, 9*sr)
            retained = db_ratio(y[voice], clean[voice])
            breath = db_ratio(signal.sosfilt(high, y[idx]), signal.sosfilt(high, clean[idx]))
            lag = np.argmax(signal.correlate(y[voice], clean[voice], method="fft")) - len(y[voice])+1
            print(f"{strength=}, {delta=:.2f} dB, {piano_gap=:.2f} dB, "
                  f"{retained=:.2f} dB, {breath=:.2f} dB, {lag=}")
            self.assertLess(delta, -6.0)
            self.assertLess(piano_gap, prev - 4.0)
            self.assertLess(abs(retained), .7)
            self.assertLess(abs(breath), .8)
            self.assertEqual(lag, 0)
            prev = piano_gap

    def test_boundaries(self):
        # A reference in a disjoint frequency band must leave the markers
        # at the front, back and tile transitions in place.
        for sr in (16000, 44100, 48000, 96000):
            n = sr*5 + 13
            hop = 2**round(np.log2(sr*.09)) // 8
            x = np.zeros(n, dtype='f')
            positions = [0, hop*256-1, n-1]
            x[positions] = .25
            r = .1*np.sin(np.arange(n)*2*np.pi*314/sr)
            y = separate(x, r, sr)
            self.assertEqual(len(y), n)
            self.assertTrue(np.all(y[positions] > .2))
            self.assertTrue(np.array_equal(separate(x, r, sr, 0), x))
            self.assertTrue(np.array_equal(separate(x, x*0, sr), x))
            self.assertTrue(np.array_equal(separate(x, r*1e-9, sr), x))
            self.assertTrue(np.array_equal(separate(x*0, x, sr), x*0))
        for n in (1, 25, 1150):
            x = np.ones(n, dtype='f') * .1
            y = separate(x, np.linspace(0,.3,n), 44100)
            self.assertEqual(len(y), n)
            self.assertTrue(np.isfinite(y).all())

    def test_invalid(self):
        x = np.arange(10,dtype='f')*.01
        for y in (x, -x, .1*x, x[1:], x[:, None], x.astype(int), x+np.nan, x+np.inf):
            with self.assertRaises(ValueError):
                separate(x, y, 44100)
        for sr, strength in [(8000,1), (44100,-1), (44100,1.1), (44100,np.nan)]:
            with self.assertRaises(ValueError):
                separate(x, x*.1, sr, strength)

    def test_sparse(self):
        x = np.zeros(200000, dtype="f")
        r = x.copy()
        x[100000:101000] = 1e-2
        x[101000:110000] = .85
        r[100000:101000] = 1e-6
        y = separate(x, r, 44100)
        self.assertTrue(np.isfinite(y).all())

    def test_unrelated(self):
        x, y = np.random.default_rng(42).standard_normal((2,44100*4),dtype='f')
        with self.assertRaisesRegex(ValueError, "Coherencia"):
            separate(x*.05, y*.1, 44100)

    def test_export(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            first, second, out = [folder/p for p in ('x.wav','r.wav','result.wav')]
            _, x, r = fixture(duration=3)
            for path, samples in ((first,x),(second,r)):
                sf.write(path, samples, 44100, subtype='FLOAT')
            before = [p.read_bytes() for p in (first,second)]
            main([str(first),str(second),str(out)])
            expected = separate(x,r,44100)
            self.assertEqual(out.stat().st_mode & 0o777, 0o600)
            rendered, sr = sf.read(out)
            self.assertTrue(np.array_equal(rendered, expected))
            self.assertEqual(sr, 44100)
            dangling = folder/'link.wav'
            dangling.symlink_to(folder/'missing.wav')
            for path in (first, out, dangling):
                with self.assertRaises(FileExistsError):
                    main([str(first),str(second),str(path)])
            self.assertFalse((folder/'missing.wav').exists())
            self.assertEqual([p.read_bytes() for p in (first,second)], before)
            for path in (folder/'test.logicx'/'out.wav',folder/'out.aif'):
                with self.assertRaises(ValueError):
                    main([str(first),str(second),str(path)])
            incompatible = folder/'stereo.wav'
            sf.write(incompatible, np.column_stack((x, r)), 44100)
            with self.assertRaises(ValueError):
                main([str(first), str(incompatible), str(folder/'invalid.wav')])
            self.assertFalse((folder/'invalid.wav').exists())


if __name__ == '__main__':
    unittest.main()

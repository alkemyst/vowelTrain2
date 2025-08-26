#!/usr/bin/env python3
"""
Real-time French vowel visualizer (Linux/Kubuntu friendly).

- Listens to the default microphone
- Estimates F1 and F2 via LPC every ~100 ms
- Plots your current vowel on an IPA-style F1-F2 chart in real time
- Guesses the nearest vowel label from a reference table (approximate)

Dependencies: numpy, scipy, sounddevice, matplotlib, and a GUI backend (Qt or Tk).
If you see the window flash and disappear, install a GUI backend, e.g.:
  sudo apt install -y python3-pyqt5    # or: python3-pyqt6, or python3-tk
You can also force Qt via:  MPLBACKEND=QtAgg python3 vowel_meter.py
"""

import os
import queue
import threading
import time
import numpy as np
import sounddevice as sd
import matplotlib
import matplotlib.pyplot as plt
from scipy.signal import lfilter
from scipy.signal.windows import hamming  # SciPy >= 1.11

# If running headless by accident, try to switch to a GUI backend early.
if matplotlib.get_backend().lower() in ("agg", "pdf", "svg", "ps", "cairo"):
    # prefer Qt if available
    for cand in ("QtAgg", "Qt5Agg", "TkAgg"):
        try:
            matplotlib.use(cand, force=True)
            break
        except Exception:
            continue

# ----------------------- Parameters -----------------------
SAMPLE_RATE = 16000          # Hz (use 16 kHz to keep CPU low)
FRAME_DUR   = 0.050          # seconds per audio block from the mic
ANALYSIS_WIN = 0.200         # seconds of audio per formant estimate (sliding window)
LPC_ORDER_CAP = 16           # cap on LPC order (robustness)
PREEMPH = 0.97               # pre-emphasis filter coefficient
RMS_VAD_THRESHOLD = 0.01     # simple voice activity threshold (tune if needed)
UPDATE_INTERVAL = 0.10       # seconds between UI updates

# Reference monophthongs for French (approximate, in Hz) -> {symbol: (F1, F2)}
REF_VOWELS = {
    "i":  (270, 2300),
    "y":  (300, 1700),
    "e":  (390, 2100),
    "ø":  (400, 1800),
    "ɛ":  (610, 1700),
    "œ":  (600, 1500),
    "a":  (730, 1100),
    "u":  (300,  870),
    "o":  (360,  640),
    "ɔ":  (570,  840),
    "ə":  (500, 1500),
}

# ----------------------- DSP helpers -----------------------

def mel(f_hz: float) -> float:
    return 2595.0 * np.log10(1.0 + f_hz / 700.0)

def lpc_autocorr(x: np.ndarray, order: int):
    """
    LPC via Levinson-Durbin recursion (autocorrelation method).
    Returns LPC coefficients a (including a0=1) and prediction error e.
    """
    r = np.correlate(x, x, mode='full')
    r = r[len(r)//2:len(r)//2 + order + 1]
    if r[0] == 0:
        return np.array([1.0] + [0.0]*order), 0.0

    a = np.zeros(order + 1)
    e = r[0]
    a[0] = 1.0

    for i in range(1, order + 1):
        acc = r[i]
        for j in range(1, i):
            acc += a[j] * r[i - j]
        k = -acc / e
        a_prev = a.copy()
        a[1:i] = a_prev[1:i] + k * a_prev[i-1:0:-1]
        a[i] = k
        e *= (1.0 - k*k)
        if e <= 1e-9:
            break
    return a, e

def estimate_formants(frame: np.ndarray, fs: int):
    """
    Estimate the first two formants (F1, F2) from a speech frame.
    Returns (F1, F2) in Hz or (None, None) if unreliable.
    """
    emphasized = lfilter([1, -PREEMPH], [1], frame)
    w = hamming(len(emphasized), sym=False)
    x = emphasized * w

    order = min(LPC_ORDER_CAP, max(8, int(fs / 1000) + 2))
    a, e = lpc_autocorr(x, order)

    roots = np.roots(a)
    roots = [r for r in roots if np.imag(r) >= 0.01]
    angs = np.arctan2(np.imag(roots), np.real(roots))
    freqs = np.array(angs) * (fs / (2.0 * np.pi))
    freqs = np.sort(freqs)

    freqs = freqs[(freqs > 90) & (freqs < 4000)]
    if len(freqs) < 2:
        return None, None

    F1 = freqs[0]
    F2_candidates = freqs[freqs > F1 + 150]
    if len(F2_candidates) == 0:
        return None, None
    F2 = F2_candidates[0]

    if not (150 <= F1 <= 1200 and 500 <= F2 <= 3500 and F2 > F1):
        return None, None

    return float(F1), float(F2)

def nearest_vowel(F1, F2):
    if F1 is None or F2 is None:
        return None, None, None
    f1m, f2m = mel(F1), mel(F2)
    best = None
    best_d = 1e9
    for sym, (rf1, rf2) in REF_VOWELS.items():
        d = np.hypot(mel(rf1) - f1m, mel(rf2) - f2m)
        if d < best_d:
            best_d = d
            best = sym
    return best, best_d, (F1, F2)

# ----------------------- Audio thread -----------------------

class AudioProcessor:
    def __init__(self, fs=SAMPLE_RATE):
        self.fs = fs
        self.blocksize = int(FRAME_DUR * fs)
        self.window_samples = int(ANALYSIS_WIN * fs)
        self.buffer = np.zeros(self.window_samples, dtype=np.float32)
        self.q = queue.Queue(maxsize=5)
        self.rms = 0.0
        self.stream = None

    def audio_callback(self, indata, frames, time_info, status):
        if status:
            pass
        data = indata[:, 0].copy()
        self.buffer = np.roll(self.buffer, -len(data))
        self.buffer[-len(data):] = data
        self.rms = float(np.sqrt(np.mean(self.buffer**2)))
        if self.rms > RMS_VAD_THRESHOLD:
            try:
                self.q.put_nowait(self.buffer.copy())
            except queue.Full:
                # drop if GUI is behind
                pass

    def start(self, device=None):
        self.stream = sd.InputStream(
            channels=1,
            samplerate=self.fs,
            blocksize=self.blocksize,
            dtype='float32',
            device=device,
            callback=self.audio_callback
        )
        self.stream.start()

    def stop(self):
        try:
            if self.stream:
                self.stream.stop()
                self.stream.close()
        except Exception:
            pass

# ----------------------- Plotting with GUI timer -----------------------

class VowelPlotter:
    def __init__(self, fs=SAMPLE_RATE, device=None):
        self.ap = AudioProcessor(fs=fs)
        self.device = device
        self.smooth_F1 = None
        self.smooth_F2 = None
        self.alpha = 0.6

        self.fig, self.ax = plt.subplots(figsize=(7, 6))
        (self.scatter_current,) = self.ax.plot([], [], marker='o', markersize=10)
        self.txt = self.ax.text(0.02, 0.98, "", transform=self.ax.transAxes, va='top', ha='left')
        self._setup_chart()

        self.timer = self.fig.canvas.new_timer(interval=int(UPDATE_INTERVAL * 1000))
        self.timer.add_callback(self._on_timer)

    def _setup_chart(self):
        f2_min, f2_max = 500, 2500
        f1_min, f1_max = 200, 1000
        self.ax.set_xlim(f2_max, f2_min)
        self.ax.set_ylim(f1_max, f1_min)

        self.ax.set_xlabel("F2 (Hz)  —  front  ->  back")
        self.ax.set_ylabel("F1 (Hz)  —  close  ->  open")
        self.ax.set_title("Real-time French Vowel (F1-F2)")

        self.ax.grid(True, linestyle=':')
        for sym, (f1, f2) in REF_VOWELS.items():
            self.ax.text(f2, f1, sym, fontsize=12, alpha=0.8)

        quad = np.array([
            [2400, 300],
            [600, 300],
            [600, 900],
            [2400, 900],
            [2400, 300]
        ])
        self.ax.plot(quad[:, 0], quad[:, 1], linestyle='--', linewidth=1)

    def _on_timer(self):
        frame = None
        try:
            while True:
                frame = self.ap.q.get_nowait()
        except queue.Empty:
            pass

        if frame is not None:
            F1, F2 = estimate_formants(frame.astype(np.float64), self.ap.fs)
            label, dist, pair = nearest_vowel(F1, F2)
            self._update_point(F1, F2, label)
        else:
            self._update_point(None, None, None)

        # Let the GUI breathe
        plt.pause(0.001)

    def _update_point(self, F1, F2, label):
        if F1 is not None and F2 is not None:
            if self.smooth_F1 is None:
                self.smooth_F1, self.smooth_F2 = F1, F2
            else:
                self.smooth_F1 = self.alpha * F1 + (1 - self.alpha) * self.smooth_F1
                self.smooth_F2 = self.alpha * F2 + (1 - self.alpha) * self.smooth_F2

            self.scatter_current.set_data([self.smooth_F2], [self.smooth_F1])
            self.scatter_current.set_alpha(1.0)
        else:
            self.scatter_current.set_alpha(0.2)

        rms = getattr(self.ap, "rms", 0.0)
        if label:
            self.txt.set_text(f"Nearest vowel: {label}\nRMS: {rms:.3f}")
        else:
            self.txt.set_text(f"Speak a sustained vowel…\nRMS: {rms:.3f}")

        self.fig.canvas.draw_idle()

    def run(self):
        try:
            self.ap.start(device=self.device)
        except sd.PortAudioError as e:
            print("Audio error:", e)
            print("Try selecting a valid input device (index):")
            print(sd.query_devices())
            print("Then run: python3 vowel_meter.py --device <index>")
            return

        self.timer.start()
        try:
            plt.show()  # block until closed
        finally:
            self.timer.stop()
            self.ap.stop()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Real-time French Vowel Visualizer")
    parser.add_argument("--device", type=int, default=None, help="Input device index (see sounddevice.query_devices())")
    args = parser.parse_args()

    print("Starting real-time vowel visualizer…")
    print("Tips:")
    print(" - Speak a sustained vowel like /i/ or /a/")
    print(" - Use a quiet room")
    print(" - A headset mic improves stability")
    print("If the window doesn't stay open, install a GUI backend: sudo apt install python3-pyqt5 (or python3-tk)")

    vp = VowelPlotter(fs=SAMPLE_RATE, device=args.device)
    vp.run()

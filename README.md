# Real-time French Vowel Visualizer (Linux/Kubuntu)

This small Python app listens to your microphone, estimates the first two formants (F1 and F2) with LPC, and shows your current vowel on an IPA-style chart in real time. It also guesses the nearest French vowel.

## Quick start

1. **System packages (PortAudio + GUI backend):**
   ```bash
   sudo apt update
   sudo apt install -y python3-pip python3-dev libportaudio2 portaudio19-dev
   # GUI backend for matplotlib (choose one):
   sudo apt install -y python3-pyqt5     # recommended
   # or: sudo apt install -y python3-pyqt6
   # or: sudo apt install -y python3-tk
   ```

2. **Create a virtual env (recommended) and install deps:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Run it:**
   ```bash
   python3 vowel_meter.py
   ```

   If you see the window flash and disappear, force the Qt backend:
   ```bash
   MPLBACKEND=QtAgg python3 vowel_meter.py
   ```

4. **Choose audio device (optional):**
   First list available devices:
   ```bash
   python3 -c "import sounddevice as sd; print(sd.query_devices())"
   ```
   Then run with the desired device index:
   ```bash
   python3 vowel_meter.py --device 2
   ```

5. **Use tips:**
   - Speak a **sustained** vowel (e.g., /i/, /e/, /y/, /a/, /o/, /u/).
   - Prefer a **quiet room** and a **headset mic**.
   - If the dot flickers, lower background noise or hold the vowel steadier.

## What you’ll see

An F1–F2 chart (IPA-style):  
- **X axis (F2)** decreases left → right (front to back)  
- **Y axis (F1)** increases top → bottom (close to open)  

The moving dot is your current vowel estimate; labels show approximate French reference vowels.

## Tuning & troubleshooting

- **No audio / device errors:** select a device explicitly using `--device`.  
- **Latency / CPU:** lower `SAMPLE_RATE` (e.g., 12000), or increase `FRAME_DUR`/`ANALYSIS_WIN`.  
- **VAD threshold:** if nothing appears, lower `RMS_VAD_THRESHOLD` (default 0.01).  
- **Formant ranges:** edit the reference table in `REF_VOWELS`.  
- **Accuracy:** LPC formant tracking is approximate; for research-grade results, use Praat or parselmouth.

## Notes

- Reference vowel positions are **approximate** and vary across speakers.  
- Nasal vowels are not explicitly modeled.  
- This tool is for **real-time feedback**, not phonetic measurement precision.

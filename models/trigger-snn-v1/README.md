# Acoustic trigger SNN v1

A spiking neural network (LIF neurons, snntorch) that listens to 5-second audio clips and decides **drone: yes / no**.
It is meant as an always-on, high-recall **pre-filter**: it should never miss a drone, and false alarms are expected.
A second stage (CNN / YOLO / operator) filters them out before the camera is used.

**The weights are included in this folder** (`snn_seed0.pt`, 0.2 MB). The SHA256 checksum is in `package.json` and is checked on load.

## Quick start

```bash
pip install -r models/trigger-snn-v1/requirements.txt
python models/trigger-snn-v1/snn_trigger.py path/to/clip.wav
python models/trigger-snn-v1/snn_trigger.py --dir path/to/challenge-5-acoustic-visual-cuas/audio/valid --out valid_snn.jsonl
```

Output per clip: `{"id", "drone_probability", "wake_triggered", "threshold"}`.
Input must be a **16 kHz** WAV (stereo is averaged to mono). Clips are cut or zero-padded to 5 s. CPU is enough: 56 clips take about 6 s including loading.

From Python:

```python
from snn_trigger import load_ensemble, predict, read_clip   # run with models/trigger-snn-v1 on sys.path
models = load_ensemble()
prob = predict(models, read_clip(path).unsqueeze(0))[0]
```

## How it works

1. **Log-Mel** with 64 bands, a 20 ms step (251 time steps per clip), and per-clip level normalization so gain/AGC does not matter.
2. Each time step feeds **Linear → 256 LIF neurons** (learned decay β, surrogate-gradient training).
3. A non-spiking LIF readout integrates over time. Its value is averaged per **1-second window**, and the **loudest window** decides.
   A drone only has to be audible for one second of the clip.
4. Wake if the probability is ≥ **0.6331**. One model (seed 0). An ensemble of the 3 training seeds was slightly better
   (F1 0.70, 11 false alarms), but needs 3× the compute, so it was left out for efficiency.

The model has 16,899 parameters (about 4 million multiply-adds per 5-second clip). Training used only the Challenge 05 train split (276 clips), with augmentation against microphone/codec
domain shift: mixed-in background noise, random gain ±12 dB, AGC simulation, low-pass 2.5–7 kHz, lossy-codec artifacts and light SpecAugment.

## Results on Challenge 05 `valid/` (56 clips, 13 drones)

| Recall | Precision | F1 | False alarms | Camera on |
|---|---|---|---|---|
| **1.00 (13/13)** | 0.52 | 0.68 | 12 of 43 | 45 % |

- Under simulated domain shift (AGC, gain, low-pass, codec, background) at the same threshold, all 13 drones were still detected
  (measured for all 3 training seeds).
- **Limitations:**
  - Threshold and epochs were chosen on `valid/`, so these numbers are optimistic. There is no labelled independent test set.
  - With only 13 drones, single clips move the numbers a lot.
  - On unseen battlefield-like sounds (AudioSet explosions, gunfire, shouting, heavy engines), this v1 triggers on about 60 % of clips.
    Version 2 (in progress) adds external negative examples and lowered that to about 38 % in first tests.
  - Clip `c5_0157` is labelled drone, but by ear and by PANNs it sounds like a train. Labels are teacher-generated and not human-reviewed.
- Not a ranging or localization model. It only says whether drone sound is present in the 5-second window.

## Provenance

- Data: EDTH Berlin 2026 Challenge 05 pack (official train/valid split). License not stated by organizers, hackathon use only.
- Training code and experiments: separate `audio-models` project, tag `v1-challenge-only`, run `snn_wav_enc_v1/c00`, seed 0.


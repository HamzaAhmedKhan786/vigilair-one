# LIF audio detector

`train_lif_audio.py` trains the binary drone-sound model and scores 16-bit PCM WAV recordings. It converts audio into log-Mel features and uses 96 leaky integrate-and-fire neurons with a learned readout.

The trained checkpoint is `out/drone_lif.pt`. Shared recordings are in the project-level `media` folder. The backend loads this checkpoint when you analyze a matching MP4 and WAV in **Video replay**.

Run these commands from the project root in Command Prompt.

```cmd
.venv\Scripts\python.exe audio_detector\train_lif_audio.py predict --wav media\sample.wav
```

To train again from the supplied archive, choose a new output filename to preserve the current model.

```cmd
.venv\Scripts\python.exe audio_detector\train_lif_audio.py train --archive "%USERPROFILE%\Downloads\EDTH Hackathon 2026.zip" --epochs 30 --out audio_detector\out\trial.pt
```

The archive has 276 labeled training clips and 56 labeled validation clips. The script reserves part of training for checkpoint and threshold selection, then reports results on the separate validation split. It scores five-second windows, combines channels to mono, and resamples to 16 kHz.

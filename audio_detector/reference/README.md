# Reference acoustic architectures

Adapted from [Sumesh18/Acoustic_and_Visual_Processing_Drone](https://github.com/Sumesh18/Acoustic_and_Visual_Processing_Drone), files `audio_detector/common.py`, `audio_mn.py`, and `audio_panns.py`, retrieved 28 November 2026.

Local changes use package imports, the project's PCM WAV reader, and a Torch implementation of the unwarped Kaldi triangular mel banks to avoid a torchaudio binary dependency. EfficientAT source and its license are under `models/EfficientAT`.

The comparison trains new three-seed classification heads on frozen official ImageNet or AudioSet features. It does not load the reference's field-trained release weights or reproduce its external-data mixing recipe. The 5-second and class-balanced options are local variants. The two- and three-backbone ensembles average the member scores. The LIF model is the separate existing binary model.

Official initial checkpoints were downloaded from torchvision, the [EfficientAT releases](https://github.com/fschmid56/EfficientAT/releases), and [PANNs on Zenodo](https://zenodo.org/records/3987831). Checkpoint digests and evaluation protocol are recorded in `artifacts/model-comparison.json`.

from pathlib import Path
from types import SimpleNamespace
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.fetch_esc_hard_negatives import main as download
download()
from audio_detector.train_fast_lif_room import main as train
train(SimpleNamespace(archive=Path.home()/'Downloads/EDTH Hackathon 2026.zip',epochs=60))

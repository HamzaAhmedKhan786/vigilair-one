# YOLO + ByteTrack

Place your trusted Ultralytics checkpoint in this folder as `drone-yolo26n.pt`. Its class list must include `drone`, `uav`, `uas` or `quadcopter`. The loader also accepts a compatible Ultralytics detection checkpoint under a different filename when the configured path matches it.

Set the following in the project's `.env`. Use the SHA-256 from a trusted release or a checkpoint you produced.

```dotenv
REPLAY_VISUAL_WEIGHTS=models/visual-replay/yolo-bytetrack/drone-yolo26n.pt
REPLAY_VISUAL_WEIGHTS_SHA256=replace_with_the_trusted_sha256
```

Restart the API. In **Video replay**, select **YOLO + ByteTrack** to run this pipeline on its own, or **Compare both** to compare with RF-DETR Nano. Track IDs refer to the current replay and continuous visual-check interval. Bounding boxes are in video pixels.

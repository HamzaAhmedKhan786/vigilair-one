# RF-DETR Nano + IoU

Place a trusted full RF-DETR Nano ONNX detector trained with a drone class in this folder as `drone-rfdetr-nano.onnx`. The replay adapter expects one `float32` input with shape `1 × 3 × 384 × 384` and the raw `dets` and `labels` outputs. Check the export against that contract before running the comparison.

Set the following in the project's `.env`. Replace the example class list with the exact class order of your trained export.

```dotenv
RFDETR_ONNX_PATH=models/visual-replay/rfdetr-iou/drone-rfdetr-nano.onnx
RFDETR_CLASS_NAMES=drone,bird
# RFDETR_ONNX_SHA256=replace_with_the_trusted_sha256
```

Restart the API. In **Video replay**, select **RF-DETR Nano + IoU** to run this pipeline on its own, or **Compare both** to compare with YOLO. RF-DETR runs through ONNX Runtime on CPU. The tracker associates boxes with the previous checked frame. A gap or loss of box overlap can produce a new ID.

from functools import lru_cache
from PIL import Image
from ultralytics import YOLO


@lru_cache(maxsize=1)
def _load_yolo():
    return YOLO("yolov8n.pt")


def detect_objects(image: Image.Image, conf_threshold: float = 0.25) -> dict:
    model = _load_yolo()
    img_rgb = image.convert("RGB")
    results = model.predict(source=img_rgb, conf=conf_threshold, verbose=False)

    result = results[0]
    plotted_bgr = result.plot()
    plotted_rgb = Image.fromarray(plotted_bgr[:, :, ::-1])

    detections = []
    if result.boxes is not None and len(result.boxes) > 0:
        names = result.names
        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            xyxy = [round(float(x), 1) for x in box.xyxy[0].tolist()]
            detections.append({
                "class": names.get(cls_id, str(cls_id)),
                "confidence": round(conf, 4),
                "bbox": xyxy,
            })

    return {
        "annotated_image": plotted_rgb,
        "detections": detections,
        "count": len(detections),
    }
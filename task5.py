import cv2, numpy as np, os
try:
    from ultralytics import YOLO
    HAS_YOLO = True
except Exception:
    HAS_YOLO = False

_model = None
def _load():
    global _model
    if not HAS_YOLO:
        return None
    if _model is None:
        _model = YOLO('yolov8n.pt')  # will auto-download on first run
    return _model

def process_image(path, outdir):
    img = cv2.imread(path)
    if img is None:
        return None, "Invalid image."
    out = img.copy()
    people, cars = 0, 0

    model = _load()
    if model is None:
        return None, "YOLO not installed. Please `pip install ultralytics`."

    results = model(img)
    for r in results:
        # each result has .boxes; iterate boxes
        for b in r.boxes:
            cls_id = int(b.cls[0])
            x1,y1,x2,y2 = map(int, b.xyxy[0].tolist())
            if cls_id == 0:  # person class
                people += 1
                cv2.rectangle(out, (x1,y1), (x2,y2), (0,255,0), 2)
            if cls_id in [2,3,5,7]:  # car, motorcycle, bus, truck
                cars += 1
                roi = img[max(0,y1):y2, max(0,x1):x2]
                if roi.size == 0:
                    continue
                b,g,r = roi.mean(axis=(0,1))
                is_blue = (b > r+15) and (b > g+15)
                color = (0,0,255) if is_blue else (255,0,0)  # red for blue cars, blue for others
                cv2.rectangle(out, (x1,y1), (x2,y2), color, 2)

    annotated = os.path.join(outdir, f"annotated_{os.path.basename(path)}")
    cv2.imwrite(annotated, out)
    summary = f"Cars: {cars}\nPeople: {people}\n(Red boxes = Blue cars, Blue boxes = Other cars)"
    return annotated, summary

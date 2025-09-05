import cv2, base64, numpy as np, re

# Dummy set of recognized words (replace with ML if needed)
WORDS = ["Hello", "Yes", "No", "Thanks", "Help"]

def predict_from_image(path):
    img = cv2.imread(path)
    if img is None: 
        return "Invalid image"
    return _predict(img)

def predict_from_base64(data_url):
    m = re.match(r'data:image/[^;]+;base64,(.*)', data_url)
    if not m: 
        return "Invalid image"
    b = base64.b64decode(m.group(1))
    arr = np.frombuffer(b, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None: 
        return "Invalid image"
    return _predict(img)

def _predict(img):
    # Simple contour area → map to one of the demo words
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total_area = sum(cv2.contourArea(c) for c in contours)
    idx = int(total_area) % len(WORDS)
    return WORDS[idx]

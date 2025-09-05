import cv2, numpy as np, os
# DeepFace for real age/gender
try:
    from deepface import DeepFace
    HAS_DF = True
except Exception:
    HAS_DF = False

def _estimate_age_gender(img_path):
    if not HAS_DF:
        return None, None
    try:
        analysis = DeepFace.analyze(img_path=img_path, actions=['age','gender'], enforce_detection=False)
        a = analysis[0] if isinstance(analysis, list) else analysis
        return a.get('age', None), a.get('gender', None)
    except Exception:
        return None, None

def _hair_length_heuristic(img):
    # heuristic: proportion of dark pixels in lower/side ROI
    h, w = img.shape[:2]
    roi = img[int(h*0.2): int(h*0.9), int(w*0.1): int(w*0.9)]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]
    hair_score = float(np.sum(th)) / (th.size * 255.0)
    return "Long" if hair_score > 0.22 else "Short"

def analyze(path):
    img = cv2.imread(path)
    if img is None:
        return "Could not read image."
    hair = _hair_length_heuristic(img)
    age, gender = _estimate_age_gender(path)
    return f"Hair: {hair}\nAge: {age if age is not None else 'unknown'}\nGender: {gender if gender else 'unknown'}"

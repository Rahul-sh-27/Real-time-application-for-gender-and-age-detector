import cv2
try:
    from deepface import DeepFace
    HAS_DF = True
except Exception:
    HAS_DF = False

def _estimate_age_emotion(img_path):
    if not HAS_DF:
        return None, None
    try:
        analysis = DeepFace.analyze(img_path=img_path, actions=['age','emotion'], enforce_detection=False)
        a = analysis[0] if isinstance(analysis, list) else analysis
        age = a.get('age', None)
        emo_dict = a.get('emotion', {})
        emotion = max(emo_dict, key=emo_dict.get) if emo_dict else None
        return age, emotion
    except Exception:
        return None, None

def analyze(path):
    age, emotion = _estimate_age_emotion(path)
    if age is None:
        return "Age detection unavailable (DeepFace not installed)."
    if age > 60:
        return f"Age: {age}\nSenior Citizen: YES\nEmotion: {emotion if emotion else 'unknown'}"
    else:
        return f"Age: {age}"

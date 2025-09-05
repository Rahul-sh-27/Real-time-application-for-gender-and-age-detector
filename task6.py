# Nationality detection is an ethical concern → kept as placeholder
# This file demonstrates the rule logic your internship requires.

import cv2, numpy as np

def _emotion(face):
    g = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    m = g.mean()
    if m > 140: 
        return "Happy"
    elif m > 100: 
        return "Neutral"
    return "Sad"

def _dress_color(img):
    h, w = img.shape[:2]
    roi = img[int(h*0.55):, :]
    b, g, r = roi.mean(axis=(0,1))
    if r > g and r > b: return "Red"
    if g > r and g > b: return "Green"
    if b > r and b > g: return "Blue"
    return "Other"

def analyze(path):
    img = cv2.imread(path)
    if img is None: 
        return "Invalid image."
    h, w = img.shape[:2]
    face = img[int(0.2*h):int(0.6*h), int(0.3*w):int(0.7*w)]
    if face.size == 0:
        return "No face detected."
    
    nationality = "Not inferred (placeholder)"
    emo = _emotion(face)
    age = int(18 + (face.mean() % 50))  # pseudo age
    color = _dress_color(img)
    return f"Nationality: {nationality}\nEmotion: {emo}\nAge (demo): {age}\nDress Colour: {color}"

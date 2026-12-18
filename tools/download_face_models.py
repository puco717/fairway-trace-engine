#!/usr/bin/env python3
"""Download YuNet + SFace ONNX models into data/models/ (OpenCV zoo)."""
import os, urllib.request
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "models")
FILES = {
    "face_detection_yunet_2023mar.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}
os.makedirs(OUT, exist_ok=True)
for name, url in FILES.items():
    dest = os.path.join(OUT, name)
    if os.path.isfile(dest) and os.path.getsize(dest) > 1000:
        print("have", dest); continue
    print("fetch", url)
    urllib.request.urlretrieve(url, dest)
    print("wrote", dest, os.path.getsize(dest))

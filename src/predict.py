"""
Predict the gender of every person in a frame.

Examples
--------
python src/predict.py --image path/to/photo.jpg            # saves annotated copy to outputs/
python src/predict.py --image photo.jpg --model cnn        # use the CNN instead of ML model
python src/predict.py --webcam                             # live webcam, press q to quit
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import joblib
import numpy as np

from config import CLASSES, CNN_SIZE, MODELS_DIR, ROOT_DIR
from features import extract_features
from preprocessing import (center_square, crop_with_margin, detect_faces, read_image,
                           to_gray_face, to_rgb_face)


class GenderPredictor:
    def __init__(self, kind: str = "ml"):
        self.kind = kind
        if kind == "ml":
            bundle = joblib.load(MODELS_DIR / "gender_ml_model.joblib")
            self.model = bundle["model"]
        else:
            from tensorflow import keras
            self.model = keras.models.load_model(MODELS_DIR / "gender_cnn.keras")

    def predict_face(self, face_bgr: np.ndarray) -> tuple[str, float]:
        if self.kind == "ml":
            feats = extract_features(to_gray_face(face_bgr))[None, :]
            p_male = float(self.model.predict_proba(feats)[0, 1])
        else:
            x = to_rgb_face(face_bgr, CNN_SIZE)[None].astype("float32")
            p_male = float(self.model.predict(x, verbose=0)[0, 0])
        label = CLASSES[int(p_male >= 0.5)]
        return label, p_male if label == "male" else 1 - p_male

    def annotate(self, img_bgr: np.ndarray) -> tuple[np.ndarray, list[dict]]:
        out, results = img_bgr.copy(), []
        boxes = detect_faces(img_bgr)
        if not boxes:  # treat the whole image as one (already cropped) face
            label, conf = self.predict_face(center_square(img_bgr))
            results.append({"box": None, "gender": label, "confidence": round(conf, 4)})
            cv2.putText(out, f"{label} {conf:.0%}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2)
            return out, results
        for box in boxes:
            label, conf = self.predict_face(crop_with_margin(img_bgr, box))
            x, y, w, h = box
            colour = (255, 128, 0) if label == "male" else (203, 0, 255)
            cv2.rectangle(out, (x, y), (x + w, y + h), colour, 2)
            cv2.putText(out, f"{label} {conf:.0%}", (x, max(20, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
            results.append({"box": box, "gender": label, "confidence": round(conf, 4)})
        return out, results


def run_image(pred: GenderPredictor, path: str):
    img = read_image(path)
    if img is None:
        raise SystemExit(f"Cannot read image: {path}")
    out, results = pred.annotate(img)
    out_dir = ROOT_DIR / "outputs"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"pred_{Path(path).stem}.jpg"
    cv2.imwrite(str(out_path), out)
    for r in results:
        print(r)
    print(f"Annotated image saved to {out_path}")


def run_webcam(pred: GenderPredictor, cam: int = 0):
    cap = cv2.VideoCapture(cam)
    if not cap.isOpened():
        raise SystemExit("Webcam not available")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out, _ = pred.annotate(frame)
        cv2.imshow("Gender Detection - press q to quit", out)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--webcam", action="store_true")
    ap.add_argument("--model", choices=["ml", "cnn"], default="ml")
    a = ap.parse_args()
    p = GenderPredictor(a.model)
    if a.webcam:
        run_webcam(p)
    elif a.image:
        run_image(p, a.image)
    else:
        ap.error("give --image PATH or --webcam")

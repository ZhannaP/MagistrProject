from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Sequence

import cv2
import numpy as np

DEFAULT_CLASS_NAMES = ["angry", "fear", "happy", "sad", "surprise", "neutral"]

EMOTION_TRANSLATIONS = {
    "happy": "Радість",
    "sad": "Смуток",
    "angry": "Злість",
    "surprise": "Подив",
    "fear": "Страх",
    "disgust": "Відраза",
    "neutral": "Нейтральний",
}


@dataclass
class Detection:
    label: str
    label_ua: str
    confidence: float
    box: tuple


@dataclass
class PredictionResult:
    annotated_image: np.ndarray
    detections: List[Detection]
    face_found: bool


class EmotionModel:

    def __init__(
        self,
        weights_path: str,
        confidence_threshold: float = 0.4,
        face_detector=None,
        class_names: Optional[Sequence[str]] = None,
        preprocess: str = "auto",
        use_clahe: bool = True,
    ):
        self.weights_path = weights_path
        self.confidence_threshold = confidence_threshold
        self.face_detector = face_detector
        self._class_names = list(class_names or DEFAULT_CLASS_NAMES)
        self.preprocess = preprocess
        self.use_clahe = use_clahe

        self._model = None
        self._input_h = 48
        self._input_w = 48
        self._channels = 1
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def load(self) -> None:
        if not os.path.isfile(self.weights_path):
            raise FileNotFoundError(
                f"Файл моделі не знайдено: {self.weights_path}\n"
                f"Вкажіть правильний шлях до файлу .keras або .h5 з навченою моделлю."
            )

        import tensorflow as tf

        model = tf.keras.models.load_model(self.weights_path, compile=False)

        shape = model.input_shape 
        if isinstance(shape, list):
            shape = shape[0]
        _, self._input_h, self._input_w, self._channels = shape

        n_out = int(model.output_shape[-1])
        if n_out != len(self._class_names):
            raise ValueError(
                f"Модель має {n_out} вихідних класів, а у class_names — "
                f"{len(self._class_names)}. Перевірте порядок і кількість класів."
            )

        self._model = model

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def class_names(self) -> dict:
        return dict(enumerate(self._class_names))

    def predict(self, image_bgr: np.ndarray) -> PredictionResult:
        if not self.is_loaded:
            raise RuntimeError("Модель не завантажена. Спочатку викличте load().")

        if self.face_detector is None:
            h, w = image_bgr.shape[:2]
            boxes = [(0, 0, w, h)]
        else:
            boxes = self.face_detector.detect(image_bgr)

        detections = self._classify_faces(image_bgr, boxes)
        annotated = self._draw_detections(image_bgr.copy(), detections)

        return PredictionResult(
            annotated_image=annotated,
            detections=detections,
            face_found=len(detections) > 0,
        )

    def _preprocess_face(self, face_bgr: np.ndarray) -> np.ndarray:
        if self._channels == 1:
            gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
            if self.use_clahe:
                gray = self._clahe.apply(gray)
            img = cv2.resize(gray, (self._input_w, self._input_h))
            img = img.astype("float32")[..., np.newaxis]
        else:
            rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
            img = cv2.resize(rgb, (self._input_w, self._input_h)).astype("float32")

        mode = self.preprocess
        if mode == "auto":
            mode = "rescale" if self._channels == 1 else "mobilenet"
        img = img / 255.0 if mode == "rescale" else img / 127.5 - 1.0
        return img

    def _classify_faces(self, image_bgr: np.ndarray, boxes) -> List[Detection]:
        crops, valid_boxes = [], []
        for (x1, y1, x2, y2) in boxes:
            crop = image_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crops.append(self._preprocess_face(crop))
            valid_boxes.append((x1, y1, x2, y2))

        if not crops:
            return []

        probs = self._model.predict(np.stack(crops), verbose=0)

        detections: List[Detection] = []
        for box, p in zip(valid_boxes, probs):
            idx = int(np.argmax(p))
            conf = float(p[idx])
            if conf < self.confidence_threshold:
                continue
            label = self._class_names[idx]
            detections.append(
                Detection(
                    label=label,
                    label_ua=EMOTION_TRANSLATIONS.get(label.lower(), label),
                    confidence=conf,
                    box=box,
                )
            )
        return detections

    @staticmethod
    def _draw_detections(image: np.ndarray, detections: List[Detection]) -> np.ndarray:
        for det in detections:
            x1, y1, x2, y2 = det.box
            color = (60, 180, 75)  # зелений (BGR)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

            caption = f"{det.label_ua} {det.confidence * 100:.0f}%"
            (text_w, text_h), _ = cv2.getTextSize(
                caption, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            cv2.rectangle(
                image,
                (x1, max(0, y1 - text_h - 10)),
                (x1 + text_w + 6, y1),
                color,
                -1,
            )
            cv2.putText(
                image,
                caption,
                (x1 + 3, max(15, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        return image

    @staticmethod
    def best_detection(detections: List[Detection]) -> Optional[Detection]:
        if not detections:
            return None
        return max(detections, key=lambda d: d.confidence)

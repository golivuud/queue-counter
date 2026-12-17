"""Детектор людей YOLOX-Tiny, вход 416 × 416, класс person (COCO)."""
from pathlib import Path

import cv2
import numpy as np


class PeopleDetector:
    def __init__(self):
        model = Path(__file__).parent / "models/tiny.onnx"
        self.net = cv2.dnn.readNetFromONNX(str(model))
        grids, strides = [], []
        for stride in (8, 16, 32):
            n = 416 // stride
            grids.append(np.indices((n, n))[::-1].reshape(2, -1).T)
            strides.append(np.full((n * n, 1), stride))
        self.grid = np.vstack(grids)
        self.stride = np.vstack(strides)

    def __call__(self, image):
        h, w = image.shape[:2]
        ratio = 416 / max(w, h)
        resized = cv2.resize(image, (max(1, int(w * ratio)), max(1, int(h * ratio))))
        padded = np.full((416, 416, 3), 114, np.uint8)
        padded[:resized.shape[0], :resized.shape[1]] = resized
        self.net.setInput(cv2.dnn.blobFromImage(padded))
        pred = self.net.forward()[0]
        scores = pred[:, 4] * pred[:, 5]
        mask = scores > 0.30
        stride = self.stride[mask] / ratio
        center = (pred[mask, :2] + self.grid[mask]) * stride
        size = np.exp(pred[mask, 2:4]) * stride
        start = np.clip(center - size / 2, 0, (w - 1, h - 1))
        end = np.clip(center + size / 2, 0, (w - 1, h - 1))
        boxes = np.rint(np.hstack((start, end - start))).astype(int)
        keep = cv2.dnn.NMSBoxes(boxes.tolist(), scores[mask].tolist(), 0.30, 0.5)
        return [boxes[i] for i in keep if min(boxes[i, 2:]) > 0]

# detector.py

from ultralytics import YOLO
import time
import config  # 💡 NOU: Importăm config-ul pentru a citi dinamic IOU_THRESHOLD

class Detector:
    def __init__(self, model_path, conf=0.4, imgsz=640, target_classes=None):
        self.model = YOLO(model_path)
        self.conf = conf
        self.imgsz = imgsz
        self.target_classes = target_classes if target_classes else []

    def infer(self, frame):
        start_time = time.time()

        # Rulăm inferența YOLOv8 aplicând profilele dinamice din scenariul ales
        results = self.model(
            frame,
            conf=self.conf,
            imgsz=self.imgsz,
            iou=getattr(config, "IOU_THRESHOLD", 0.45),  # 🔥 NOU: Aplică iou_threshold din profilul dinamic
            verbose=False
        )

        fps = 1.0 / (time.time() - start_time)
        return results[0], fps

    def parse(self, result):
        """
        Extrage detecțiile structurate și le filtrează strict după clasele țintă.
        """
        detections = []

        if result.boxes is None:
            return detections

        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = result.names[cls_id]

            # 🎯 Filtrare Inteligentă: Adăugăm detecția DOAR dacă se află în lista target_classes
            if label in self.target_classes:
                detections.append({
                    "bbox": (int(x1), int(y1), int(x2), int(y2)),
                    "confidence": conf,
                    "class_id": cls_id,
                    "label": label
                })

        return detections
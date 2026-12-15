from ultralytics import YOLO


class YOLODetector:
    def __init__(self, model_path, conf=0.5, iou=0.45, imgsz=640):
        print(f"正在載入模型: {model_path} ...")
        self.model = YOLO(model_path)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.class_names = self.model.names

    def detect(self, frame):
        results = self.model.predict(
            source=frame,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            classes=[0],
            max_det=500,
            half=True,  # 啟用 GPU 半精度加速 (無 NVIDIA 顯卡請勿加此行)
            verbose=False,
        )

        result = results[0]
        annotated_frame = result.plot()

        detections = []
        for box in result.boxes:
            cls_id = int(box.cls[0])
            detections.append(
                {
                    "class_id": cls_id,
                    "class_name": self.class_names[cls_id],
                    "confidence": float(box.conf[0]),
                    "bbox": box.xyxy[0].tolist(),
                }
            )

        return annotated_frame, detections

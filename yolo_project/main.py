import cv2
import time
import config
from src.camera import CameraStream
from src.screen import ScreenStream
from src.detector import YOLODetector

def main():
    # 1. 根據設定檔決定影像來源
    try:
        if config.INPUT_MODE == "screen":
            stream = ScreenStream(region=config.SCREEN_REGION)
        else:
            stream = CameraStream(source=config.CAMERA_INDEX)
    except RuntimeError as e:
        print(e)
        return

    detector = YOLODetector(
        model_path=config.MODEL_PATH,
        conf=config.CONF_THRESHOLD,
        iou=config.IOU_THRESHOLD,
        imgsz=config.IMG_SIZE
    )

    window_name = "YOLO Detection"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    # 讓辨識結果視窗保持在最上層，避免點擊瀏覽器時被蓋住
    cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)

    print("開始即時辨識！按 'q' 鍵離開程式。")
    prev_time = 0

    try:
        while True:
            frame = stream.get_frame()
            if frame is None:
                continue

            # 2. 執行人物辨識
            annotated_frame, detections = detector.detect(frame)

            # 3. 計算 FPS 與人數
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time) if prev_time > 0 else 0
            prev_time = curr_time
            cv2.putText(
                annotated_frame, 
                f"FPS: {fps:.1f} | Persons: {len(detections)}", 
                (15, 35), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                1, (0, 255, 0), 2
            )

            # 4. 顯示畫面 (建議拖曳到螢幕另一側，避免遮擋到原本的影片區域造成無限鏡像)
            cv2.imshow(window_name, annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        stream.release()
        cv2.destroyAllWindows()
        print("程式已安全關閉。")

if __name__ == "__main__":
    main()
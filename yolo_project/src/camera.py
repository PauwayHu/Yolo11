import cv2

class CameraStream:
    def __init__(self, source=0, width=1280, height=720):
        # Windows 平台加上 cv2.CAP_DSHOW 可大幅加快 USB 攝影機開啟速度
        self.cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        
        if not self.cap.isOpened():
            raise RuntimeError(f"無法開啟攝影機 (編號: {source})，請確認 USB 連線與虛擬攝影機軟體是否已啟動。")

    def get_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return None
        return frame

    def release(self):
        self.cap.release()
import cv2
import numpy as np
import mss

class ScreenStream:
    def __init__(self, region):
        self.sct = mss.mss()
        self.region = region

    def get_frame(self):
        # 擷取指定螢幕區域 (回傳格式為 BGRA)
        screenshot = self.sct.grab(self.region)
        frame = np.array(screenshot)
        # 移除 Alpha 透明度通道，轉為 OpenCV 標準 BGR 格式
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    def release(self):
        self.sct.close()
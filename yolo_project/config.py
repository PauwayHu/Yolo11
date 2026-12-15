# 模型設定 (辨識人物可用 "yolo11n.pt"，要同時抓骨架可用 "yolo11n-pose.pt")
MODEL_PATH = "yolo11s.pt"

# 輸入來源模式: "camera" (USB手機鏡頭) 或 "screen" (電腦螢幕畫面)
INPUT_MODE = "screen"

# 攝影機設定 (INPUT_MODE 為 "camera" 時使用)
CAMERA_INDEX = 0

# 螢幕擷取區域設定 (INPUT_MODE 為 "screen" 時使用，單位：像素)
# 建議只框選瀏覽器影片播放器的區域，辨識速度最快、不會抓到網頁旁的小圖示
SCREEN_REGION = {
    "top": 230,     # 避開上方瀏覽器工具列與黑邊
    "left": 145,    # 避開左側黑邊
    "width": 730,   # 剛好包住圖片寬度
    "height": 420   # 剛好包住圖片高度
}

# 降低信心度門檻，讓背影與模糊人頭也能被抓出來
CONF_THRESHOLD = 0.20

# 調高 IOU 門檻 (預設 0.45)，允許人群高度重疊時保留更多重疊框
IOU_THRESHOLD = 0.65

# 提高輸入解析度，保留遠處小人頭的細節
IMG_SIZE = 960
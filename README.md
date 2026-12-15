🎯 Python YOLO Modular Real-Time Detection一個高度模組化的 Python YOLO 即時物件與人物辨識架構。支援透過 USB 連接手機鏡頭（Iriun Webcam） 或 即時擷取電腦螢幕指定區域 作為影像來源，並將推論核心完全獨立，讓你隨時無縫抽換官方權重、Hugging Face 下載的第三方 .pt 檔，或是自行訓練的 best.pt。✨ 專案特色模組化設計（Plug & Play）：將硬體攝影機讀取、螢幕區域擷取與 YOLO 推論引擎完全解耦，擴充與維護更容易。雙模影像輸入：一行設定即可在「USB 手機鏡頭」與「電腦螢幕畫面擷取」之間切換。彈性抽換權重：原生支援 YOLOv8 / YOLOv9 / YOLOv10 / YOLO11 官方模型（自動下載）與自訂 .pt 權重檔。支援 GPU 硬體加速：支援 NVIDIA CUDA 與 FP16 半精度推理，大幅提升即時辨識 FPS。📁 專案目錄結構yolo_project/
├── venv/                  # Python 虛擬環境
├── weights/               # 存放自訂或第三方下載的 .pt 模型權重檔
├── src/
│   ├── __init__.py        # 標記 src 為 Python 套件模組 (空白檔案即可)
│   ├── camera.py          # 影像模組 A：讀取 USB 手機虛擬攝影機
│   ├── screen.py          # 影像模組 B：高速擷取電腦螢幕指定區域
│   └── detector.py        # 核心模組：載入 YOLO 模型並執行推論與過濾
├── config.py              # 參數設定中心 (切換模式、模型路徑、門檻值)
├── main.py                # 主程式入口 (串接影像流、推論與 FPS 顯示)
└── README.md              # 專案說明文件
🚀 快速開始（PowerShell 終端機指令）請於專案根目錄（例如 D:\yolo_project）開啟 PowerShell 終端機，依序執行以下指令完成環境建置：1. 建立並啟動虛擬環境 (venv)# 建立虛擬環境
python -m venv venv

# 啟動虛擬環境 (Windows PowerShell)
venv\Scripts\activate
提示：成功啟動後，終端機提示字元最前方會出現 (venv) 字樣。2. 安裝必要依賴套件# 更新 pip (選用)
python -m pip install --upgrade pip

# 安裝 Ultralytics (YOLO)、OpenCV 與高速螢幕擷取套件
pip install ultralytics opencv-python mss numpy
3. 檢查並啟用 NVIDIA GPU (CUDA) 加速（強烈建議）pip install ultralytics 預設會安裝 CPU 版本的 PyTorch。若你的電腦配有 NVIDIA 獨立顯卡，請執行以下指令確認並切換為 GPU 版本，以獲得最高 FPS：# 1. 檢查目前是否已啟用 GPU 加速
python -c "import torch; print('CUDA可用:', torch.cuda.is_available()); print('顯卡:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '無')"

# 2. 若電腦有 NVIDIA 獨顯，但上方顯示 False，請執行以下兩行改裝 CUDA 12.4 GPU 版 PyTorch
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
4. 啟動與關閉程式# 啟動即時辨識主程式
python main.py
關閉程式：點擊跳出的 YOLO Detection 視窗後，按鍵盤上的 q 鍵即可安全釋放資源並關閉。離開虛擬環境：執行 deactivate。📱 手機 USB 鏡頭前置設定（Iriun Webcam）當 config.py 中的 INPUT_MODE = "camera" 時，請依以下步驟將 Android 手機作為高畫質 USB 攝影機：安裝軟體：在 Android 手機與 Windows 電腦皆安裝 Iriun Webcam。開啟開發人員選項：手機進入「設定 > 關於手機」，連續點擊「版本號碼」7 次。開啟 USB 偵錯：進入「開發人員選項」，開啟 USB 偵錯（小米／紅米機型需一併開啟 USB 偵錯（安全設定））。連接電腦：使用具備資料傳輸功能的 USB 線連接電腦，將手機下拉通知列的 USB 用途改為「傳輸檔案」，並於授權視窗點擊「一律允許」。保持連線：同時開啟手機與電腦端的 Iriun Webcam，確認電腦端出現鏡頭畫面後再執行 python main.py（執行期間請保持電腦端 Iriun 視窗開啟，可最小化至工作列）。⚙️ 參數設定與模型抽換 (config.py)所有核心設定皆集中於 config.py，無需改動主程式即可調整：參數名稱說明常用範例值MODEL_PATH模型權重路徑（支援官方名稱自動下載或本地 .pt 路徑）"yolo11n.pt"、"yolo11s.pt"、"yolo11n-pose.pt"、"weights/best.pt"INPUT_MODE影像輸入來源切換"camera"（手機鏡頭）或 "screen"（螢幕擷取）CAMERA_INDEX攝影機裝置編號0（無內建鏡頭桌機）或 1、2（筆電外接）SCREEN_REGION螢幕擷取的像素座標範圍{"top": 200, "left": 120, "width": 800, "height": 450}CONF_THRESHOLD信心度門檻（越低越容易抓到遠處或模糊目標）0.25 ~ 0.50IOU_THRESHOLD重疊抑制門檻（密集人群重疊時可調高）0.45 ~ 0.65IMG_SIZE模型推論輸入解析度640（預設平衡）或 960（高解析度小目標）USE_HALF是否開啟 FP16 半精度加速（僅限 NVIDIA GPU）True 或 False自訂模型提醒：src/detector.py 預設加入 classes=[0] 以過濾並只顯示「人物（person）」。若你替換為自己訓練的專屬模型（如車牌、安全帽、特定零件），請記得將 src/detector.py 中的 classes=[0] 移除。🛠️ 常見問題排錯 (FAQ)Q1：執行後報錯 無法開啟攝影機 或畫面黑屏？確認電腦端 Iriun Webcam 已成功顯示手機畫面且未關閉，接著依序測試將 config.py 中的 CAMERA_INDEX 改為 0、1 或 2。Q2：使用 screen 模式時，辨識視窗出現「無限鏡像」殘影？因為 YOLO Detection 視窗遮擋到了 SCREEN_REGION 的擷取範圍。請將結果視窗拖曳至螢幕另一側，完全避開原始影片區域即可。Q3：FPS（幀數）過低、畫面卡頓？請確認是否已依「步驟 3」安裝 GPU 版 PyTorch，並將 USE_HALF 設為 True；若電腦無獨立顯卡，建議使用輕量級的 yolo11n.pt 並將 IMG_SIZE 維持在 640。

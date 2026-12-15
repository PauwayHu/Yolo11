# 🎯 Modular YOLO Real-Time Detection (USB Phone Camera & Screen Capture)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Ultralytics](https://img.shields.io/badge/YOLO-Ultralytics%20v8%2F11-00FFFF)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?logo=opencv&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows-lightgrey?logo=windows)

一套採用模組化架構設計的 Python YOLO 即時物件與人物偵測專案。支援透過 **USB 連接手機作為高畫質網路攝影機（Iriun Webcam）**，也可一鍵切換為 **電腦螢幕指定區域即時擷取**，並能隨時抽換官方權重、第三方 `.pt` 模型或自行訓練的 `best.pt`。

---

## 📁 專案目錄結構

```text
yolo_project/
├── venv/                  # Python 虛擬環境
├── weights/               # 存放自訂或第三方 .pt 模型檔 (如 best.pt)
├── src/
│   ├── __init__.py        # 標記為 Python 套件 (建立空白檔案即可)
│   ├── camera.py          # 影像模組 A：USB 手機虛擬攝影機串流
│   ├── screen.py          # 影像模組 B：高速電腦螢幕區域擷取 (mss)
│   └── detector.py        # 核心模組：YOLO 模型載入與推論邏輯
├── config.py              # 設定中心：切換輸入來源、模型路徑、門檻參數
└── main.py                # 主程式入口：串接影像串流、辨識與 FPS 顯示
README.md                  # 專案說明與終端機操作指南
```

---

## 🚀 環境建置與終端機指令 (Windows PowerShell)

請開啟終端機並進入專案根目錄（例如 `D:\yolo_project`），依序執行以下指令：

### 1. 建立並啟動虛擬環境 (`venv`)

```powershell
# 建立虛擬環境
python -m venv venv

# 啟動虛擬環境 (成功後提示字元前方會出現 (venv))
venv\Scripts\activate
```

> **⚠️ PowerShell 權限排錯**：若啟動時出現 `因為這個系統上已停用指令碼執行` 錯誤，請先執行以下指令開放權限，再重新執行 `venv\Scripts\activate`：
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

### 2. 安裝相依套件

```powershell
# 更新 pip (選用)
python -m pip install --upgrade pip

# 安裝 YOLO (Ultralytics)、OpenCV 與高速螢幕擷取套件
pip install ultralytics opencv-python mss numpy
```

### 3. 啟用 NVIDIA GPU (CUDA) 加速 *(強烈建議，大幅提升 FPS)*

`pip install ultralytics` 預設安裝 CPU 版 PyTorch。若電腦配有 NVIDIA 獨立顯卡，請執行以下指令檢測並安裝 CUDA GPU 版本：

```powershell
# 步驟 A：檢查目前是否已啟用 CUDA
python -c "import torch; print('CUDA可用:', torch.cuda.is_available()); print('顯卡:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '無')"

# 步驟 B：若顯示 False，請移除 CPU 版並改裝 CUDA 12.4 GPU 版 PyTorch
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cu124](https://download.pytorch.org/whl/cu124)
```

### 4. 執行與結束程式

```powershell
# 啟動即時辨識
python main.py
```

* **結束程式**：點擊辨識視窗後，按下鍵盤 **`q`** 鍵即可安全釋放資源並關閉。

---

## 📱 USB 手機鏡頭連線步驟 (Iriun Webcam)

1. 於**手機端**與 **Windows 電腦端**皆安裝 **Iriun Webcam**。
2. 開啟手機 **設定 > 關於手機**，連續點擊 **版本號碼 7 次** 啟用「開發人員選項」。
3. 進入 **開發人員選項**，開啟 **USB 偵錯**（小米 / 紅米機型請一併開啟 **USB 偵錯（安全設定）**）。
4. 使用具備**資料傳輸功能**的 USB 線連接電腦，手機下拉通知列將 USB 用途改為 **傳輸檔案 (MTP)**，並於彈出視窗勾選 **一律允許 USB 偵錯**。
5. 啟動電腦端與手機端 Iriun Webcam，待畫面出現後即可執行 `python main.py`（桌機無內建鏡頭時 `CAMERA_INDEX` 通常為 `0`）。

---

## ⚙️ 模型抽換與常見調校 (`config.py`)

| 應用情境 | `MODEL_PATH` | `CONF_THRESHOLD` | `IMG_SIZE` | 說明 |
| :--- | :--- | :---: | :---: | :--- |
| **一般即時偵測 (追求高 FPS)** | `"yolo11n.pt"` | `0.45` | `640` | 首次執行自動下載，速度最快 |
| **密集人群 / 遠距離小目標** | `"yolo11s.pt"` | `0.20` | `960` | 需搭配調高 `IOU_THRESHOLD = 0.65` |
| **人體 17 關節骨架偵測** | `"yolo11n-pose.pt"` | `0.50` | `640` | 適合半身或全身動作捕捉 |
| **自訂 / 第三方訓練權重** | `"weights/best.pt"` | `0.40` | `640` | 相容 YOLOv8 / v9 / v10 / v11 `.pt` 檔 |

### 常見問題排查

* **螢幕擷取出現無限鏡像**：執行 `INPUT_MODE = "screen"` 時，請將瀏覽器影片視窗置於螢幕左側，並將跳出的 `YOLO Detection` 視窗拖曳至螢幕右側，避免兩者畫面重疊。
* **密集人物辨識率低**：請確認 `SCREEN_REGION` 已裁切掉瀏覽器網址列與黑邊，並於 `src/detector.py` 的 `predict()` 中加入 `max_det=500`。
* **開啟攝影機失敗**：將 `config.py` 中的 `CAMERA_INDEX` 依序嘗試 `0`、`1`、`2`，並確認電腦端 Iriun Webcam 視窗保持開啟（可縮小至工作列，勿完全關閉）。

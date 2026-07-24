# 🔥 Fire Detection System Using CNN Algorithm & Alert Generation

A real-time fire detection system built with a MobileNetV2-based Convolutional Neural Network (CNN),
OpenCV for live camera inference, and a multi-channel alert module (audible buzzer + email notification).

Mini Project – II, Department of Computer Engineering, Sanjay Bhokare Group of Institutes, Miraj
(Dr. Babasaheb Ambedkar Technological University, Lonere) — Academic Year 2025-26.

**Team:** Rugved Kulkarni, Rohit Jadhav, Mohammad Aayan Kalangade
**Guide:** Ms. P.P. Baji

---

## How it works

1. **Dataset collection** — auto-downloads the [DeepQuestAI Fire-Smoke dataset](https://github.com/DeepQuestAI/Fire-Smoke-Dataset)
   (fire, smoke, and neutral images) and reorganizes it into `train/fire`, `train/no_fire`, `val/fire`, `val/no_fire`.
2. **Data cleaning** — scans and removes any corrupt or invalid image files before training.
3. **Model training** — fine-tunes a frozen MobileNetV2 backbone (ImageNet weights) with a small
   classification head (GlobalAveragePooling → Dropout → Dense/sigmoid) for binary fire/no-fire classification.
4. **Real-time detection** — runs inference on a live webcam feed via OpenCV; a confidence threshold
   + consecutive-frame check filters out transient false positives.
5. **Alert generation** — on a confirmed fire event, plays an audible buzzer and emails a snapshot to a
   configured recipient, both on cooldown timers to avoid alert spam.

## Dataset

Trained on a combined dataset of **8,000 fire images, 5,000 smoke images, and 6,000 non-fire images**
(fire + smoke merged into a single "fire" class for binary classification).

## Results

| Metric      | Value  |
|-------------|--------|
| Accuracy    | 83.50% |
| Precision   | 83.84% |
| Recall      | 83.00% |
| F1-Score    | 83.42% |
| Specificity | 84.00% |

Real-time inference ran at ~12 FPS on a standard CPU (no GPU required).

## Project structure

```
fire_cnn_project/
├── scripts/
│   ├── 1_download_dataset.py    # downloads + organizes the dataset
│   ├── 1b_clean_dataset.py      # removes corrupt/invalid images
│   ├── 2_train_cnn.py           # trains the MobileNetV2-based CNN
│   ├── 3_realtime_detect.py     # live webcam detection + alerts
│   └── 4_test_on_image.py       # run inference on a single image
├── requirements.txt
├── .env.example                 # template for email alert credentials
├── .gitignore
└── README.md
```

## Setup

```bash
git clone https://github.com/<your-username>/fire-detection-cnn.git
cd fire-detection-cnn
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Configure email alerts (optional but required for `3_realtime_detect.py` email feature)

1. Copy `.env.example` to `.env`.
2. Fill in `SENDER_EMAIL`, `SENDER_APP_PASSWORD` (a [Gmail App Password](https://myaccount.google.com/apppasswords),
   not your normal password — requires 2FA enabled on the account), and `RECEIVER_EMAIL`.
3. Load the `.env` file before running (e.g. `pip install python-dotenv` and add
   `from dotenv import load_dotenv; load_dotenv()` at the top of the script, or export the variables
   manually in your shell / system environment variables).

`.env` is git-ignored — never commit real credentials.

## Usage

```bash
python scripts/1_download_dataset.py
python scripts/1b_clean_dataset.py
python scripts/2_train_cnn.py
python scripts/3_realtime_detect.py      # live webcam detection
python scripts/4_test_on_image.py path/to/image.jpg
```

## Tech stack

TensorFlow / Keras · MobileNetV2 (transfer learning) · OpenCV · NumPy · Pillow · Matplotlib · scikit-learn

## Future scope

- Multi-class detection (fire / smoke / normal) instead of binary
- Bounding-box fire localization with YOLOv8
- Edge deployment on Raspberry Pi / NVIDIA Jetson
- SMS/WhatsApp alerts and IoT actuator integration (sprinklers, exhaust fans)

## References

See the full project report for literature review and citations.

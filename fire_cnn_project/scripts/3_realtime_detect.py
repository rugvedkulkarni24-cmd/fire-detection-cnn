import os, cv2, time, smtplib, ssl, threading, winsound
from email.message import EmailMessage
import numpy as np
import tensorflow as tf

# ---------------- CONFIG ----------------
# Credentials are NEVER hardcoded here. Set them as environment variables
# (or in a local .env file that is gitignored — see README for setup).
SENDER_EMAIL        = os.environ.get("SENDER_EMAIL")
SENDER_APP_PASSWORD = os.environ.get("SENDER_APP_PASSWORD")
RECEIVER_EMAIL      = os.environ.get("RECEIVER_EMAIL")
SMTP_HOST, SMTP_PORT = "smtp.gmail.com", 465

if not all([SENDER_EMAIL, SENDER_APP_PASSWORD, RECEIVER_EMAIL]):
    print(
        "WARNING: SENDER_EMAIL / SENDER_APP_PASSWORD / RECEIVER_EMAIL are not set.\n"
        "Email alerts will be skipped. See README.md for how to configure them.\n"
    )

CONFIDENCE_THRESHOLD    = 0.70   # min probability to count as fire
CONSEC_FRAMES_REQUIRED  = 8      # fire must appear this many frames in a row
EMAIL_COOLDOWN_SECONDS  = 30     # don't send another email within this window
BEEP_COOLDOWN_SECONDS   = 5      # don't beep again within this window
CAMERA_INDEX            = 0
IMG_SIZE                = (224, 224)

# Beep settings (Windows winsound)
BEEP_FREQUENCY  = 1000   # Hz  — higher = shriller
BEEP_DURATION   = 300    # ms per beep
BEEP_REPEAT     = 10     # how many times to beep in one alert


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "model", "fire_cnn.keras")

print("Loading model:", MODEL_PATH)
model = tf.keras.models.load_model(MODEL_PATH, safe_mode=False, compile=False)
print("Model loaded.")


def play_beep_alert():
    """Beep repeatedly in a background thread so camera doesn't freeze."""
    try:
        for _ in range(BEEP_REPEAT):
            winsound.Beep(BEEP_FREQUENCY, BEEP_DURATION)
            time.sleep(0.1)   # tiny gap between beeps
        print("[BEEP] alert played.")
    except Exception as e:
        print(f"[BEEP] failed: {e}")


def send_email_alert(snapshot_path: str):
    """Send email with snapshot in a background thread."""
    if not all([SENDER_EMAIL, SENDER_APP_PASSWORD, RECEIVER_EMAIL]):
        print("[EMAIL] skipped — credentials not configured.")
        return
    try:
        msg = EmailMessage()
        msg["Subject"] = "FIRE ALERT — detected by CNN camera"
        msg["From"]    = SENDER_EMAIL
        msg["To"]      = RECEIVER_EMAIL
        msg.set_content(
            "The fire-detection CNN has detected fire on the camera feed.\n"
            f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            "See attached snapshot."
        )
        with open(snapshot_path, "rb") as f:
            msg.add_attachment(f.read(), maintype="image", subtype="jpeg",
                               filename=os.path.basename(snapshot_path))
        ctx = ssl.create_default_context()
        with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, context=ctx) as s:
            s.login(SENDER_EMAIL, SENDER_APP_PASSWORD.replace(" ", ""))
            s.send_message(msg)
        print(f"[EMAIL] alert sent to {RECEIVER_EMAIL}")
    except Exception as e:
        print(f"[EMAIL] failed: {e}")


def predict_frame(frame_bgr) -> float:
    img = cv2.resize(frame_bgr, IMG_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype("float32")
    # NOTE: do NOT call preprocess_input here — the model already has it as a Lambda layer
    p = model.predict(np.expand_dims(img, 0), verbose=0)[0][0]
    return float(p)


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)  # CAP_DSHOW = faster on Windows
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam. Close other apps using the camera.")

    consec         = 0
    last_email_ts  = 0.0
    last_beep_ts   = 0.0
    snap_dir       = os.path.join(ROOT, "model", "alerts")
    os.makedirs(snap_dir, exist_ok=True)

    print("Press Q in the window to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        prob    = predict_frame(frame)
        is_fire = prob >= CONFIDENCE_THRESHOLD
        consec  = consec + 1 if is_fire else 0

        # ---- overlay ----
        color = (0, 0, 255) if is_fire else (0, 200, 0)
        label = f"FIRE  {prob*100:5.1f}%" if is_fire else f"safe  {prob*100:5.1f}%"
        cv2.rectangle(frame, (10, 10), (320, 60), (0, 0, 0), -1)
        cv2.putText(frame, label, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

        # ---- alert trigger ----
        if consec >= CONSEC_FRAMES_REQUIRED:
            now = time.time()

            # Beep alert
            if (now - last_beep_ts) > BEEP_COOLDOWN_SECONDS:
                threading.Thread(target=play_beep_alert, daemon=True).start()
                last_beep_ts = now

            # Email alert
            if (now - last_email_ts) > EMAIL_COOLDOWN_SECONDS:
                snap_path = os.path.join(snap_dir, f"fire_{int(now)}.jpg")
                cv2.imwrite(snap_path, frame)
                print(f"[ALERT] fire confirmed ({consec} frames). Snapshot: {snap_path}")
                threading.Thread(target=send_email_alert, args=(snap_path,), daemon=True).start()
                last_email_ts = now
                consec = 0

        cv2.imshow("Fire Detection CNN  -  press Q to quit", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q') or key == 27:   # q, Q, or ESC
            break
        if cv2.getWindowProperty("Fire Detection CNN  -  press Q to quit",
                                 cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


import sys, os, cv2, numpy as np, tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

if len(sys.argv) < 2:
    print("Usage: python scripts/4_test_on_image.py <image_path>")
    sys.exit(1)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model = tf.keras.models.load_model(os.path.join(ROOT, "model", "fire_cnn.keras"), safe_mode=False)

img = cv2.imread(sys.argv[1])
if img is None:
    raise FileNotFoundError(sys.argv[1])
x = cv2.cvtColor(cv2.resize(img, (224, 224)), cv2.COLOR_BGR2RGB).astype("float32")
prob = float(model.predict(np.expand_dims(preprocess_input(x), 0), verbose=0)[0][0])
print(f"P(fire) = {prob:.3f}  ->  {'FIRE' if prob >= 0.5 else 'no fire'}")

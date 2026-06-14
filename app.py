# ================================================================
#  app.py  —  Butterfly Classifier Flask API
#  Run: python app.py
#  Open: http://localhost:5000
# ================================================================

import os, json, io, base64
import numpy as np
from flask import Flask, request, jsonify, render_template
import tensorflow as tf
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# ── Config ───────────────────────────────────────────────────
VGG_MODEL_PATH = "best_vgg16.keras"
CNN_MODEL_PATH = "best_cnn_scratch.keras"
LABEL_MAP_PATH = os.path.join("results", "label_map.json")

IMG_SIZE      = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

MODELS    = {}
IDX2LABEL = {}


def load_resources():
    global IDX2LABEL

    if os.path.exists(LABEL_MAP_PATH):
        with open(LABEL_MAP_PATH) as f:
            raw = json.load(f)
        IDX2LABEL = {int(k): v for k, v in raw.items()}
        print(f"  [OK] Labels loaded: {len(IDX2LABEL)} species")
    else:
        print(f"  [WARN] {LABEL_MAP_PATH} not found!")

    for key, path in [('vgg', VGG_MODEL_PATH), ('cnn', CNN_MODEL_PATH)]:
        if os.path.exists(path):
            print(f"  Loading {key.upper()} model...")
            MODELS[key] = tf.keras.models.load_model(path)
            print(f"  [OK] {key.upper()} model loaded")
        else:
            print(f"  [SKIP] {path} not found")


def preprocess(pil_img):
    img = pil_img.convert('RGB').resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.expand_dims(arr, 0)


# ── Routes ───────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/health')
def health():
    return jsonify({
        'status':  'ok',
        'models':  list(MODELS.keys()),
        'species': len(IDX2LABEL)
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    if not MODELS:
        return jsonify({'error': 'No model loaded. Place best_vgg16.keras in project folder.'}), 500
    if 'image' not in request.files:
        return jsonify({'error': 'No image file received.'}), 400

    file = request.files['image']
    if not file.filename:
        return jsonify({'error': 'No file selected.'}), 400

    try:
        img_bytes = file.read()
        pil_img   = Image.open(io.BytesIO(img_bytes))
        inp       = preprocess(pil_img)

        model_key = 'vgg' if 'vgg' in MODELS else 'cnn'
        probs     = MODELS[model_key].predict(inp, verbose=0)[0]
        top5      = np.argsort(probs)[::-1][:5]

        predictions = [{
            'rank':       int(i + 1),
            'species':    IDX2LABEL.get(int(idx), f"Class {idx}"),
            'confidence': float(round(probs[idx] * 100, 2))
        } for i, idx in enumerate(top5)]

        # Preview image base64
        preview = pil_img.convert('RGB').copy()
        preview.thumbnail((400, 400))
        buf = io.BytesIO()
        preview.save(buf, format='JPEG', quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode('utf-8')

        return jsonify({
            'success':     True,
            'model':       model_key.upper(),
            'top_species': predictions[0]['species'],
            'top_conf':    predictions[0]['confidence'],
            'predictions': predictions,
            'preview':     f"data:image/jpeg;base64,{b64}"
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ── Start ────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\n" + "=" * 50)
    print("  BUTTERFLY CLASSIFIER — Flask API")
    print("=" * 50)
    load_resources()
    print(f"\n  Running at: http://localhost:5000")
    print("=" * 50 + "\n")
    app.run(debug=False, host='0.0.0.0', port=5000)

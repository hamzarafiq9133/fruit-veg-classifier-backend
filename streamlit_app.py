"""
Fruit & Vegetable Freshness Check — Streamlit app (card-free hosting)
Model: MobileNetV2 (224x224), 28 classes = 14 items x Fresh / Rotten
Deploy: Streamlit Community Cloud (free, no card needed) from GitHub.

Upload this file to the ROOT of the backend repo
(hamzarafiq9133/fruit-veg-classifier-backend), next to the backend/ folder,
and requirements-streamlit.txt as requirements.txt in the same place.
Model files are read from backend/models/ (already in that repo).
"""
import json
import os
import time

import numpy as np
from PIL import Image
import streamlit as st

MODEL_CANDIDATES = [
    "backend/models/model.tflite",
    "models/model.tflite",
    "fruit-veg-gui/backend/models/model.tflite",
]
CLASSES_CANDIDATES = [
    "backend/models/class_names.json",
    "models/class_names.json",
    "fruit-veg-gui/backend/models/class_names.json",
]

FRUITS = {
    "apple", "banana", "grape", "guava", "jujube",
    "mango", "orange", "pomegranate", "strawberry",
}


def find_file(candidates):
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


@st.cache_resource
def load_model():
    path = find_file(MODEL_CANDIDATES)
    if not path:
        return None, None
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter  # type: ignore
    interpreter = Interpreter(model_path=path)
    interpreter.allocate_tensors()
    classes_path = find_file(CLASSES_CANDIDATES)
    classes = json.load(open(classes_path)) if classes_path else []
    return interpreter, classes


def pretty(raw: str):
    parts = raw.split("__")
    item = parts[0] if parts else raw
    status = parts[1] if len(parts) > 1 else ""
    freshness = "Fresh" if status.lower() == "healthy" else "Rotten"
    kind = "Fruit" if item.lower() in FRUITS else "Vegetable"
    return item, status, freshness, kind


def predict(interpreter, classes, image: Image.Image):
    image = image.convert("RGB").resize((224, 224))
    # 0-255 float32: the model does /127.5 - 1 internally.
    arr = np.expand_dims(np.array(image, dtype=np.float32), axis=0)
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    t0 = time.time()
    interpreter.set_tensor(input_details[0]["index"], arr)
    interpreter.invoke()
    probs = np.array(
        interpreter.get_tensor(output_details[0]["index"])[0], dtype=float
    )
    probs = probs / probs.sum()
    inference_ms = (time.time() - t0) * 1000
    order = np.argsort(probs)[::-1]
    top3 = []
    for i in order[:3]:
        raw = classes[int(i)]
        item, status, freshness, kind = pretty(raw)
        top3.append({
            "class": raw, "item": item, "status": status,
            "freshness": freshness, "type": kind,
            "confidence": float(probs[int(i)]),
        })
    return top3, inference_ms


st.set_page_config(
    page_title="Fruit & Vegetable Freshness Check",
    page_icon="🍎",
    layout="centered",
)

st.title("🍎 Fruit & Vegetable Freshness Check")
st.write(
    "Upload a photo of a fruit or vegetable. The trained MobileNetV2 model "
    "will identify it and tell you whether it is **Fresh** or **Rotten**."
)

interpreter, classes = load_model()
if interpreter is None:
    st.error("Model file not found. Please check backend/models/model.tflite is in the repo.")
    st.stop()

uploaded = st.file_uploader(
    "Choose a fruit or vegetable image", type=["jpg", "jpeg", "png"]
)

if uploaded is not None:
    image = Image.open(uploaded)
    st.image(image, caption="Uploaded image", width="stretch")
    if st.button("Check Freshness", type="primary", width="stretch"):
        with st.spinner("Checking..."):
            top3, inference_ms = predict(interpreter, classes, image)
        best = top3[0]
        if best["freshness"] == "Fresh":
            st.success(f"## {best['item']} — Fresh ✓")
        else:
            st.error(f"## {best['item']} — Rotten ✗")
        st.write(
            f"**Type:** {best['type']} &nbsp;|&nbsp; "
            f"**Confidence:** {best['confidence'] * 100:.1f}% &nbsp;|&nbsp; "
            f"**Inference:** {inference_ms:.1f} ms"
        )
        st.subheader("Top 3 predictions")
        for t in top3:
            st.write(f"{t['item']} — {t['freshness']}: {t['confidence'] * 100:.1f}%")
            st.progress(min(max(t["confidence"], 0.0), 1.0))

st.caption("Hamza Rafiq · Faculty of Computing, Riphah International University, Islamabad")

with st.expander("About the model — from the research paper"):
    st.write(
        "MobileNetV2 (ImageNet pretrained, frozen backbone) + GlobalAveragePooling + "
        "Dropout 0.25 + Dense 28 (Softmax). Input 224 × 224, Adam lr 0.001, batch 32. "
        "Dataset: 29,277 images, split 70% train / 15% validation / 15% test."
    )
    st.write(
        "**Test results:** 96.31% accuracy (4,230 / 4,392 correct), macro F1 94.72%, "
        "macro precision 94.67%, macro recall 95.05%. Ablation without augmentation "
        "reached 96.97% accuracy. Weakest classes: Rotten Potato (F1 80.90%), "
        "Rotten Bell Pepper (83.44%), Rotten Carrot (84.62%)."
    )
    if classes:
        st.write("**Classes:** " + ", ".join(
            f"{pretty(c)[0]} ({pretty(c)[2]})" for c in classes
        ))

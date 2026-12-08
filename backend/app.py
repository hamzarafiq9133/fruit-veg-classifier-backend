"""
Fruit & Vegetable Freshness Classification API (FastAPI + TensorFlow Lite)
Model: MobileNetV2 (224x224), best_mobilenetv2.keras
Classes: 28 = 14 items x Healthy / Rotten
  Apple, Banana, Bellpepper, Carrot, Cucumber, Grape, Guava, Jujube,
  Mango, Orange, Pomegranate, Potato, Strawberry, Tomato
Files in this folder:
  models/model.tflite      <- converted from best_mobilenetv2.keras (verified, exact float32)
  models/class_names.json  <- the 28 class names, in training order
  models/best_mobilenetv2.keras <- original model (source, not used at runtime)

IMPORTANT preprocessing: the model itself does x/127.5 - 1 inside,
so inference must feed 0-255 float32 images. Do NOT divide by 255 here.

Deploy: Render.com free Web Service.
Port: uses $PORT if set (Render), else 7860.
"""
import io
import json
import os
import time

import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image

MODEL_PATH = "models/model.tflite"
CLASSES_PATH = "models/class_names.json"

# Culinary grouping, for display only — does not affect prediction
FRUITS = {
    "apple", "banana", "grape", "guava", "jujube",
    "mango", "orange", "pomegranate", "strawberry",
}

app = FastAPI(title="Fruit & Vegetable Freshness Classification — MobileNetV2")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

_interpreter = None
_class_names = None


def pretty(raw: str):
    """'Apple__Healthy' -> ('Apple', 'Healthy', 'Fresh', 'Fruit')"""
    parts = raw.split("__")
    item = parts[0] if parts else raw
    status = parts[1] if len(parts) > 1 else ""
    freshness = "Fresh" if status.lower() == "healthy" else "Rotten"
    kind = "Fruit" if item.lower() in FRUITS else "Vegetable"
    return item, status, freshness, kind


def load_classes():
    global _class_names
    if _class_names is not None:
        return _class_names
    if os.path.exists(CLASSES_PATH):
        with open(CLASSES_PATH) as f:
            _class_names = json.load(f)
    else:
        _class_names = []
    return _class_names


def load_interpreter():
    global _interpreter
    if _interpreter is not None:
        return _interpreter
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter  # type: ignore
    _interpreter = Interpreter(model_path=MODEL_PATH)
    _interpreter.allocate_tensors()
    return _interpreter


@app.get("/health")
def health():
    classes = load_classes()
    return {
        "status": "ok",
        "model": "MobileNetV2 (224x224)",
        "model_present": os.path.exists(MODEL_PATH),
        "classes_present": os.path.exists(CLASSES_PATH),
        "num_classes": len(classes),
        "classes": classes,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not os.path.exists(MODEL_PATH):
        return JSONResponse(
            {"error": "Model file models/model.tflite not found on the server."},
            status_code=500,
        )
    classes = load_classes()
    if not classes:
        return JSONResponse(
            {"error": "models/class_names.json not found on the server."},
            status_code=500,
        )

    interpreter = load_interpreter()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    image = image.resize((224, 224))
    # 0-255 float32: the model does /127.5 - 1 internally.
    arr = np.array(image, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)

    t0 = time.time()
    interpreter.set_tensor(input_details[0]["index"], arr)
    interpreter.invoke()
    probs = interpreter.get_tensor(output_details[0]["index"])[0]
    inference_ms = (time.time() - t0) * 1000

    probs = np.array(probs, dtype=float)
    probs = probs / probs.sum()

    if len(classes) != len(probs):
        return JSONResponse(
            {
                "error": f"class_names.json has {len(classes)} classes but the model "
                f"outputs {len(probs)}. Class list and model do not match."
            },
            status_code=500,
        )

    order = np.argsort(probs)[::-1]
    top3 = []
    for i in order[:3]:
        raw = classes[int(i)]
        item, status, freshness, kind = pretty(raw)
        top3.append({
            "class": raw,
            "item": item,
            "status": status,
            "freshness": freshness,
            "type": kind,
            "confidence": float(probs[int(i)]),
        })
    best = top3[0]
    return {
        "predicted_class": best["class"],
        "item": best["item"],
        "status": best["status"],
        "freshness": best["freshness"],
        "type": best["type"],
        "confidence": best["confidence"],
        "top3": top3,
        "inference_ms": inference_ms,
        "num_classes": len(classes),
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)

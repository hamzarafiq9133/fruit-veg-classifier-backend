# models/ — verified files, ready to deploy

1. `model.tflite` (8.6 MB) — converted from `best_mobilenetv2.keras` via the
   concrete-function method in `../convert_to_tflite.py`. Verified:
   max difference vs .keras is ~0.000001, same top prediction.
   Tested: real apple photo → Apple__Healthy 91.6%, real banana photo →
   Banana__Healthy 99.0%.
2. `class_names.json` — 28 classes, in training order:
   14 items (Apple, Banana, Bellpepper, Carrot, Cucumber, Grape, Guava,
   Jujube, Mango, Orange, Pomegranate, Potato, Strawberry, Tomato)
   each x Healthy / Rotten.
3. `best_mobilenetv2.keras` (9.6 MB) — original model, backup only.
   The backend uses `model.tflite` at runtime, not this file.

# Run this in Google Colab AFTER training, in the same session
# where best_mobilenetv2.keras was saved.
# NOTE: plain TFLiteConverter.from_keras_model() FAILS on this model
# (Keras 3 augmentation layers), so use the concrete-function method below.
# It creates model.tflite (exact float32, verified: max diff vs .keras ~1e-6).

import json
import tensorflow as tf

model = tf.keras.models.load_model('best_mobilenetv2.keras')

run = tf.function(lambda inp: model(inp, training=False))
concrete = run.get_concrete_function(
    tf.TensorSpec([1, 224, 224, 3], tf.float32))
converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete], run)
open('model.tflite', 'wb').write(converter.convert())
print("model.tflite saved!")

# class_names = the exact list from training, in order.
# For this project (28 classes):
class_names = [
  "Apple__Healthy", "Apple__Rotten",
  "Banana__Healthy", "Banana__Rotten",
  "Bellpepper__Healthy", "Bellpepper__Rotten",
  "Carrot__Healthy", "Carrot__Rotten",
  "Cucumber__Healthy", "Cucumber__Rotten",
  "Grape__Healthy", "Grape__Rotten",
  "Guava__Healthy", "Guava__Rotten",
  "Jujube__Healthy", "Jujube__Rotten",
  "Mango__Healthy", "Mango__Rotten",
  "Orange__Healthy", "Orange__Rotten",
  "Pomegranate__Healthy", "Pomegranate__Rotten",
  "Potato__Healthy", "Potato__Rotten",
  "Strawberry__Healthy", "Strawberry__Rotten",
  "Tomato__Healthy", "Tomato__Rotten",
]
json.dump(class_names, open('class_names.json', 'w'))
print("class_names.json saved:", len(class_names), "classes")

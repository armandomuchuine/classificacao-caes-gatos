import sys
import cv2
import numpy as np
import tensorflow as tf

if len(sys.argv) < 2:
    print("Uso: python predict.py caminho/para/imagem.jpg")
    raise SystemExit

image_path = sys.argv[1]
model = tf.keras.models.load_model("modelo_caes_gatos.keras")

image = cv2.imread(image_path)
if image is None:
    print("Não foi possível abrir a imagem.")
    raise SystemExit

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image = cv2.resize(image, (128, 128))
image = image.astype("float32") / 255.0
image = np.expand_dims(image, axis=0)

prediction = float(model.predict(image, verbose=0)[0][0])

if prediction >= 0.5:
    print(f"Resultado: cão ({prediction:.2%})")
else:
    print(f"Resultado: gato ({1 - prediction:.2%})")

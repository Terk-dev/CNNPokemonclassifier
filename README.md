# 🎮 Clasificador de Pokémon con CNN

> Proyecto de Deep Learning para reconocimiento de imágenes de Pokémon usando Transfer Learning con MobileNetV2.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-orange?logo=tensorflow&logoColor=white)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-98%25-brightgreen)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 🧠 ¿Qué hace este proyecto?

Un clasificador de imágenes capaz de identificar cuatro Pokémon a partir de una foto. Si la imagen no se parece suficiente a ninguno, el sistema lo dice en lugar de inventarse una respuesta.

| Pokémon | Emoji | Precisión | Recall |
|---|---|---|---|
| Pikachu | ⚡ | 100% | 90% |
| Squirtle | 💧 | 100% | 96% |
| Bulbasaur | 🌿 | 92% | 98% |
| Charmander | 🔥 | 84% | 100% |

**Accuracy global en test: 98%** con 1.525 imágenes de entrenamiento.

---

## 🗂️ Estructura del repositorio

```
📁 pokemon-classifier/
│
├── 📓 clasificador_pokemon_CNN_final.ipynb   # Notebook principal completo
│
├── 📁 dataset/                               # Imágenes de entrenamiento
│   ├── pikachu/       (645 imágenes)
│   ├── squirtle/      (284 imágenes)
│   ├── bulbasaur/     (294 imágenes)
│   └── charmander/    (302 imágenes)
│
├── 🧠 best_pokemon_model.keras               # Mejor modelo guardado (val_accuracy)
├── 🧠 pokemon_classifier_final.keras         # Modelo final exportado
├── 🖼️ model_architecture.png                 # Diagrama de la arquitectura
└── 📄 README.md
```

> ⚠️ La carpeta `dataset/` no se sube a GitHub por su tamaño. Ver sección **Dataset** más abajo.

---

## ⚙️ Instalación

**1. Clona el repositorio**
```bash
git clone https://github.com/tu-usuario/pokemon-classifier.git
cd pokemon-classifier
```

**2. Instala las dependencias**
```bash
pip install tensorflow matplotlib seaborn scikit-learn Pillow gradio
```

**3. (Opcional) Instala Graphviz** para visualizar la arquitectura del modelo
- Descarga desde: https://graphviz.gitlab.io/download/
- Durante la instalación marca *"Add Graphviz to the system PATH"*

---

## 📁 Dataset

El dataset **no está incluido** en el repositorio. Para reproducir el proyecto necesitas crear la siguiente estructura de carpetas:

```
dataset/
  ├── pikachu/
  ├── squirtle/
  ├── bulbasaur/
  └── charmander/
```

Puedes obtener imágenes desde:
- [Kaggle — Pokémon Image Dataset](https://www.kaggle.com/datasets/lantian773030/pokemonclasses)
- Google Images con la extensión *Download All Images*
- Cualquier fuente de imágenes de Pokémon (mínimo ~100 imágenes por clase recomendado)

---

## 🚀 Uso

### Opción A — Ejecutar el notebook completo
Abre `clasificador_pokemon_CNN_final.ipynb` en Jupyter o VS Code y ejecuta las celdas en orden.

### Opción B — Usar el modelo ya entrenado
```python
import numpy as np
from tensorflow import keras
from PIL import Image

# Cargar modelo
model = keras.models.load_model("best_pokemon_model.keras")
CLASS_NAMES = ["pikachu", "squirtle", "bulbasaur", "charmander"]
THRESHOLD = 0.75

# Predecir
img = Image.open("mi_imagen.jpg").convert("RGB").resize((224, 224))
arr = np.expand_dims(np.array(img) / 255.0, axis=0)
probs = model.predict(arr, verbose=0)[0]
idx = np.argmax(probs)

if probs[idx] >= THRESHOLD:
    print(f"Es {CLASS_NAMES[idx]} con {probs[idx]*100:.1f}% de confianza")
else:
    print("No reconocido como Pokémon")
```

### Opción C — Interfaz web con Gradio
Ejecuta la celda 10 del notebook y abre `http://127.0.0.1:7860` en tu navegador.

---

## 🏗️ Arquitectura del modelo

Se usó **Transfer Learning con MobileNetV2** pre-entrenado en ImageNet, con una cabeza clasificadora personalizada.

```
Input (224×224×3)
       ↓
MobileNetV2 (congelado en Fase 1, parcialmente descongelado en Fase 2)
       ↓
GlobalAveragePooling2D
       ↓
Dense(256) → Dropout(0.4)
       ↓
Dense(128) → Dropout(0.3)
       ↓
Dense(4, softmax)
```

El entrenamiento se dividió en **dos fases**:

| Fase | Épocas | Learning Rate | Qué se entrena |
|---|---|---|---|
| 1 — Cabeza nueva | 5 | 1e-3 | Solo la cabeza clasificadora |
| 2 — Fine-tuning | hasta 20 | 1e-5 | Últimas 30 capas de MobileNet + cabeza |

---

## 📊 Resultados

| Métrica | Valor |
|---|---|
| Test Accuracy | **98.0%** |
| Test Loss | 0.056 |
| Mejor Val Accuracy | 95.98% |
| Parámetros totales | ~3.5M |
| Tiempo de entrenamiento | ~15 min (CPU) |

---

## 🐛 Problemas conocidos y soluciones

Durante el desarrollo se encontraron varios problemas interesantes:

- **Imágenes negras en augmentation** → El `RandomBrightness` recibía píxeles en [0,255] en lugar de [0,1]. Solución: normalizar antes de augmentar.
- **El modelo aprendía colores, no formas** → Con CNN desde cero, un coche azul era Squirtle. Solución: Transfer Learning.
- **Desbalance de Pikachu** → El doble de imágenes sesgaba las predicciones. Solución: `class_weight` en el entrenamiento.

---

## 🛠️ Tecnologías

- **TensorFlow / Keras** — construcción y entrenamiento del modelo
- **MobileNetV2** — backbone pre-entrenado (Transfer Learning)
- **Gradio** — interfaz web de demostración
- **scikit-learn** — métricas y matriz de confusión
- **Matplotlib / Seaborn** — visualizaciones

---

## 📚 Contexto académico

Este proyecto forma parte de la práctica de **Redes Neuronales Convolucionales** del curso de Deep Learning, siguiendo el flujo completo:

`Business Case → EDA → Preprocesado → Modelo → Entrenamiento → Evaluación → Despliegue`

---

## 📄 Licencia

MIT — libre para usar, modificar y distribuir con atribución.

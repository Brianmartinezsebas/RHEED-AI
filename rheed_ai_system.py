"""
!RHEED-AI: Sistema de Identificación de Patrones de Difracción de Electrones
===========================================================================
^Proyecto: Artificial Intelligence Applied to Pattern Recognition and Data Manipulation

Licencia: MIT (Código Libre / Open Source)

?Módulos:
*  1. Descarga y preparación de datos (get_data)
*  2. Preprocesamiento y aumento de datos (preprocess)
*  3. Entrenamiento del modelo CNN (train)
*  4. Detección en tiempo real (realtime)
*  5. Interfaz gráfica GUI (gui)

?Dependencias:
  pip install tensorflow opencv-python numpy matplotlib scikit-learn
               pillow requests tqdm torch torchvision tkinter (creo que no hay mas)
"""

# !──────────────────────────────────────────────────────────────────────────────
# !SECCIÓN 0 — IMPORTS
# !──────────────────────────────────────────────────────────────────────────────

import os
import sys
import json
import time
import threading
import warnings
import requests
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from pathlib import Path
from datetime import datetime
from collections import deque

import cv2
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# !──────────────────────────────────────────────────────────────────────────────
# !SECCIÓN 1 — CONFIGURACIÓN GLOBAL
# !──────────────────────────────────────────────────────────────────────────────

CONFIG = {
    # Rutas
    "data_dir": Path("./data/rheed_dataset"),
    "model_dir": Path("./models"),
    "log_dir":   Path("./logs"),

    # Clases de patrones RHEED (según literatura)
    # Fuente: Muetzel et al. (2025) arXiv:2602.18243 — U. Notre Dame
    # Fuente: Provence & Comes (2020) Phys. Rev. Materials — Auburn U.
    "classes": [
        "streaky",           # Franjas nítidas → crecimiento 2D tipo Frank-van der Merwe
        "spotty",            # Manchas → crecimiento 3D tipo Volmer-Weber
        "modulated_streaks", # Franjas moduladas → Stranski-Krastanov
        "anomalous_spots",   # Manchas anómalas → crecimiento no epitaxial
        "diffuse",           # Difuso → superficie amorfa o muy rugosa
    ],

    # Hiperparámetros
    "img_size":    (224, 224),
    "batch_size":  32,
    "epochs":      50,
    "lr":          1e-4,
    "val_split":   0.15,
    "test_split":  0.15,

    # Tiempo real
    "realtime_fps":     30,
    "intensity_window": 200,   # cuántos frames guardar para la curva I(t)
    "camera_index":     1,     # índice de cámara (0 = default)
}

for d in [CONFIG["data_dir"], CONFIG["model_dir"], CONFIG["log_dir"]]:
    d.mkdir(parents=True, exist_ok=True)


# !──────────────────────────────────────────────────────────────────────────────
# !SECCIÓN 2 — OBTENCIÓN DE DATOS
# !──────────────────────────────────────────────────────────────────────────────

def download_sample_dataset():
    """
    Descarga imágenes RHEED de muestra y genera datos sintéticos.
    
    ?Fuentes reales sugeridas (requieren solicitud o acceso académico):
      - Grupo Assaf, U. Notre Dame: bassaf@nd.edu
        Paper: arXiv:2602.18243 (CNN para calcogenuros)
      - Grupo Comes, U. Delaware FINCH Lab: comes@udel.edu
        Paper: Phys. Rev. Materials 4, 083807 (2020)
      - NIST Materials Data Repository: data.nist.gov
        Paper: Phys. Rev. Materials 6, 063805 (2022)
      - LAAS-CNRS Toulouse, Wiecha group:
        Paper: arXiv:2503.15339 (azimuthal RHEED + deep learning)
    
    Esta función genera datos sintéticos para prueba cuando no hay datos reales.
    """
    print("=" * 60)
    print("  RHEED-AI — Preparación de Dataset")
    print("=" * 60)

    data_dir = CONFIG["data_dir"]

    # Crear estructura de carpetas por clase
    for cls in CONFIG["classes"]:
        (data_dir / cls).mkdir(parents=True, exist_ok=True)

    total = 0
    for cls_idx, cls_name in enumerate(CONFIG["classes"]):
        cls_path = data_dir / cls_name
        existing = list(cls_path.glob("*.png"))
        n_generate = max(0, 80 - len(existing))  # mínimo 80 imágenes por clase

        print(f"\n  [{cls_idx+1}/{len(CONFIG['classes'])}] Clase: {cls_name}")
        print(f"  Existentes: {len(existing)} — Generando: {n_generate} sintéticas")

        for i in range(n_generate):
            img = _generate_synthetic_rheed(cls_name, seed=cls_idx * 1000 + i)
            fname = cls_path / f"synthetic_{i:04d}.png"
            img_pil = Image.fromarray(img)
            img_pil.save(str(fname))
            total += 1

        print(f"  Total en clase: {len(list(cls_path.glob('*.png')))}")

    print(f"\n  Dataset listo. Total imágenes: {total + sum(len(list((data_dir/c).glob('*.png'))) for c in CONFIG['classes']) - total}")
    print(f"  Ruta: {data_dir.resolve()}")
    return data_dir


def _generate_synthetic_rheed(pattern_type: str, seed: int = 0) -> np.ndarray:
    """
    Genera una imagen sintética de patrón RHEED basada en el tipo.
    
    ?Los patrones se construyen según la física del proceso:
    - streaky:           franjas verticales (difracción de superficie 2D)
    - spotty:            puntos de difracción (islas 3D)
    - modulated_streaks: franjas con modulación de intensidad
    - anomalous_spots:   manchas en posiciones no periódicas
    - diffuse:           fondo difuso, sin estructura clara
    """
    rng = np.random.default_rng(seed)
    H, W = CONFIG["img_size"]
    img = np.zeros((H, W), dtype=np.float32)

    # Fondo: pantalla de fósforo con ruido
    bg_noise = rng.normal(0.05, 0.02, (H, W)).clip(0, 1)
    img += bg_noise

    # Punto especular (siempre presente, varía en intensidad)
    cy, cx = H // 2, W // 2
    spec_int = rng.uniform(0.6, 1.0)
    _add_gaussian_spot(img, cy, cx, sigma=6, intensity=spec_int)

    if pattern_type == "streaky":
        # Franjas de Laue verticales a distancias periódicas
        n_streaks = rng.integers(4, 8)
        spacing = rng.integers(20, 35)
        intensity = rng.uniform(0.5, 0.9)
        for k in range(-n_streaks // 2, n_streaks // 2 + 1):
            x = cx + k * spacing
            if 0 < x < W:
                img[:, max(0, x-2):min(W, x+3)] += intensity * rng.uniform(0.7, 1.0)
        img = img.clip(0, 1)

    elif pattern_type == "spotty":
        # Manchas en posiciones de red recíproca
        n_spots = rng.integers(6, 14)
        spacing = rng.integers(25, 45)
        for _ in range(n_spots):
            sy = cy + rng.integers(-80, 81)
            sx = cx + rng.integers(-spacing * 2, spacing * 2 + 1)
            intensity = rng.uniform(0.4, 0.95)
            _add_gaussian_spot(img, sy, sx, sigma=rng.integers(4, 9), intensity=intensity)

    elif pattern_type == "modulated_streaks":
        # Franjas con intensidad modulada (Kiessig fringes / oscilaciones)
        n_streaks = rng.integers(3, 7)
        spacing = rng.integers(22, 38)
        for k in range(-n_streaks // 2, n_streaks // 2 + 1):
            x = cx + k * spacing
            if 0 < x < W:
                ys = np.arange(H)
                mod = 0.4 + 0.5 * np.sin(ys / rng.uniform(10, 25) + rng.uniform(0, 6.28))
                intensity = rng.uniform(0.4, 0.8)
                img[:, max(0, x-2):min(W, x+3)] += (intensity * mod[:, None])

    elif pattern_type == "anomalous_spots":
        # Manchas en posiciones irregulares (facetas anómalas / polycristalino)
        n_spots = rng.integers(8, 20)
        for _ in range(n_spots):
            sy = rng.integers(20, H - 20)
            sx = rng.integers(20, W - 20)
            intensity = rng.uniform(0.3, 0.85)
            _add_gaussian_spot(img, sy, sx, sigma=rng.integers(3, 7), intensity=intensity)

    elif pattern_type == "diffuse":
        # Fondo difuso, sin estructura periódica (superficie amorfa)
        blur_radius = rng.integers(8, 20)
        noise_layer = rng.uniform(0.1, 0.4, (H, W)).astype(np.float32)
        kernel = np.ones((blur_radius, blur_radius), np.float32) / blur_radius**2
        noise_layer = cv2.filter2D(noise_layer, -1, kernel)
        img += noise_layer

    img = img.clip(0, 1)

    # Aplicar ruido de cámara CCD real
    readout_noise = rng.normal(0, 0.015, img.shape).astype(np.float32)
    img = (img + readout_noise).clip(0, 1)

    # Convertir a uint8 RGB (el modelo acepta 3 canales)
    img_u8 = (img * 255).astype(np.uint8)
    img_rgb = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2RGB)
    img_rgb = cv2.resize(img_rgb, (W, H))

    return img_rgb


def _add_gaussian_spot(img: np.ndarray, cy: int, cx: int,
                        sigma: float = 5, intensity: float = 1.0):
    """Agrega un spot gaussiano a la imagen (in-place)."""
    H, W = img.shape
    y, x = np.ogrid[:H, :W]
    gauss = intensity * np.exp(-((y - cy)**2 + (x - cx)**2) / (2 * sigma**2))
    img += gauss.astype(np.float32)


# !─────────────────────────────────────────────────────────────────────────────
# !SECCIÓN 3 — PREPROCESAMIENTO
# !─────────────────────────────────────────────────────────────────────────────

def build_data_generators(data_dir: Path):
    """
    Construye generadores de datos con aumento para entrenamiento.
    Técnicas de aumento adaptadas a RHEED (sin flip horizontal que
    rompería la simetría del patrón, pero sí rotaciones pequeñas).
    """
    img_size = CONFIG["img_size"]

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=5,           # RHEED es sensible al ángulo
        width_shift_range=0.05,
        height_shift_range=0.05,
        zoom_range=0.08,
        brightness_range=[0.85, 1.15],
        fill_mode="nearest",
        validation_split=CONFIG["val_split"],
    )

    val_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=CONFIG["val_split"],
    )

    train_gen = train_datagen.flow_from_directory(
        str(data_dir),
        target_size=img_size,
        batch_size=CONFIG["batch_size"],
        class_mode="categorical",
        subset="training",
        shuffle=True,
        seed=42,
    )

    val_gen = val_datagen.flow_from_directory(
        str(data_dir),
        target_size=img_size,
        batch_size=CONFIG["batch_size"],
        class_mode="categorical",
        subset="validation",
        shuffle=False,
        seed=42,
    )

    print(f"\n  Clases detectadas: {train_gen.class_indices}")
    print(f"  Imágenes entrenamiento: {train_gen.samples}")
    print(f"  Imágenes validación:    {val_gen.samples}")

    return train_gen, val_gen


# !─────────────────────────────────────────────────────────────────────────────
# !SECCIÓN 4 — MODELO CNN (Transfer Learning EfficientNetB0)
# !─────────────────────────────────────────────────────────────────────────────

def build_model(n_classes: int) -> keras.Model:
    """
    CNN basada en EfficientNetB0 con transfer learning desde ImageNet.
    
    ?Arquitectura:
      - Base: EfficientNetB0 congelada (extrae features generales)
      - Cabeza custom: GlobalAvgPool → Dense(256) → Dropout → Softmax
    
    ?Referencias:
      - Tan & Le (2019) EfficientNet: Rethinking Model Scaling for CNNs
      - Muetzel et al. (2025): usaron ResNet50 para RHEED, 94.9% accuracy
      - Provence & Comes (2020): usaron PCA+k-means para segmentación temporal
    """
    img_size = CONFIG["img_size"]
    inp = keras.Input(shape=(*img_size, 3), name="rheed_image")

    # Keras 3 / TF 2.16+: no se puede usar tf.* sobre KerasTensors.
    # EfficientNetB0 espera píxeles en [0,255]; reescalamos con una capa.
    x = layers.Rescaling(scale=255.0, name="to_255")(inp)

    # Base preentrenada (congelada en fase 1)
    # Se construye sin input_tensor para máxima compatibilidad con Keras 3.
    base = EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=(*img_size, 3),
    )
    base.trainable = False
    x = base(x, training=False)

    # Cabeza de clasificación
    features = layers.GlobalAveragePooling2D(name="gap")(x)
    features = layers.BatchNormalization()(features)
    features = layers.Dense(256, activation="relu", name="dense_1")(features)
    features = layers.Dropout(0.4)(features)
    features = layers.Dense(128, activation="relu", name="dense_2")(features)
    features = layers.Dropout(0.3)(features)
    output = layers.Dense(n_classes, activation="softmax", name="predictions")(features)

    model = keras.Model(inputs=inp, outputs=output, name="RHEED_CNN")

    model.compile(
        optimizer=keras.optimizers.Adam(CONFIG["lr"]),
        loss="categorical_crossentropy",
        metrics=["accuracy", keras.metrics.TopKCategoricalAccuracy(k=2, name="top2_acc")],
    )

    return model


def train_model(model: keras.Model, train_gen, val_gen) -> keras.callbacks.History:
    """
    Entrenamiento en dos fases:
      Fase 1: solo la cabeza (base congelada) — convergencia rápida
      Fase 2: fine-tuning de las últimas capas de EfficientNet
    """
    model_path = CONFIG["model_dir"] / "rheed_model_best.keras"
    log_dir    = CONFIG["log_dir"] / datetime.now().strftime("%Y%m%d_%H%M%S")

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            str(model_path),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-7,
            verbose=1,
        ),
        keras.callbacks.TensorBoard(log_dir=str(log_dir), histogram_freq=1),
        keras.callbacks.CSVLogger(str(CONFIG["log_dir"] / "training_log.csv")),
    ]

    print("\n" + "=" * 60)
    print("  FASE 1: Entrenamiento de la cabeza (base congelada)")
    print("=" * 60)

    history1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=min(20, CONFIG["epochs"]),
        callbacks=callbacks,
        verbose=1,
    )

    # Fase 2: descongelar las últimas 30 capas de EfficientNet
    print("\n" + "=" * 60)
    print("  FASE 2: Fine-tuning (últimas capas descongeladas)")
    print("=" * 60)

    # Buscar la capa EfficientNet de forma robusta (compatible Keras 2 y 3)
    base_model = None
    for layer in model.layers:
        if "efficientnet" in layer.name.lower():
            base_model = layer
            break
    if base_model is None:
        print("  [Aviso] No se encontro EfficientNet para fine-tuning; saltando fase 2.")
        return history1
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(CONFIG["lr"] * 0.1),
        loss="categorical_crossentropy",
        metrics=["accuracy", keras.metrics.TopKCategoricalAccuracy(k=2, name="top2_acc")],
    )

    history2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=CONFIG["epochs"],
        initial_epoch=len(history1.history["loss"]),
        callbacks=callbacks,
        verbose=1,
    )

    print(f"\n  Modelo guardado en: {model_path}")
    return history2


def evaluate_model(model: keras.Model, val_gen):
    """Muestra métricas y matriz de confusión."""
    print("\n" + "=" * 60)
    print("  EVALUACIÓN DEL MODELO")
    print("=" * 60)

    val_gen.reset()
    y_pred_probs = model.predict(val_gen, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = val_gen.classes[:len(y_pred)]

    class_names = list(val_gen.class_indices.keys())
    print("\n  Reporte de clasificación:")
    print(classification_report(y_true, y_pred, target_names=class_names))

    # Matriz de confusión
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)
    ax.set(xticks=range(len(class_names)),
           yticks=range(len(class_names)),
           xticklabels=class_names,
           yticklabels=class_names,
           ylabel="Etiqueta real",
           xlabel="Predicción",
           title="Matriz de Confusión — RHEED-AI")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(str(CONFIG["log_dir"] / "confusion_matrix.png"), dpi=150)
    plt.show()
    print(f"  Figura guardada en: {CONFIG['log_dir']}/confusion_matrix.png")


# !──────────────────────────────────────────────────────────────────────────────
# !SECCIÓN 5 — INTENSIDAD TEMPORAL (curva I vs t)
# !──────────────────────────────────────────────────────────────────────────────

def extract_intensity(frame: np.ndarray, roi: tuple = None) -> float:
    """
    Extrae la intensidad del punto especular de un frame.
    
    Parámetro roi: (x1, y1, x2, y2) en píxeles.
    Si es None, usa el centro del frame (±15% del ancho).
    
    El punto especular oscila durante el crecimiento capa a capa
    (oscilaciones RHEED) con periodo = tiempo de 1 monocapa.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    H, W = gray.shape

    if roi is None:
        cx, cy = W // 2, H // 2
        dx = int(W * 0.15)
        dy = int(H * 0.10)
        roi_img = gray[cy - dy:cy + dy, cx - dx:cx + dx]
    else:
        x1, y1, x2, y2 = roi
        roi_img = gray[y1:y2, x1:x2]

    if roi_img.size == 0:
        return 0.0

    # Intensidad: percentil 95 del ROI (robusto a ruido puntual)
    return float(np.percentile(roi_img, 95)) / 255.0


# !──────────────────────────────────────────────────────────────────────────────
# !SECCIÓN 6 — INTERFAZ GRÁFICA (GUI)
# !──────────────────────────────────────────────────────────────────────────────

class RHEEDApp(tk.Tk):
    """
    GUI principal del sistema RHEED-AI.
    
    ?Paneles:
      - Izquierda: vista de cámara en tiempo real + overlay de predicción
      - Centro:    curva de intensidad I(t) del punto especular
      - Derecha:   panel de control (inicio/parada, configuración, log)
    
    ?Para ejecutar con video de prueba:
        app = RHEEDApp(model=model, source="test_video.mp4")
        app.mainloop()
    
    ?Para cámara real:
        app = RHEEDApp(model=model, source=0)
        app.mainloop()
    """

    COLORS = {
        "bg":         "#1a1a2e",
        "panel":      "#16213e",
        "accent":     "#0f3460",
        "highlight":  "#e94560",
        "text":       "#eaeaea",
        "success":    "#00c896",
        "warning":    "#f5a623",
        "danger":     "#e94560",
    }

    CLASS_COLORS = {
        "streaky":           "#00c896",
        "spotty":            "#f5a623",
        "modulated_streaks": "#4fc3f7",
        "anomalous_spots":   "#e94560",
        "diffuse":           "#9e9e9e",
    }

    def __init__(self, model=None, source=None):
        super().__init__()
        self.title("RHEED-AI — Identificación de Patrones en Tiempo Real")
        self.geometry("1280x780")
        self.configure(bg=self.COLORS["bg"])
        self.resizable(True, True)

        self.model     = model
        self.source    = source if source is not None else CONFIG["camera_index"]
        self.cap       = None
        self.running   = False
        self.paused    = False

        # Datos en tiempo real
        self.intensity_buffer = deque(maxlen=CONFIG["intensity_window"])
        self.time_buffer      = deque(maxlen=CONFIG["intensity_window"])
        self.t0               = time.time()
        self.current_pred     = "—"
        self.current_conf     = 0.0
        self.frame_count      = 0
        self.roi              = None  # (x1,y1,x2,y2) o None

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # !── Construcción de la UI ──────────────────────────────────────────────

    def _build_ui(self):
        # Título superior
        header = tk.Frame(self, bg=self.COLORS["accent"], height=48)
        header.pack(fill="x", side="top")
        tk.Label(
            header,
            text="⬡  RHEED-AI  —  Reconocimiento de Patrones con IA",
            font=("Courier", 14, "bold"),
            bg=self.COLORS["accent"],
            fg=self.COLORS["text"],
        ).pack(pady=10)

        # Contenedor principal
        main = tk.Frame(self, bg=self.COLORS["bg"])
        main.pack(fill="both", expand=True, padx=8, pady=8)

        # Columna izquierda: video
        left = tk.Frame(main, bg=self.COLORS["panel"], bd=1, relief="solid")
        left.pack(side="left", fill="both", expand=True, padx=(0, 4))
        self._build_video_panel(left)

        # Columna centro: intensidad
        center = tk.Frame(main, bg=self.COLORS["panel"], bd=1, relief="solid", width=320)
        center.pack(side="left", fill="both", padx=4)
        center.pack_propagate(False)
        self._build_intensity_panel(center)

        # Columna derecha: control
        right = tk.Frame(main, bg=self.COLORS["panel"], bd=1, relief="solid", width=260)
        right.pack(side="left", fill="both", padx=(4, 0))
        right.pack_propagate(False)
        self._build_control_panel(right)

    def _build_video_panel(self, parent):
        tk.Label(
            parent,
            text="Vista de Cámara",
            font=("Courier", 11, "bold"),
            bg=self.COLORS["panel"],
            fg=self.COLORS["text"],
        ).pack(pady=(8, 2))

        self.video_label = tk.Label(parent, bg="black")
        self.video_label.pack(fill="both", expand=True, padx=8, pady=4)

        # Overlay de predicción
        pred_frame = tk.Frame(parent, bg=self.COLORS["accent"])
        pred_frame.pack(fill="x", padx=8, pady=(0, 8))

        tk.Label(pred_frame, text="Patrón:", font=("Courier", 10),
                 bg=self.COLORS["accent"], fg=self.COLORS["text"]).grid(row=0, column=0, padx=8, pady=4)
        self.pred_label = tk.Label(
            pred_frame, text="—", font=("Courier", 14, "bold"),
            bg=self.COLORS["accent"], fg=self.COLORS["success"], width=20
        )
        self.pred_label.grid(row=0, column=1, padx=8)

        tk.Label(pred_frame, text="Conf.:", font=("Courier", 10),
                 bg=self.COLORS["accent"], fg=self.COLORS["text"]).grid(row=0, column=2, padx=8)
        self.conf_label = tk.Label(
            pred_frame, text="0.00", font=("Courier", 14, "bold"),
            bg=self.COLORS["accent"], fg=self.COLORS["warning"]
        )
        self.conf_label.grid(row=0, column=3, padx=8)

    def _build_intensity_panel(self, parent):
        tk.Label(
            parent, text="Intensidad Especular I(t)",
            font=("Courier", 11, "bold"),
            bg=self.COLORS["panel"], fg=self.COLORS["text"],
        ).pack(pady=(8, 2))

        # Figura matplotlib embebida
        self.fig_int, self.ax_int = plt.subplots(figsize=(3.0, 3.2))
        self.fig_int.patch.set_facecolor(self.COLORS["panel"])
        self.ax_int.set_facecolor(self.COLORS["bg"])
        self.ax_int.set_xlabel("t (s)", color=self.COLORS["text"], fontsize=9)
        self.ax_int.set_ylabel("I (u.a.)", color=self.COLORS["text"], fontsize=9)
        self.ax_int.tick_params(colors=self.COLORS["text"], labelsize=8)
        for spine in self.ax_int.spines.values():
            spine.set_edgecolor(self.COLORS["accent"])
        self.line_int, = self.ax_int.plot([], [], color=self.COLORS["highlight"], lw=1.5)
        self.fig_int.tight_layout()

        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        self.canvas_int = FigureCanvasTkAgg(self.fig_int, master=parent)
        self.canvas_int.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=4)

        # Métricas de oscilaciones
        stats_frame = tk.Frame(parent, bg=self.COLORS["accent"])
        stats_frame.pack(fill="x", padx=8, pady=(0, 8))

        for i, (lbl, attr) in enumerate([
            ("Período (s):", "period_label"),
            ("Amplitud:",    "amp_label"),
            ("Frames:",      "frames_label"),
        ]):
            tk.Label(stats_frame, text=lbl, font=("Courier", 9),
                     bg=self.COLORS["accent"], fg=self.COLORS["text"]).grid(row=i, column=0, sticky="w", padx=6, pady=2)
            lw = tk.Label(stats_frame, text="—", font=("Courier", 9, "bold"),
                          bg=self.COLORS["accent"], fg=self.COLORS["success"])
            lw.grid(row=i, column=1, sticky="e", padx=6)
            setattr(self, attr, lw)

    def _build_control_panel(self, parent):
        tk.Label(
            parent, text="Control",
            font=("Courier", 11, "bold"),
            bg=self.COLORS["panel"], fg=self.COLORS["text"],
        ).pack(pady=(8, 4))

        # Botones
        btn_cfg = {"font": ("Courier", 10, "bold"), "bd": 0, "width": 22, "pady": 6, "cursor": "hand2"}

        self.btn_start = tk.Button(
            parent, text="▶  Iniciar captura",
            bg=self.COLORS["success"], fg="black",
            command=self._start_capture, **btn_cfg
        )
        self.btn_start.pack(padx=12, pady=4)

        self.btn_pause = tk.Button(
            parent, text="⏸  Pausar",
            bg=self.COLORS["warning"], fg="black",
            command=self._toggle_pause, state="disabled", **btn_cfg
        )
        self.btn_pause.pack(padx=12, pady=4)

        self.btn_stop = tk.Button(
            parent, text="⏹  Detener",
            bg=self.COLORS["danger"], fg="white",
            command=self._stop_capture, state="disabled", **btn_cfg
        )
        self.btn_stop.pack(padx=12, pady=4)

        ttk.Separator(parent, orient="horizontal").pack(fill="x", padx=12, pady=8)

        self.btn_load_model = tk.Button(
            parent, text="📂  Cargar modelo (.keras)",
            bg=self.COLORS["accent"], fg=self.COLORS["text"],
            command=self._load_model, **btn_cfg
        )
        self.btn_load_model.pack(padx=12, pady=4)

        self.btn_load_video = tk.Button(
            parent, text="🎥  Abrir video de prueba",
            bg=self.COLORS["accent"], fg=self.COLORS["text"],
            command=self._load_video_file, **btn_cfg
        )
        self.btn_load_video.pack(padx=12, pady=4)

        self.btn_save_log = tk.Button(
            parent, text="💾  Guardar log I(t)",
            bg=self.COLORS["accent"], fg=self.COLORS["text"],
            command=self._save_log, **btn_cfg
        )
        self.btn_save_log.pack(padx=12, pady=4)

        ttk.Separator(parent, orient="horizontal").pack(fill="x", padx=12, pady=8)

        # Estado del modelo
        tk.Label(parent, text="Modelo:", font=("Courier", 9),
                 bg=self.COLORS["panel"], fg=self.COLORS["text"]).pack(anchor="w", padx=12)
        self.model_status = tk.Label(
            parent, text="Sin cargar", font=("Courier", 9),
            bg=self.COLORS["panel"], fg=self.COLORS["danger"], wraplength=220
        )
        self.model_status.pack(anchor="w", padx=12)

        # Log de texto
        ttk.Separator(parent, orient="horizontal").pack(fill="x", padx=12, pady=8)
        tk.Label(parent, text="Log:", font=("Courier", 9),
                 bg=self.COLORS["panel"], fg=self.COLORS["text"]).pack(anchor="w", padx=12)
        self.log_text = tk.Text(
            parent, height=10, width=30, font=("Courier", 8),
            bg=self.COLORS["bg"], fg=self.COLORS["text"], bd=0
        )
        self.log_text.pack(padx=12, pady=4, fill="both", expand=True)

        # Actualizar estado inicial del modelo
        if self.model is not None:
            self.model_status.config(text="Cargado ✓", fg=self.COLORS["success"])

    # !── Lógica de captura ─────────────────────────────────────────────────

    def _start_capture(self):
        if self.running:
            return
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            messagebox.showerror("Error", f"No se pudo abrir la fuente: {self.source}")
            return
        self.running = True
        self.paused  = False
        self.t0      = time.time()
        self.frame_count = 0
        self.intensity_buffer.clear()
        self.time_buffer.clear()
        self.btn_start.config(state="disabled")
        self.btn_pause.config(state="normal")
        self.btn_stop.config(state="normal")
        self._log(f"Captura iniciada desde: {self.source}")
        threading.Thread(target=self._capture_loop, daemon=True).start()

    def _capture_loop(self):
        """Loop de captura que corre en hilo separado."""
        while self.running:
            if self.paused:
                time.sleep(0.05)
                continue
            ret, frame = self.cap.read()
            if not ret:
                # Si es video, reiniciar
                if isinstance(self.source, str):
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            self.frame_count += 1
            t_now = time.time() - self.t0

            # Extraer intensidad especular
            intensity = extract_intensity(frame, self.roi)
            self.intensity_buffer.append(intensity)
            self.time_buffer.append(t_now)

            # Inferencia (cada 5 frames para no saturar CPU/GPU)
            if self.model is not None and self.frame_count % 5 == 0:
                pred_class, conf = self._infer(frame)
                self.current_pred = pred_class
                self.current_conf = conf

            # Actualizar UI (en el hilo principal)
            self.after(0, self._update_ui, frame)

            # Controlar FPS
            time.sleep(max(0, 1.0 / CONFIG["realtime_fps"]))

    def _infer(self, frame: np.ndarray):
        """Realiza inferencia sobre un frame."""
        img = cv2.resize(frame, CONFIG["img_size"])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)

        preds = self.model.predict(img, verbose=0)[0]
        idx   = int(np.argmax(preds))
        conf  = float(preds[idx])
        label = CONFIG["classes"][idx] if idx < len(CONFIG["classes"]) else f"Clase_{idx}"
        return label, conf

    def _update_ui(self, frame: np.ndarray):
        """Actualiza todos los elementos visuales de la GUI."""
        # --- Video ---
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_rgb = cv2.resize(frame_rgb, (540, 400))

        # Overlay: rectángulo del ROI especular
        H, W = frame_rgb.shape[:2]
        cx, cy = W // 2, H // 2
        cv2.rectangle(frame_rgb, (cx - 60, cy - 25), (cx + 60, cy + 25),
                      (0, 200, 150), 1)
        cv2.putText(frame_rgb, "ROI especular",
                    (cx - 55, cy - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 150), 1)

        # Overlay: predicción en esquina
        color_hex = self.CLASS_COLORS.get(self.current_pred, "#ffffff")
        color_bgr = tuple(int(color_hex.lstrip("#")[i:i+2], 16) for i in (4, 2, 0))
        cv2.putText(frame_rgb, f"{self.current_pred}  {self.current_conf:.1%}",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_bgr[::-1], 2)

        img_pil = Image.fromarray(frame_rgb)
        img_tk  = ImageTk.PhotoImage(image=img_pil)
        self.video_label.configure(image=img_tk)
        self.video_label.image = img_tk

        # --- Labels de predicción ---
        self.pred_label.config(text=self.current_pred)
        self.conf_label.config(text=f"{self.current_conf:.1%}")

        # --- Curva I(t) ---
        if len(self.time_buffer) > 1:
            ts = list(self.time_buffer)
            ints = list(self.intensity_buffer)
            self.line_int.set_data(ts, ints)
            self.ax_int.set_xlim(max(0, ts[-1] - 30), ts[-1] + 0.5)
            self.ax_int.set_ylim(0, 1.05)
            self.canvas_int.draw_idle()

            # Estadísticas básicas
            amp = max(ints[-50:]) - min(ints[-50:]) if len(ints) >= 50 else 0
            self.amp_label.config(text=f"{amp:.3f}")
            self.frames_label.config(text=str(self.frame_count))

    def _toggle_pause(self):
        self.paused = not self.paused
        self.btn_pause.config(text="▶  Reanudar" if self.paused else "⏸  Pausar")
        self._log("Captura pausada" if self.paused else "Captura reanudada")

    def _stop_capture(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.btn_start.config(state="normal")
        self.btn_pause.config(state="disabled", text="⏸  Pausar")
        self.btn_stop.config(state="disabled")
        self._log("Captura detenida")

    def _load_model(self):
        path = filedialog.askopenfilename(
            title="Seleccionar modelo",
            filetypes=[("Keras model", "*.keras *.h5"), ("Todos", "*.*")]
        )
        if path:
            try:
                self.model = keras.models.load_model(path)
                self.model_status.config(text=f"✓ {Path(path).name}",
                                          fg=self.COLORS["success"])
                self._log(f"Modelo cargado: {path}")
            except Exception as e:
                messagebox.showerror("Error", f"No se pudo cargar el modelo:\n{e}")

    def _load_video_file(self):
        path = filedialog.askopenfilename(
            title="Seleccionar video RHEED",
            filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("Todos", "*.*")]
        )
        if path:
            self.source = path
            self._log(f"Video seleccionado: {path}")

    def _save_log(self):
        if not self.time_buffer:
            messagebox.showinfo("Sin datos", "No hay datos de intensidad para guardar.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")],
            title="Guardar log I(t)"
        )
        if path:
            import csv
            with open(path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["t_s", "intensity"])
                for t, i in zip(self.time_buffer, self.intensity_buffer):
                    writer.writerow([f"{t:.4f}", f"{i:.6f}"])
            self._log(f"Log guardado: {path}")
            messagebox.showinfo("Guardado", f"Log guardado en:\n{path}")

    def _log(self, msg: str):
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_text.insert("end", f"[{ts}] {msg}\n")
        self.log_text.see("end")

    def _on_close(self):
        self._stop_capture()
        self.destroy()


# !──────────────────────────────────────────────────────────────────────────────
# !SECCIÓN 7 — PUNTO DE ENTRADA PRINCIPAL
# !─────────────────────────────────────────────────────────────────────────────

def main():
    """
    ?Pipeline completo:
      1. Descargar/generar dataset
      2. Construir generadores de datos
      3. Construir y entrenar modelo CNN
      4. Evaluar el modelo
      5. Lanzar GUI de tiempo real
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="RHEED-AI — Sistema de identificación de patrones RHEED con IA"
    )
    parser.add_argument("--mode", choices=["train", "gui", "all"],
                        default="all", help="Modo de ejecución")
    parser.add_argument("--model", type=str, default=None,
                        help="Ruta a un modelo .keras ya entrenado")
    parser.add_argument("--source", default=None,
                        help="Fuente de video (ruta a archivo o índice de cámara)")
    args = parser.parse_args()

    model = None

    if args.mode in ("train", "all"):
        # 1. Dataset
        data_dir = download_sample_dataset()

        # 2. Generadores
        train_gen, val_gen = build_data_generators(data_dir)
        n_classes = len(train_gen.class_indices)

        # 3. Modelo
        model = build_model(n_classes)
        model.summary()

        # 4. Entrenamiento
        train_model(model, train_gen, val_gen)

        # 5. Evaluación
        evaluate_model(model, val_gen)

    if args.model:
        print(f"\nCargando modelo desde: {args.model}")
        model = keras.models.load_model(args.model)
        print("Modelo cargado correctamente.")

    if args.mode in ("gui", "all"):
        # Lanzar GUI
        source = args.source
        if source is not None:
            try:
                source = int(source)
            except ValueError:
                pass  # es una ruta a archivo

        print("\nIniciando interfaz gráfica...")
        app = RHEEDApp(model=model, source=source)
        app.mainloop()


if __name__ == "__main__":
    main()

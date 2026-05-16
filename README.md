# RHEED-AI

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![EfficientNet](https://img.shields.io/badge/Backbone-EfficientNetB0-00C896?style=flat-square)
![Val Accuracy](https://img.shields.io/badge/Val%20Accuracy-95%25%20(sint.)-yellow?style=flat-square)
![Top-2 Acc](https://img.shields.io/badge/Top--2%20Accuracy-100%25-brightgreen?style=flat-square)
![Classes](https://img.shields.io/badge/Clases-5-blue?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)
![Status](https://img.shields.io/badge/Estado-En%20desarrollo-orange?style=flat-square)

**Sistema de identificación automática de patrones RHEED mediante visión por computadora y aprendizaje profundo.**

</div>

---

## Contenido

- [Descripción](#descripción)
- [Resultados](#resultados)
- [Arquitectura del modelo](#arquitectura-del-modelo)
- [Instalación](#instalación)
- [Uso](#uso)
- [Dataset](#dataset)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Estado y trabajo futuro](#estado-y-trabajo-futuro)
- [Referencias](#referencias)

---

## Descripción

RHEED-AI clasifica en tiempo real los cinco patrones de difracción de electrones de alta energía en incidencia rasante (RHEED) que caracterizan los modos de crecimiento epitaxial:

| Clase | Modo de crecimiento | Descripción física |
|---|---|---|
| `streaky` | Frank-van der Merwe (2D) | Franjas de Laue verticales nítidas |
| `spotty` | Volmer-Weber (3D) | Manchas en posiciones de red recíproca |
| `modulated_streaks` | Stranski-Krastanov | Franjas con modulación de intensidad |
| `anomalous_spots` | No epitaxial / policristalino | Manchas en posiciones irregulares |
| `diffuse` | Superficie amorfa | Fondo difuso sin estructura periódica |

Además del clasificador, el sistema extrae la curva de intensidad especular **I(t)** en tiempo real, cuyas oscilaciones indican directamente la tasa de deposición monocapa a monocapa.

---

## Resultados

> ⚠️ **Nota importante:** las métricas a continuación corresponden a la evaluación sobre el **conjunto de validación sintético** generado por el propio código. Los resultados sobre imágenes reales de laboratorio pueden diferir significativamente dependiendo de la calidad óptica, calibración de cámara y condiciones de pantalla de fósforo. La validación con datos experimentales está en curso.

Evaluación sobre 60 imágenes sintéticas de validación (15 % del dataset, no utilizadas durante el entrenamiento):

```
                   precision    recall  f1-score   support

  anomalous_spots       1.00      0.75      0.86        12
          diffuse       1.00      1.00      1.00        12
modulated_streaks       1.00      1.00      1.00        12
           spotty       0.80      1.00      0.89        12
          streaky       1.00      1.00      1.00        12

         accuracy                           0.95        60
        macro avg       0.96      0.95      0.95        60
     weighted avg       0.96      0.95      0.95        60
```

**Top-2 accuracy: 100 %** — el modelo siempre incluye la clase correcta entre sus dos predicciones más probables.

### Matriz de confusión

![Matriz de confusión](logs/confusion_matrix.png)

Las únicas confusiones ocurren entre `anomalous_spots` y `spotty`, lo que es físicamente esperable: ambos patrones implican crecimiento 3D con puntos de difracción y sus diferencias son sutiles incluso para operadores experimentados.

---

## Arquitectura del modelo

```
Input(224×224×3)
  → Rescaling(×255)              # normalización inversa requerida por EfficientNet
  → EfficientNetB0 (congelada)   # 4 049 571 parámetros — extractor de features
  → GlobalAveragePooling2D
  → BatchNormalization
  → Dense(256, ReLU) → Dropout(0.4)
  → Dense(128, ReLU) → Dropout(0.3)
  → Dense(5, Softmax)            # clasificación final

Total params: 4 416 168  (16.85 MB)
Trainable (fase 1): 364 037  (1.39 MB)
```

### Estrategia de entrenamiento

**Fase 1 — head training** (épocas 1–20):
la base EfficientNetB0 se mantiene congelada. Solo se entrenan las capas densas.
LR = 1×10⁻⁴. EarlyStopping (patience = 10).

**Fase 2 — fine-tuning** (épocas 21–50):
se descongelan las últimas 30 capas del backbone.
LR = 1×10⁻⁵. ReduceLROnPlateau (factor = 0.5, patience = 4).

La decisión de descongelar únicamente las últimas 30 capas responde al tamaño reducido del dataset actual (400 imágenes): las capas tempranas detectan bordes y texturas genéricas que no vale la pena modificar con tan pocos datos.

---

## Instalación

### Requisitos del sistema

- Python 3.10 o 3.11
- Windows 10/11, Linux o macOS
- CPU con soporte SSE4 (para TensorFlow). GPU opcional (ver nota).

> **Nota GPU:** TensorFlow ≥ 2.11 no soporta GPU nativa en Windows. Para usar CUDA en Windows es necesario WSL2 o el plugin `tensorflow-directml`.

### Instalación de dependencias

```bash
git clone https://github.com/Brianmartinezsebas/RHEED-AI.git
cd RHEED-AI
pip install -r requirements.txt
```

---

## Uso

### Pipeline completo (recomendado)

Entrena el modelo con los datos disponibles en `data/rheed_dataset/` y lanza la GUI:

```bash
python rheed_ai_system.py --mode all
```

### Solo entrenamiento

```bash
python rheed_ai_system.py --mode train
```

### Solo GUI con modelo preentrenado

```bash
python rheed_ai_system.py --mode gui --model models/rheed_model_best.keras
```

### GUI con video de prueba en lugar de cámara

```bash
python rheed_ai_system.py --mode gui \
  --model models/rheed_model_best.keras \
  --source ruta/al/video.mp4
```

### Argumentos disponibles

| Argumento | Valores | Por defecto | Descripción |
|---|---|---|---|
| `--mode` | `train`, `gui`, `all` | `all` | Modo de ejecución |
| `--model` | ruta `.keras` | `None` | Modelo preentrenado a cargar |
| `--source` | ruta de archivo o índice int | `None` | Fuente de video para la GUI |

---

## Dataset

El proyecto admite dos modos de operación:

**Con datos reales:** colocar las imágenes en `data/rheed_dataset/<clase>/` antes de ejecutar. El script no sobreescribe imágenes existentes. Este es el modo de uso previsto para experimentos reales.

**Sin datos reales:** el generador sintético produce imágenes físicamente motivadas (franjas de Laue, spots gaussianos, modulaciones senoidales, ruido de readout CCD) para cada clase. Mínimo 80 imágenes por clase. Útil para verificar que el pipeline funciona correctamente antes de incorporar datos experimentales.

Fuentes de datos reales con las que se puede trabajar previa solicitud o acceso académico:

- [Grupo Assaf — U. Notre Dame](https://badihassaf.wordpress.com) · AIP Advances 16, 035317 (2026)
- [FINCH Lab (Comes) — U. Delaware](https://comes.mse.udel.edu) · Phys. Rev. Materials 4, 083807 (2020)
- [NIST Materials Data Repository](https://data.nist.gov) · Phys. Rev. Materials 6, 063805 (2022)
- [LAAS-CNRS Toulouse (Wiecha group)](https://www.laas.fr) · arXiv:2210.03430

---

## Estructura del proyecto

```
RHEED-AI/
├── rheed_ai_system.py      # sistema completo (datos, modelo, GUI)
├── requirements.txt
├── README.md
├── data/
│   └── rheed_dataset/
│       ├── streaky/
│       ├── spotty/
│       ├── modulated_streaks/
│       ├── anomalous_spots/
│       └── diffuse/
├── models/
│   └── rheed_model_best.keras
└── logs/
    ├── confusion_matrix.png
    └── training_log.csv
```

---

## Estado y trabajo futuro

El proyecto está en desarrollo activo. Las métricas actuales corresponden a la fase de validación con datos sintéticos; la siguiente etapa es la validación con imágenes experimentales reales del laboratorio.

Mejoras planificadas:

- [ ] Validación con dataset experimental real (imágenes de pantalla de fósforo)
- [ ] Análisis de frecuencia de oscilaciones I(t) para estimación de tasa de crecimiento
- [ ] Soporte para exportación ONNX (inferencia sin TensorFlow)
- [ ] Ampliación del generador sintético con variaciones de geometría de cámara

---

## Referencias

1. Muetzel et al. (2026). *RHEED pattern classification by a convolutional neural network for the growth of chalcogenide thin films and nanostructures.* AIP Advances 16, 035317. [arXiv:2602.18243](https://arxiv.org/abs/2602.18243)
2. Provence & Comes (2020). *Machine learning analysis of perovskite oxides grown by molecular beam epitaxy.* Phys. Rev. Materials 4, 083807. [arXiv:2004.00080](https://arxiv.org/abs/2004.00080)
3. Tan & Le (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML 2019.
4. Khaireh-Walieh et al. (2022). *Monitoring MBE substrate deoxidation via RHEED image-sequence analysis by deep learning.* LAAS-CNRS. [arXiv:2210.03430](https://arxiv.org/abs/2210.03430)

---

## Licencia

MIT — libre para uso académico y comercial con atribución.

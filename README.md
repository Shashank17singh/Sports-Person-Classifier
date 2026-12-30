<div align="center">

# Sports Person Classifier - Wavelet & SVM Face Recognition

**A computer vision web app identifying sports celebrities from portraits using OpenCV Haar Cascades, 2D PyWavelets, SVM, and Flask**

![OpenCV](https://img.shields.io/badge/OpenCV-Haar%20Cascades-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-SVM%20Model-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-REST%20API-000000?style=for-the-badge&logo=flask&logoColor=white)
![Vercel](https://img.shields.io/badge/Vercel-Web%20App-000000?style=for-the-badge&logo=vercel&logoColor=white)

</div>

---

![Sports Person Classifier System Architecture](Sports-Person-Classifier.jpg)

> **Live Deployments:**
> * **Interactive Web Application:** [sports-person-classifier-xi.vercel.app](https://sports-person-classifier-xi.vercel.app/)

---

## Verified scope and validation

- **Functional / data scope:** The shipped [class dictionary](server/artifacts/class_dictionary.json) contains **5 athlete classes**. Haar face/eye detection and wavelet features are used by the prediction pipeline.
- **Automated validation:** 3 pytest tests passed ([GitHub Actions run, 2026-12-18](https://github.com/Shashank17singh/Sports-Person-Classifier/actions/runs/50376174338), commit `33f3e75`). No measured statement or branch coverage percentage was verified.
- **Measurement limits:** The original image corpus is not checked in; its size and a held-out classifier accuracy could not be verified from the repository. The tests validate feature processing, not recognition accuracy.

## Overview

Sports Person Classifier is a computer vision application that recognizes athletic celebrities from uploaded portrait images. The system combines classical Haar Cascade detectors with 2D Wavelet Transformations (PyWavelets) to isolate high-frequency facial edge structures alongside raw pixel intensity distributions. An optimized Support Vector Machine (SVM) classifier analyzes the fused feature representation to predict celebrity identity through a lightweight Flask REST backend.

---

## Architecture Overview

```mermaid
graph TD
    subgraph "Data Preprocessing"
    A[Raw Image] -->|OpenCV Haar Cascade| B{Face Detection}
    B -->|Face Found| C{Eye Detection}
    C -->|2 Eyes Found| D(Crop Face Image)
    end

    subgraph "Feature Extraction"
    D --> E(Wavelet Transform PyWavelets)
    E --> F[High-Frequency Edges]
    D --> G[Raw Pixel Color Data]
    F --> H(Vertical Stacking)
    G --> H
    H --> I[Combined Feature Vector]
    end

    subgraph "Classification & API"
    I --> J{Trained SVM Model}
    J -->|Prediction| K[Celebrity ID]
    K --> L[Flask JSON Response]
    end

    classDef io fill:#f9f0ff,stroke:#8a2be2,stroke-width:2px,color:#000;
    classDef core fill:#e1f5fe,stroke:#0288d1,stroke-width:2px,color:#000;
    classDef logic fill:#e8f5e9,stroke:#388e3c,stroke-width:2px,color:#000;

    class A,L io;
    class B,C,D,E,H core;
    class F,G,I,J,K logic;
```

Images lacking two unobstructed, detected eyes are automatically discarded during preprocessing to prevent noisy crops from degrading classification accuracy.

---

## Features

| Feature | Description |
| ------- | ----------- |
| **Face & Eye Cascades** | Multi-stage OpenCV Haar Cascade detection isolating centered, high-confidence facial crops |
| **Wavelet Feature Engineering** | 2D discrete wavelet transform (`db1`) extracting structural high-frequency frequency components |
| **Composite Feature Stacking** | Vertically stacks scaled raw color channels with edge-enhanced wavelet representations |
| **Hyperparameter Tuning** | Grid search cross-validation across SVM, Logistic Regression, and Random Forest estimators |
| **Lightweight REST API** | Python Flask microservice serving predictions over JSON endpoints |
| **Drag-and-Drop Web UI** | Clean browser interface for photo uploads and visual prediction verification |

---

## Technology Stack

| Component | Technology |
| --------- | ---------- |
| Computer Vision | OpenCV (Haar Cascades) |
| Feature Extraction | PyWavelets (`pywt`), NumPy |
| Machine Learning | Scikit-Learn (SVM, LogisticRegression, GridSearchCV) |
| Backend & Serving | Python 3.10+, Flask, Joblib |
| Frontend | HTML5, CSS3, JavaScript |
| Testing & Linting | pytest, ruff |

---

## Project Structure

```
Sports-Person-Classifier/
├── model/                                  # Model exploration and training workflows
│   ├── dataset/                            # Raw celebrity image corpora
│   ├── cropped/                            # Cropped dual-eye facial images
│   └── sports_celebrity_classification.ipynb# Preprocessing and model training notebook
├── server/                                 # Flask REST backend and web interface
│   ├── artifacts/                          # Serialized SVM pipeline and class mappings
│   ├── opencv/haarcascades/                # Haar Cascade XML models for face & eye tracking
│   ├── static/                             # Frontend styles, client JS, and assets
│   ├── templates/index.html                # Image upload and prediction UI
│   ├── util.py                             # Image decoding, wavelet extraction, and inference
│   ├── wavelet.py                          # 2D Wavelet transformation module
│   └── server.py                           # Flask service entrypoint
├── tests/
│   ├── conftest.py
│   └── test_wavelet.py                     # Wavelet transformation unit tests
├── requirements.txt                        # Python dependencies
└── README.md
```

---

## Setup and Installation

### Prerequisites

- Python 3.10+
- pip package manager

### 1. Clone the repository

```bash
git clone https://github.com/Shashank17singh/Sports-Person-Classifier.git
cd Sports-Person-Classifier
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Start the Flask server

```bash
cd server
python server.py
```

The server loads serialized model artifacts and listens locally on `http://localhost:5000`.

### 4. Access the web interface

Open `http://localhost:5000` in your browser and upload an image to run classification.

---

## Running the Tests

Execute automated tests with pytest:

```bash
pytest tests/
```

Run static code analysis and linting:

```bash
ruff check .
```

---

## Deployment

The application configuration includes a `vercel.json` specification for serverless deployment:

Live production deployment: [sports-person-classifier-xi.vercel.app](https://sports-person-classifier-xi.vercel.app/)

---

## Operational Considerations & Limitations

- **Facial Alignment Constraints**: Image classification requires unobstructed frontal or semi-frontal portraits to ensure eye cascade detection and wavelet decomposition accuracy.
- **Classification Class Boundaries**: The supervised SVM model is trained on specific celebrity athlete classes; out-of-distribution faces are rejected by confidence score thresholds.

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

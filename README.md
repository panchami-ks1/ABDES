# ABDES — Automate Block Diagram Evaluation System

A Python computer vision and machine learning pipeline that automatically evaluates block diagrams from scanned/digital answer sheets against reference diagrams by combining **OpenCV contour analysis**, **Tesseract OCR**, a **from-scratch K-Means spatial clustering & classification engine**, and **geometric arrow detection**.

---

## Overview

Grading hand-drawn or digital block diagrams automatically requires verifying three things: **where** blocks are positioned, **what text** is inside each block, and **how** blocks are connected by arrows. ABDES splits this problem into a multi-stage vision and clustering pipeline:

1. **Block Detection & OCR (`CommonMethods.py`):** Detects rectangular block contours via adaptive thresholding and Douglas-Peucker polygon approximation (`approxPolyDP`), extracts block text with Tesseract OCR, and computes spatial centroids via image moments.
2. **Spatial Model Training (`Training.py`, `Kmeans.py`):** Clusters block centroids across reference diagrams using a pure-Python **K-Means clustering** implementation (no `scikit-learn`) and serializes the learned clusters to `data/trained_data.pkl` via `dill`.
3. **Answer Evaluation & Scoring (`Evaluation.py`, `KmeansClassification.py`):** Maps each detected block in a student diagram to its nearest trained cluster centroid (rejecting spatial outliers `> 50 px`), compares OCR labels across equal/fewer/excess block-count regimes, and computes a percentage score.
4. **Block Masking & Arrow Detection (`ArrowDetection.py`):** Masks detected blocks out of the diagram (`images/detected/Cut_*.jpg`) so only connecting arrows remain, then classifies contours by area into **arrow heads** (`10 < area < 90`) and **shafts** (`area >= 90`) and pairs each head with its nearest shaft extreme point to reconstruct directed `ArrowObject(head, tail, line)` annotations.

---

## Pipeline Architecture

```mermaid
flowchart TD
    Input["Diagram Image (images/diagrams/*.jpg)"] --> Preprocess["Grayscale + Adaptive Threshold + findContours"]
    Preprocess --> Quad["4-Vertex Polygon Filter (approxPolyDP)"]
    Quad --> OCR["ROI Crop + Tesseract OCR"]
    OCR --> PhaseSplit{"Phase"}

    PhaseSplit -->|"Training"| KMeans["Custom K-Means Clustering (Kmeans.py)"]
    KMeans --> Model[("data/trained_data.pkl (dill)")]

    PhaseSplit -->|"Evaluation"| Classify["Nearest-Centroid Classifier (50px threshold)"]
    Model --> Classify
    Classify --> Score["Cardinality & Text Matching -> % Score"]

    Quad --> Mask["Iterative Blur Masking -> Cut_*.jpg"]
    Mask --> Arrows["Arrow Head / Shaft / Tail Detection (ArrowDetection.py)"]
```

---

## Tech Stack & Dependencies

| Component | Technology |
| :--- | :--- |
| **Language** | Python 3 *(with legacy vendored `pytesser` OCR wrapper)* |
| **Computer Vision** | OpenCV (`opencv-python`, 2-value `findContours` API — OpenCV 4.x), Pillow (`PIL`), NumPy |
| **OCR Engine** | Tesseract OCR (invoked via vendored `pytesser.py`) |
| **Clustering & Serialization** | Custom from-scratch K-Means (`Kmeans.py`), `dill`, `matplotlib` |

---

## Project Structure

```text
ABDES/
├── main.py                      # Entry point: runs training + diagram evaluation
├── Training.py                  # Phase 1: block extraction, K-Means training, dill serialization
├── Evaluation.py                # Phase 2: loads trained_data.pkl, classifies blocks, scores answer
├── ArrowDetection.py            # Phase 3: block-masked arrow head/shaft/tail reconstruction
├── CommonMethods.py             # OpenCV preprocessing, quad detection, OCR, blur masking, distance
├── CustomClasses.py             # Domain models (ImageObject, ContourObject, Cluster, ArrowObject, etc.)
├── Kmeans.py                    # Pure-Python Euclidean K-Means clustering implementation
├── KmeansClassification.py      # Thresholded nearest-centroid classifier (>50px outlier rejection)
├── ConsoleOutMethods.py         # Formatted console output helpers
├── pytesser.py / util.py / errors.py  # Legacy vendored Tesseract CLI wrapper
├── data/
│   └── trained_data.pkl         # Serialized TrainedData model
├── images/
│   ├── diagrams/                # Sample input block diagrams (diag1..diag5, proj_diag1..3)
│   ├── detected/                # Masked (Cut_*), arrow (Arrows_*), and annotated outputs
│   └── temp/                    # Intermediate ROI crops from OCR runs
└── text detection_cases / textdetection_testconditions  # Edge-case evaluation design notes
```

---

## Setup & Usage

> **Legacy Project Caveat:** ABDES was originally built as an academic computer vision project on Windows using the vendored 2007 `pytesser` wrapper. Two quick adjustments are required to run it on modern macOS/Linux Python 3 environments:

1. **Install Tesseract OCR** on your system:
   - macOS: `brew install tesseract`
   - Ubuntu/Debian: `sudo apt-get install tesseract-ocr`
2. **Update the Tesseract binary path & Python 3 helper:**
   - In `pytesser.py` (line 13), change `tesseract_exe_name` from `'C:\Program Files\Tesseract-OCR\tesseract'` to `'tesseract'`.
   - In `errors.py` (line 10), change `file(logfile)` to `open(logfile)`.
3. **Install Python dependencies (Python 3 + OpenCV 4.x):**
   ```bash
   pip install opencv-python pillow numpy matplotlib dill
   ```
4. **Run from the repository root** (relative paths expect `images/diagrams/` and `data/`):
   ```bash
   python main.py
   ```
   - `main.py` trains on `["diag1.jpg"]` and evaluates `"diag1.jpg"`.
   - To run arrow detection, uncomment `arrowEvaluation(image_name_for_evaluation)` in `main.py` (opens interactive OpenCV preview windows).

---

## Modernization & Fullstack Roadmap

- **Replace Legacy OCR Wrapper:** Swap vendored `pytesser.py` for `pytesseract`, EasyOCR, or a Vision LLM / multimodal model for stronger handwriting and layout resilience.
- **Fix Edge-Case Bugs:** Use `abs()` in `CommonMethods.py`'s contour deduplication check, clamp minimum scores to `0%`, deduplicate `getDistance()`, and parameterize inputs via CLI arguments.
- **Clean Repo Hygiene:** Add `.gitignore` and `requirements.txt`, and exclude generated `images/temp/`, `images/detected/`, and binary `.pkl` files from version control.
- **AI Fullstack Evolution:** Wrap the grading pipeline behind a FastAPI backend and React upload UI that visualizes detected blocks, arrows, and rubric feedback in real time.

# Digit Recognition

An image-processing and machine-learning project that classifies handwritten digits (0–9). It preprocesses the images with OpenCV, then trains a small neural network with TensorFlow.

## How it works

1. **Data:** scikit-learn's `load_digits()` dataset of 8×8 grayscale handwritten digits.
2. **Preprocessing (OpenCV)**
   - Resize to 8×8
   - Binary thresholding
   - Contour detection and **centroid** calculation from image moments
3. **Visualisation:** digit frequency counts and side-by-side original and processed samples (Matplotlib).
4. **Classification:** a Keras model (`Flatten` → `Dense(128, relu)` → `Dense(10)`), trained with Adam and sparse categorical cross-entropy, then evaluated on a held-out 20% split.

## Project layout

```
mid/
  src/
    imp1.0.py … imp1.7-stable.py   # iterations of the preprocessing pipeline
    imp1.8-Final.py                # final version
    demo.py
  docs/                            # assignment requirements and a line-by-line explanation
```

## Run

```bash
pip install scikit-learn opencv-python matplotlib numpy pandas tensorflow
python "mid/src/imp1.8-Final.py"
```

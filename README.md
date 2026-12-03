# Overview

This project presents a real-time Indian Sign Language (ISL) recognition and translation system that bridges the communication gap between hearing- and speech-impaired individuals and the general public.

The system uses MediaPipe-based hand landmark detection and deep learning (MLP classifiers) to recognize ISL gestures at both character and word levels. It then performs grammar correction, multilingual translation, and speech synthesis to deliver accurate and accessible communication outputs.

This work provides a lightweight, affordable, and practical assistive technology suitable for use in education, healthcare, and public services.

# Key Features

* Real-time gesture recognition using MediaPipe (21 hand landmarks)
* Dual neural architecture:
  MLP for character-level gestures (A–Z and 1–9)
  MLP for word-level gestures (common ISL words)
* Transformer-based grammar correction (T5 model)
* Multilingual translation using Deep Translator API
* Text-to-speech conversion via gTTS for audio output
* Interactive GUI built with OpenCV for live predictions
* Optimized for low computational cost — no GPU required

# System Architecture

# 1. Dataset Collection
Three datasets were used to train and evaluate the models:
* Indian Sign Language (ISL) Dataset – Character-level gestures (A–Z, 1–9)
* ISL-CSLTR Corpus – Word-level ISL dataset for continuous translation
* Custom ISL Gesture Gallery – Additional gestures for diversity

# 2. Preprocessing

* Standard frame resizing and normalization
* Landmark coordinates normalized relative to wrist position
* Scaling ensures robustness to camera angle and hand placement

# 3. Hand Landmark Extraction

* MediaPipe Hands used to extract 21 landmarks per hand
* Extracted 63-dimensional (single hand) and 128-dimensional (dual hand) feature vectors

# 4. Feature Storage

* Extracted features stored in structured .npy format for efficient model training

# 5. Model Training

* Character-level model: MLP with 63 input features
* Word-level model: MLP with 128 input features
* Early stopping applied to prevent overfitting

# 6. Real-Time Recognition

* Live webcam frames processed in real-time
* Predictions displayed dynamically through an OpenCV-based GUI

# 7. Grammar Correction

* Output sentences refined using a T5 transformer for grammatical accuracy

# 8. Translation and Speech
* Translated text generated through Deep Translator API
* Converted to speech using gTTS (Google Text-to-Speech)

# Performance
* Character-Level
Accuracy  :99.74%
Precision :99.74%	
Recall    :99.74%	
F1-Score  : 99.74%
* Word-Level
Accuracy  :80.96%
Precision :82.74%
Recall    :80.96%
F1-Score  :80.88%
* Robustness: Performs effectively under varied lighting and backgrounds
* Computation: Efficient CPU-only inference





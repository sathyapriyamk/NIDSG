

# Smart Grid Intrusion Detection System

## Overview

This project focuses on detecting cyberattacks in Smart Grid systems using machine learning and deep learning techniques. It explores multiple classification algorithms and a fused detection approach to identify different types of network intrusions.

## Technologies Used

- Python
- Machine Learning
- Deep Learning
- Data Analysis
- Scikit-learn
- TensorFlow / Keras
- CatBoost
- Flask

## Project Structure

### Individual Model Training Scripts

- `adatrain.py` – AdaBoost model training
- `cattrain.py` – CatBoost model training
- `knn train.py` – K-Nearest Neighbors (KNN) model training
- `rnn train.py` – Recurrent Neural Network (RNN) model training

### Fused Detection System

Located in `fused/Fused/Fused/`:

- `fuesd_2.py` – Training script for the fused detection model
- `app.py` – Flask-based web application for intrusion prediction
- `testing2.py` – Testing and prediction script
- `genai.py` – GPT-2-based attack remedy text generation
- `templates/` – HTML templates for the web interface

## Dataset

This repository includes the datasets used in the project:

- `data.csv` – Smaller dataset used for demonstration and model development.
- `datacopy.csv` – Larger dataset containing additional records.
- `test.csv` – Dataset used for testing and prediction.

Some datasets are also present in the `fused/Fused/Fused/` directory because the scripts use files from their respective locations.

## Trained Models

Trained model files are excluded from this repository. The fused Flask application requires the trained `fused_model.pkl` file to run.

## Author

**Sathya Priya**




# DoS Attack Detection System

## Overview

The DoS Attack Detection System is a Machine Learning based Intrusion Detection System developed using the NSL-KDD dataset. The system analyzes network traffic features and predicts whether the traffic is normal or represents a Denial of Service (DoS) attack.

The project uses Random Forest and Logistic Regression algorithms for attack detection and compares their performance using Accuracy, F1 Score, ROC Curve, and Confusion Matrix.

## Features

- Real-time DoS attack prediction
- Random Forest Classification
- Logistic Regression Classification
- Attack Probability Calculation
- Threat Level Classification
  - Low
  - Medium
  - High
- Accuracy Score
- F1 Score
- ROC-AUC Score
- Confusion Matrix Visualization
- ROC Curve Visualization
- Feature Importance Analysis
- Classification Report
- Network Traffic Analytics Dashboard
- Streamlit Web Interface

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib

## Dataset

Dataset Used:

NSL-KDD Dataset

The dataset contains normal and attack network traffic records used for training and evaluating intrusion detection models.

## Features Used

1. duration
2. src_bytes
3. dst_bytes
4. count
5. srv_count
6. same_srv_rate
7. serror_rate
8. srv_serror_rate
9. rerror_rate
10. srv_rerror_rate
11. dst_host_count
12. dst_host_srv_count
13. dst_host_same_srv_rate
14. dst_host_serror_rate

## Algorithms Used

### Random Forest

Random Forest is an ensemble learning algorithm that creates multiple decision trees and combines their predictions to improve accuracy and reduce overfitting.

### Logistic Regression

Logistic Regression is a supervised classification algorithm that predicts the probability of a network connection being normal or an attack.

## Performance Metrics

The system evaluates models using:

- Accuracy Score
- F1 Score
- ROC-AUC Score
- Confusion Matrix
- Classification Report

## Project Structure

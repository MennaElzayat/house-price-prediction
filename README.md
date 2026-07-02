# House Price Prediction

[![MIT License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python Version](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://python.org)
[![Category](https://img.shields.io/badge/Category-Regression%20/%20Machine%20Learning-brightgreen.svg)]()

This repository contains the complete implementation and artifacts for the **House Price Prediction** project. 

## 📖 Overview
A regression model developed on Ames Housing dataset leveraging advanced feature engineering, target transformation, and ensemble regression models (Ridge, Lasso, Gradient Boosting).

---

## 🔍 Problem Statement & Objectives
* **Problem Statement:** Real estate transactions are highly complex. Buyers and sellers need accurate market valuations to avoid financial losses.
* **Objective:** Build a robust regression pipeline to predict housing prices, optimizing for Root Mean Squared Error (RMSE).

---

## 🛠 Tech Stack & Methodology
* **Dataset Used:** Ames Housing Dataset (Kaggle).
* **Primary Technologies:** Python, Pandas, NumPy, Scikit-learn, Seaborn, Matplotlib.
* **Key Methods:** Log-transform target variable, impute missing values (K-Nearest Neighbors), ordinal encoding, feature combinations, L1/L2 regularization (Lasso/Ridge), stacking regressor.

---

## 📈 Results Summary
Achieved a test RMSE of 0.114 on log sale prices. Outperformed baseline linear regression models by 23% using Stacking Regression.

---

## 📂 Repository Structure
```text
house-price-prediction/
├── data/                  # Raw and preprocessed dataset folders (gitignored)
├── docs/                  # Project documentations and specifications
├── images/                # Visualization charts, dashboards, and schematics
├── models/                # Trained serialization model files (.pkl, .h5, etc.)
├── notebooks/             # Step-by-step Jupyter development notebooks
│   └── house-price-prediction_development.ipynb
├── src/                   # Production-ready Python source code scripts
│   └── src/train.py
├── .gitignore             # Standard Python ignore file
├── LICENSE                # MIT Open-source license
├── README.md              # Detailed repository handbook
└── requirements.txt       # Environment dependencies list
```

---

## 🚀 Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com/mennaelzayat/house-price-prediction.git
   cd house-price-prediction
   ```

2. **Set up virtual environment & install requirements:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Run the model training or dashboard:**
   ```bash
   python src/train.py
   ```

---

## 🎓 Author & Contact
* **Name:** Menna Elzayat
* **Graduation:** June 2026 (IT Graduate, Tanta University)
* **LinkedIn:** [menna-elzayat](https://linkedin.com/in/menna-elzayat-686916272)
* **GitHub:** [mennaelzayat](https://github.com/mennaelzayat)

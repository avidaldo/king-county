# House Sales in King County - End-to-End Regression Project

This repository contains a complete end-to-end Machine Learning project for predicting house prices in King County, USA. Dealing with real-world data often requires handling messiness, potential data leakage, and careful validation strategies. This project demonstrates these challenges and their solutions.

## Project Overview

**Goal:** Predict the price of a house based on features like square footage, number of bedrooms, location, etc.
**Type:** Regression.
**Key Learnings:**
- Real-world data cleaning (handling duplicates).
- Preventing **Temporal Data Leakage** in time-dependent datasets.
- Feature Engineering and Preprocessing pipelines.
- Model selection and rigorous evaluation using Train/Validation/Test splits.

## Dataset

The dataset is the famous **King County House Sales** dataset.
- **Source:** Kaggle (downloaded automatically in the notebook).
- **Size:** ~21k observations.
- **Features:** 21 variables (Date, Bedrooms, Bathrooms, Sqft, Floors, Waterfront, View, Condition, Grade, Year Built, etc.).

## Project Workflow

The project is structured into sequential notebooks, each focusing on a critical stage of the ML pipeline:

| Notebook | Description | Key Concepts |
|----------|-------------|--------------|
| `01-eda.ipynb` | **Exploratory Data Analysis**. Initial look at the data structure, distributions, and potential issues. | EDA, Data Loading, Visualization. |
| `02-repeated_ids.ipynb` | **Data Cleaning**. Handling duplicate entries for the same house sold multiple times. | Data Cleaning, Duplicates, Consistency. |
| `03-temporal_leakage.ipynb` | **Splitting Strategy**. Why random splitting is dangerous for time-series-like data. Analysis of price trends over time. | **Temporal Split**, Data Leakage, Train/Test Split. |
| `04a-preprocessing-step-by-step.ipynb` | **Feature Engineering (Step-by-Step)**. Detailed walkthrough of each preprocessing step for learning purposes. | Manual Feature Engineering, Data Leakage Prevention, Fit/Transform Paradigm. |
| `04b-preprocessing-pipeline.ipynb` | **Feature Engineering (Production)**. Complete sklearn pipeline for end-to-end inference, with its custom transformers in `preprocessing.py`. | `sklearn.pipeline`, Custom Transformers, Production Deployment. |
| `05-modeling.ipynb` | **Modeling & Evaluation**. Algorithm screening (Ridge, Lasso, RandomForest, XGBoost), multi-candidate hyperparameter tuning, and final evaluation. | Baseline, Linear Models, Ensembles, XGBoost, GridSearchCV, TimeSeriesSplit, Multi-model Tuning. |
| `06-deep-learning.ipynb` | **Deep Learning**. Building and training a neural network with PyTorch and comparing it against the best model from notebook 05. | PyTorch, Target Scaling, Batch Normalization, Dropout, Early Stopping, Train/Eval mode. |


## Requirements

[`requirements.txt`](requirements.txt) lists the libraries, with minimum versions: install them inside an environment with `pip install -r requirements.txt` (or `uv pip install -r requirements.txt`). `xgboost` is only for notebook 05, `torch` only for notebook 06, and `kagglehub` downloads the data.

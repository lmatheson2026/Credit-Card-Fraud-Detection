# Credit Card Fraud Detection: SMOTE vs AGSS

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C.svg)](https://pytorch.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-F7931E.svg)](https://scikit-learn.org/)

This repository explores advanced techniques for handling extreme class imbalance in the standard Kaggle [MLG-ULB Credit Card Fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/code). Specifically, it highlights the mathematical flaws of standard **SMOTE** oversampling in dense PCA spaces and implements **AGSS (Adaptive Generative Synthetic Sampling)** to train a highly precise PyTorch Multi-Layer Perceptron (MLP).

---

## Authors
 * Lucas Matheson - lucas.matheson@maine.edu
 * Nathaniel Serrano - nathaniel.serrano@maine.edu

## The Core Problem: The SMOTE "Noise" Flaw

The Kaggle dataset contains 284,807 transactions, but only 492 are fraudulent (a **0.172% fraud rate**). To train a neural network effectively, we must oversample the minority class. 

The industry standard is **SMOTE** (Synthetic Minority Over-sampling Technique). However, because the dataset's features (V1-V28) are PCA-transformed, legitimate and fraudulent transactions heavily overlap in the spatial manifold. 

**The Flaw:** SMOTE blindly interpolates lines between fraud points. When it does this across overlapping boundaries, it generates "synthetic fraud" data points directly inside dense clusters of *normal* transactions. This synthetic noise completely destroys the neural network's ability to learn a clean decision boundary, leading to massive False Positive rates.

## A Solution: AGSS Pipeline

To solve the overlapping noise problem, we implemented an **Adaptive Generative Synthetic Sampling (AGSS)** pipeline. 

Instead of blindly applying SMOTE, AGSS utilizes spatial density clustering to "clean" the data first:
1. **DBSCAN Clustering:** We run DBSCAN strictly on the minority (Fraud) class.
2. **Noise Isolation:** DBSCAN naturally identifies sparse, overlapping outlier points as "noise" (label `-1`). 
3. **Core Retention:** We drop the noisy outliers and retain only the "Safe Core" fraud points that belong to dense, isolated fraud clusters.
4. **Targeted SMOTE:** We apply SMOTE *only* to the Safe Core points, generating a highly separable synthetic dataset.

### The Core AGSS Function

```python
from sklearn.cluster import DBSCAN
from imblearn.over_sampling import SMOTE
import pandas as pd

def apply_dbscan_smote(X, y, eps=10.0, min_samples=3):
    """
    Isolates dense minority clusters using DBSCAN, removes overlapping noise,
    and safely applies SMOTE only to the clean core points.
    """
    X_minority = X[y == 1]
    X_majority = X[y == 0]
    
    # Run Spatial Clustering
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    clusters = dbscan.fit_predict(X_minority)
    
    # Filter out overlapping noise (-1 labels)
    safe_mask = clusters != -1
    X_minority_safe = X_minority[safe_mask]
    
    # Recombine majority with the SAFE minority points
    X_filtered = pd.concat([X_majority, X_minority_safe])
    y_filtered = pd.Series([0]*len(X_majority) + [1]*len(X_minority_safe))
    
    # Apply SMOTE to the cleaned dataset
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_filtered, y_filtered)
    
    return X_resampled, y_resampled
```

## Tech Stack Overview
* **Deep Learning:** PyTorch (`torch.nn`, `DataLoader`)
* **Machine Learning:** Scikit-Learn (`DBSCAN`, `StandardScaler`, `precision_recall_curve`)
* **Sampling:** Imbalanced-Learn (`SMOTE`)
* **Data Processing:** Pandas, NumPy
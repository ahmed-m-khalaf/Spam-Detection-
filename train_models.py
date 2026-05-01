#!/usr/bin/env python3
"""
train_models.py - Spam Detection - Training Pipeline
=====================================================
Reads the real SMS dataset (sms.tsv), preprocesses text,
trains 5 classifiers, and saves them.
"""

import os
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier

from preprocessor import TextPreprocessor

MODELS_DIR = "models"
DATA_FILE = "sms.tsv"
SEED = 42

# ======================================================================
# 1.  LOAD DATASET
# ======================================================================

def load_data():
    """Load the SMS dataset from tsv file."""
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"Could not find {DATA_FILE} in the project directory.")
        
    # Read TSV: label \t message
    df = pd.read_csv(DATA_FILE, sep='\t', names=['label', 'message'],
                     quoting=3, encoding='utf-8', on_bad_lines='skip')
    
    # Map 'ham' -> 0, 'spam' -> 1
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    
    # Drop any NaNs (rows with unknown labels or empty messages)
    df = df.dropna(subset=['label', 'message'])
    
    # Ensure labels are integers (map returns float if NaN existed)
    labels = df['label'].astype(int).values
    
    return df['message'].values, labels

# ======================================================================
# 2.  MODEL DEFINITIONS
# ======================================================================

MODEL_DEFS = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, C=1.0, solver="lbfgs", random_state=SEED,
    ),
    "Naive Bayes": MultinomialNB(alpha=0.1),
    "Random Forest": RandomForestClassifier(
        n_estimators=50, max_depth=20, random_state=SEED, n_jobs=1,
    ),
    "SVM": LinearSVC(max_iter=1000, C=1.0, random_state=SEED, dual=False),
    "Neural Network": MLPClassifier(
        hidden_layer_sizes=(32,),
        activation="relu",
        max_iter=150,
        random_state=SEED,
        early_stopping=True,
        validation_fraction=0.1,
    ),
}

# ======================================================================
# 3.  PIPELINE
# ======================================================================

def train_and_evaluate():
    sep = "=" * 65
    print(f"\n{sep}")
    print("   Spam Detection - Real-World Training Pipeline")
    print(f"{sep}\n")

    # ---- 1. Data -----------------------------------------------------
    print("[1/5] Loading sms.tsv ...")
    try:
        messages, labels = load_data()
        print(f"      Total records : {len(messages)}")
        print(f"      Ham/Spam ratio: {np.bincount(labels)[0]}/{np.bincount(labels)[1]}")
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # ---- 2. Preprocessing --------------------------------------------
    print("[2/5] Preprocessing and Vectorizing ...")
    preprocessor = TextPreprocessor(max_features=3000)
    X = preprocessor.fit_transform(messages)
    y = np.array(labels)
    print(f"      TF-IDF shape  : {X.shape}")

    # ---- 3. Split ----------------------------------------------------
    print("[3/5] Splitting 80/20 ...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )

    # ---- 4. Training -------------------------------------------------
    print("[4/5] Training 5 algorithms ...\n")
    results = []
    
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    for name, model in MODEL_DEFS.items():
        print(f"  > Training {name:20} ...", end=" ", flush=True)
        try:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            acc  = accuracy_score(y_test, y_pred)
            f1   = f1_score(y_test, y_pred)
            results.append((name, acc, f1))
            
            # Save individual model immediately
            fname = name.lower().replace(" ", "_") + ".pkl"
            with open(os.path.join(MODELS_DIR, fname), "wb") as fh:
                pickle.dump(model, fh)
                
            print(f"Done (Acc: {acc:.2%}, F1: {f1:.2%})")
        except Exception as e:
            print(f"FAILED: {e}")

    # Summary table
    print(f"\n{'-' * 45}")
    print(f"{'Algorithm':<25} {'Accuracy':>8} {'F1-Score':>8}")
    print(f"{'-' * 45}")
    for name, acc, f1 in results:
        print(f"{name:<25} {acc:>8.2%} {f1:>8.2%}")
    print(f"{'-' * 45}")

    # ---- 5. Save Preprocessor ----------------------------------------
    print(f"\n[5/5] Finalizing ...")
    preprocessor.save(os.path.join(MODELS_DIR, "preprocessor.pkl"))
    print(f"      Preprocessor saved to {MODELS_DIR}/preprocessor.pkl")
    
    print("\n* SUCCESS: All models are ready!")
    print("* Run 'python app.py' to launch the GUI.\n")

if __name__ == "__main__":
    train_and_evaluate()


from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from text_utils import clean_text

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "spam.csv"
MODEL_PATH = BASE_DIR / "spam_model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"


def load_dataset(path: Path) -> pd.DataFrame:
    """Load and normalize the spam/ham dataset."""
    data = pd.read_csv(path, encoding="latin-1")

    if "v1" in data.columns and "v2" in data.columns:
        data = data[["v1", "v2"]].copy()
        data.columns = ["label", "message"]
    elif "label" in data.columns and "message" in data.columns:
        data = data[["label", "message"]].copy()
    else:
        raise ValueError(
            "Dataset must contain 'v1' and 'v2' OR 'label' and 'message' columns."
        )

    data = data.dropna()
    data["label"] = (
        data["label"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"ham": 0, "spam": 1})
    )
    data["message"] = data["message"].apply(clean_text)
    data = data.dropna()
    data = data[data["message"].str.len() > 0].copy()
    data["label"] = data["label"].astype(int)
    return data


def main() -> int:
    print("Loading dataset...")
    try:
        data = load_dataset(DATASET_PATH)
    except Exception as exc:
        print(f"Error loading dataset: {exc}", file=sys.stderr)
        return 1

    print(f"Dataset loaded successfully! ({len(data)} valid samples)")

    X_text = data["message"]
    y = data["label"]

    # Split BEFORE vectorizing to prevent train-test data leakage
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print("\nVectorizing text...")
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    print("Vocabulary Size:", len(vectorizer.vocabulary_))
    print("Training Samples:", X_train.shape[0])
    print("Testing Samples:", X_test.shape[0])

    print("\nTraining Naive Bayes...")
    nb_model = MultinomialNB()
    nb_model.fit(X_train, y_train)
    nb_pred = nb_model.predict(X_test)
    nb_accuracy = accuracy_score(y_test, nb_pred)
    nb_f1 = f1_score(y_test, nb_pred)
    print(f"Naive Bayes Accuracy: {nb_accuracy * 100:.2f}% | Spam F1: {nb_f1:.4f}")

    print("\nTraining Logistic Regression...")
    lr_model = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42,
    )
    lr_model.fit(X_train, y_train)
    lr_pred = lr_model.predict(X_test)
    lr_accuracy = accuracy_score(y_test, lr_pred)
    lr_f1 = f1_score(y_test, lr_pred)
    print(f"Logistic Regression Accuracy: {lr_accuracy * 100:.2f}% | Spam F1: {lr_f1:.4f}")

    # Select best model by Spam F1-score (better for imbalanced spam/ham data)
    if lr_f1 >= nb_f1:
        best_model = lr_model
        best_prediction = lr_pred
        best_name = "Logistic Regression"
    else:
        best_model = nb_model
        best_prediction = nb_pred
        best_name = "Naive Bayes"

    print("\nBest Model:", best_name)
    print("\nClassification Report:\n")
    print(classification_report(y_test, best_prediction, target_names=["HAM", "SPAM"]))
    print("\nConfusion Matrix:\n")
    print(confusion_matrix(y_test, best_prediction))

    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"\nModel saved as {MODEL_PATH.name}")
    print(f"Vectorizer saved as {VECTORIZER_PATH.name}")
    print("\nTraining Completed Successfully!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Trains a text topic classifier on 4 categories of the 20 Newsgroups dataset
and saves the model plus metadata to the model/ folder."""
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import sklearn
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline

CATEGORIES = ["sci.space", "sci.med", "rec.autos", "comp.graphics"]
TOPIC_NAMES = {"sci.space": "space", "sci.med": "medicine",
               "rec.autos": "autos", "comp.graphics": "computer_graphics"}
MODEL_DIR = Path("model")


def load(subset):
    # Remove headers, signatures and quoted replies so the model learns from the post text itself
    data = fetch_20newsgroups(subset=subset, categories=CATEGORIES,
                              remove=("headers", "footers", "quotes"), random_state=42)
    topics = [TOPIC_NAMES[data.target_names[i]] for i in data.target]
    return data.data, topics


def main():
    X_train, y_train = load("train")
    X_test, y_test = load("test")
    print(f"Train posts: {len(X_train)}, test posts: {len(X_test)}")

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", sublinear_tf=True,
                                  ngram_range=(1, 2), min_df=2, max_features=30000)),
        ("classifier", ComplementNB()),
    ])
    # Tune the smoothing strength with 5-fold cross-validation on the training set only
    search = GridSearchCV(pipeline, {"classifier__alpha": [0.1, 0.3, 1.0]},
                          cv=5, scoring="f1_macro", n_jobs=-1)
    search.fit(X_train, y_train)
    model = search.best_estimator_
    print(f"Best alpha: {search.best_params_['classifier__alpha']} "
          f"(cross-validation macro F1 {search.best_score_:.4f})")

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(y_test, predictions, average="macro")
    print(classification_report(y_test, predictions, digits=4))

    now = datetime.now(timezone.utc)
    metadata = {
        "dataset": "20 Newsgroups (4 categories, headers/footers/quotes removed)",
        "categories": CATEGORIES,
        "topics": sorted(TOPIC_NAMES.values()),
        "model": "TfidfVectorizer + ComplementNB",
        "best_alpha": search.best_params_["classifier__alpha"],
        "cv_macro_f1": round(float(search.best_score_), 4),
        "train_posts": len(X_train),
        "test_posts": len(X_test),
        "test_accuracy": round(float(accuracy), 4),
        "test_macro_f1": round(float(macro_f1), 4),
        "scikit_learn_version": sklearn.__version__,
        "model_version": now.strftime("%Y%m%d%H%M%S"),
        "trained_at": now.isoformat(timespec="seconds"),
    }
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "model.joblib")
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Test accuracy: {metadata['test_accuracy']}, test macro F1: {metadata['test_macro_f1']}")
    print(f"Saved model and metadata to {MODEL_DIR}/")


if __name__ == "__main__":
    main()

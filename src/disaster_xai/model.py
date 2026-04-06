from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def train_pipeline(X, y, test_size=0.2, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    model = Pipeline(
        [
            (
                "tfidf",
                # unigrams + bigrams with TF-IDF weighting.
                TfidfVectorizer(
                    max_features=20000,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=200,
                    class_weight="balanced",
                    random_state=random_state,
                    solver="liblinear",
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    test_predictions = model.predict(X_test)
    metrics = {
        "test_accuracy": float(accuracy_score(y_test, test_predictions)),
        "test_f1": float(f1_score(y_test, test_predictions)),
        "train_size": len(y_train),
        "test_size": len(y_test),
    }
    return model, metrics, X_train, X_test, y_train, y_test

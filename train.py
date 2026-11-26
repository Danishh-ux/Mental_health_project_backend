import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

from encoding import FEATURE_ORDER

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Train and compare models on the cleaned OSMI survey data.")
    parser.add_argument("--data", default=str(ROOT / "data" / "mental_health_cleaned.csv"))
    parser.add_argument("--out", default=str(ROOT / "mental_health_model.pkl"))
    parser.add_argument("--report", default=str(ROOT / "reports" / "metrics.json"))
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    x, y = df[FEATURE_ORDER], df["treatment_numeric"]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    candidates = {
        "logistic_regression": LogisticRegression(max_iter=2000),
        "decision_tree": DecisionTreeClassifier(random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }
    results = {}
    for name, model in candidates.items():
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        proba = model.predict_proba(x_test)[:, 1]
        cv = cross_val_score(type(model)(**model.get_params()), x, y, cv=5, scoring="accuracy")
        results[name] = {
            "test_accuracy": round(accuracy_score(y_test, pred), 4),
            "test_f1": round(f1_score(y_test, pred), 4),
            "test_roc_auc": round(roc_auc_score(y_test, proba), 4),
            "cv5_accuracy_mean": round(cv.mean(), 4),
            "cv5_accuracy_std": round(cv.std(), 4),
        }
        print(f"{name:<20} acc {results[name]['test_accuracy']:.3f} | F1 {results[name]['test_f1']:.3f} | "
              f"AUC {results[name]['test_roc_auc']:.3f} | 5-fold CV {cv.mean():.3f} +/- {cv.std():.3f}")

    best = candidates["random_forest"]
    print("\nRandom Forest classification report (held-out 20%):")
    print(classification_report(y_test, best.predict(x_test), target_names=["No treatment", "Treatment"]))

    joblib.dump(best, args.out)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    importance = dict(sorted(zip(FEATURE_ORDER, best.feature_importances_.round(4).tolist()), key=lambda kv: -kv[1]))
    Path(args.report).write_text(json.dumps({"rows": len(df), "test_size": len(y_test), "models": results,
                                             "deployed": "random_forest", "feature_importance": importance},
                                            indent=2))
    print(f"Saved model to {args.out} and metrics to {args.report}")


if __name__ == "__main__":
    main()

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


def _find_data_file(filename: str, base_dir: Path | None = None) -> Path | None:
    root = base_dir or Path(__file__).resolve().parent.parent
    candidates = [
        root / "data" / filename,
        root / "data" / "titanic" / filename,
        Path("data") / filename,
        Path(filename),
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _build_preprocessor(X: pd.DataFrame):
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


def _get_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "Extra Trees": ExtraTreesClassifier(n_estimators=200, random_state=42),
        "SVC": SVC(probability=True, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=7),
    }


def _preprocess_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    drop_cols = [c for c in ["PassengerId", "Name", "Ticket", "Cabin", "Survived"] if c in out.columns]
    if "Sex" in out.columns:
        out["Sex"] = out["Sex"].astype(str)
    if "Embarked" in out.columns:
        out["Embarked"] = out["Embarked"].astype(str)
    return out.drop(columns=drop_cols, errors="ignore")


def run_titanic_pipeline(
    train_path: str | Path | None = None,
    test_path: str | Path | None = None,
) -> dict:
    t_path = Path(train_path) if train_path else _find_data_file("train.csv")
    if not t_path or not t_path.exists():
        return {
            "error": "`data/train.csv` 파일을 찾을 수 없습니다. `data/` 폴더에 `train.csv`를 넣어주세요.",
            "leaderboard": pd.DataFrame(),
            "best_model_name": None,
            "predictions": None,
        }

    train_df = pd.read_csv(t_path)
    if "Survived" not in train_df.columns:
        return {
            "error": "`train.csv`에 `Survived` 컬럼이 없습니다.",
            "leaderboard": pd.DataFrame(),
            "best_model_name": None,
            "predictions": None,
        }

    X = _preprocess_features(train_df)
    y = train_df["Survived"].astype(int)

    preprocessor = _build_preprocessor(X)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    rows = []
    fitted_pipelines = {}

    for name, clf in _get_models().items():
        pipe = Pipeline([
            ("prep", preprocessor),
            ("model", clf),
        ])
        cv_scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
        pipe.fit(X, y)
        preds = pipe.predict(X)

        rows.append({
            "Model": name,
            "CV Accuracy": round(float(cv_scores.mean()), 4),
            "CV Std": round(float(cv_scores.std()), 4),
            "Train Accuracy": round(float(accuracy_score(y, preds)), 4),
            "Train F1": round(float(f1_score(y, preds)), 4),
        })
        fitted_pipelines[name] = pipe

    leaderboard = pd.DataFrame(rows).sort_values(by="CV Accuracy", ascending=False).reset_index(drop=True)
    best_model_name = leaderboard.loc[0, "Model"]
    best_pipe = fitted_pipelines[best_model_name]

    test_preds_df = None
    te_path = Path(test_path) if test_path else _find_data_file("test.csv")
    if te_path and te_path.exists():
        test_df = pd.read_csv(te_path)
        X_test = _preprocess_features(test_df)
        pred_survived = best_pipe.predict(X_test).astype(int)
        passenger_ids = (
            test_df["PassengerId"] if "PassengerId" in test_df.columns else np.arange(1, len(test_df) + 1)
        )
        test_preds_df = pd.DataFrame({
            "PassengerId": passenger_ids,
            "Survived": pred_survived,
        })

    return {
        "error": None,
        "leaderboard": leaderboard,
        "best_model_name": best_model_name,
        "predictions": test_preds_df,
    }
import argparse

import joblib
import pandas as pd
from boruta import BorutaPy
from sklearn.base import clone
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

import pipeline
import rank_lag

ALL_MODELS = ["KNN", "SVM", "LogisticRegression", "XGBoost", "StochasticGradientBoosting", "RandomForest"]
MODELS = ["RandomForest", "StochasticGradientBoosting", "XGBoost"]
SCORING = {"CV_AUC": "roc_auc", "CV_Accuracy": "accuracy"}
SPLIT = 20
# SPREAD_OPP to dokładnie -SPREAD
DROP_COLUMNS = ["GAME_ID", "GAME_DATE", "TEAM_ABBREVIATION", "MATCHUP", "SPREAD_OPP"]


def load_data(lag):
    df = pipeline.dataset_lag_prepare(pd.read_csv("dane_trening.csv"), lag)
    X_train, y_train, X_test, y_test = pipeline.dataset_split(df)
    cv = pipeline.CV_dates(X_train["GAME_DATE"], SPLIT)
    X_train = X_train.drop(columns=DROP_COLUMNS).reset_index(drop=True)
    X_test = X_test.drop(columns=DROP_COLUMNS).reset_index(drop=True)
    return X_train, y_train.reset_index(drop=True), X_test, y_test.reset_index(drop=True), cv


def load_models(lag):
    return {m: joblib.load(f"models/MinMax/{m}/best_lag_{lag}_MinMax_{m}.joblib")["model"] for m in MODELS}


def make_model(model):
    return make_pipeline(MinMaxScaler(), clone(model))


def importance(models, X, y):
    return pd.DataFrame(
        {m: make_model(model).fit(X, y)[-1].feature_importances_ for m, model in models.items()},
        index=X.columns,
    )


def stepwise(models, X, y, cv, metric):
    selected = {}
    for m, model in models.items():
        sfs = SequentialFeatureSelector(make_model(model), n_features_to_select="auto", tol=0.001,
                                        direction="forward", scoring=SCORING[metric], cv=cv, n_jobs=-1)
        selected[m] = list(sfs.fit(X, y).get_feature_names_out())
    return selected


def boruta(models, X, y):
    X_scaled = MinMaxScaler().fit_transform(X)
    selectors = {}
    for m, model in models.items():
        model = clone(model)
        selector = BorutaPy(model, n_estimators=model.n_estimators, max_iter=100, random_state=42)
        selectors[m] = selector.fit(X_scaled, y.to_numpy())
    return selectors


def rank_features(imp, selected, selectors):
    votes = pd.DataFrame(0, index=imp.index, columns=["importance", "stepwise", "boruta"])
    for m in imp.columns:
        votes["importance"] += imp[m] > 1 / len(imp)
        votes["stepwise"] += imp.index.isin(selected[m])
        votes["boruta"] += selectors[m].support_ | selectors[m].support_weak_
    votes["Suma"] = votes.sum(axis=1)

    # stepwise nie daje kolejności, więc remisy rozstrzygają tylko rankingi importance i Boruty
    positions = pd.concat([
        imp.rank(ascending=False).add_prefix("imp_"),
        pd.DataFrame({m: s.ranking_ for m, s in selectors.items()}, index=imp.index).rank().add_prefix("boruta_"),
    ], axis=1)
    votes["Średnia pozycja"] = positions.mean(axis=1)

    ranking = votes.sort_values(["Suma", "Średnia pozycja"], ascending=[False, True])
    ranking.insert(0, "Pozycja", range(1, len(ranking) + 1))
    return ranking


def evaluate(model, X_train, y_train, X_test, y_test, cv):
    model = make_model(model)
    scores = cross_validate(model, X_train, y_train, cv=cv, scoring=["roc_auc", "accuracy"])
    model.fit(X_train, y_train)
    return {
        "CV_AUC": scores["test_roc_auc"].mean(),
        "CV_Accuracy": scores["test_accuracy"].mean(),
        "AUC": roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]),
        "Accuracy": accuracy_score(y_test, model.predict(X_test)),
    }


def feature_ranking(top_n=10, metric="CV_AUC"):
    if metric not in SCORING:
        raise ValueError(f"metric musi być jednym z: {list(SCORING)}")

    lag = rank_lag.choose_lag(ALL_MODELS)
    models = load_models(lag)
    X_train, y_train, X_test, y_test, cv = load_data(lag)
    if not 1 <= top_n <= X_train.shape[1]:
        raise ValueError(f"top_n musi być z przedziału 1-{X_train.shape[1]}")

    ranking = rank_features(
        importance(models, X_train, y_train),
        stepwise(models, X_train, y_train, cv, metric),
        boruta(models, X_train, y_train),
    )
    top = list(ranking.index[:top_n])
    results = pd.DataFrame([
        {"Model": m, **evaluate(model, X_train[top], y_train, X_test[top], y_test, cv)}
        for m, model in models.items()
    ]).sort_values(metric, ascending=False, ignore_index=True)
    return ranking, top, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--metric", choices=list(SCORING), default="CV_AUC")
    args = parser.parse_args()

    ranking, top, results = feature_ranking(args.top, args.metric)
    print(ranking.round(2))
    print(f"\nTop {args.top}: {top}\n")
    print(results.round(3))

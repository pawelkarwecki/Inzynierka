import lagCreator
from sklearn.preprocessing import MinMaxScaler, StandardScaler, PowerTransformer
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, log_loss
from sklearn.model_selection import TimeSeriesSplit, ParameterGrid
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

models_with_params = {
    "KNN": {
        "model": KNeighborsClassifier(),
        "params": {
            "n_neighbors": [3, 5, 7, 10],
            "weights": ["uniform", "distance"]
        }
    },

    "RandomForest": {
        "model": RandomForestClassifier(),
        "params": {
            "n_estimators": [50, 100, 200],
            "max_depth": [None, 5, 10]
        }
    },

    "SVM": {
        "model": SVC(probability=True),
        "params": {
            "C": [0.1, 1, 5, 10],
            "kernel": ["linear", "rbf"]
        }
    },

    "LogisticRegression": {
        "model": LogisticRegression(max_iter=5000),
        "params": {
            "C": [0.01, 0.1, 1, 10]
        }
    },

    "StochasticGradientBoosting": {
        "model": GradientBoostingClassifier(subsample=0.8),
        "params": {
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.01, 0.1]
        }
    },

    "XGBoost": {
        "model": XGBClassifier(),
        "params": {
            "n_estimators": [50, 100, 200],
            "max_depth": [3, 5]
        }
    }
}


def dataset_lag_prepare(df, n, weights = None, stats = ['FGM', 'FG_PCT', 'FG3M', 'FG3_PCT', 'FTM', 
            'FT_PCT', 'OREB', 'DREB', 'REB', 'AST', 'STL', 'BLK', 'PF', 
            'PTS', 'PLUS_MINUS', 'SPREAD', 'REST_DAYS', 'TOV_PCT', 'OREB_PCT', 'FT_RATE']):
    lagged_df = lagCreator.lag_create(df, n, weights)

    wspolne = ["GAME_ID", "GAME_DATE", "ELO", "ELO_OPP"]

    staty = stats

    home = lagged_df[lagged_df['HOME'] == 1][wspolne + ["TEAM_ABBREVIATION", "MATCHUP", "WL"] + staty]
    away = lagged_df[lagged_df['HOME'] == 0][["GAME_ID"] + staty]

    merged = home.merge(
        away,
        on='GAME_ID',
        suffixes=('', '_OPP')
    )

    return merged

def dataset_split(df):
    df_train = df[(df["GAME_DATE"] < "2026-02-09") & (df["GAME_DATE"] >= "2025-11-09")]
    df_test = df[df["GAME_DATE"] >= "2026-02-09"]
    X_train, y_train = df_train.drop(columns=["WL"]), df_train["WL"]
    X_test, y_test = df_test.drop(columns=["WL"]), df_test["WL"]
    return X_train, y_train, X_test, y_test

def dataset_transform(X_fit, X_apply, operation):

    if operation == "MinMax":
        transformer = MinMaxScaler()

    elif operation == "Standard":
        transformer = StandardScaler()

    elif operation == "Box-Cox":
        transformer = PowerTransformer(method="yeo-johnson")

    elif operation == "PCA":
        scaler = StandardScaler()
        X_fit_scaled = scaler.fit_transform(X_fit)
        X_apply_scaled = scaler.transform(X_apply)

        pca = PCA()
        X_fit_transformed = pca.fit_transform(X_fit_scaled)
        X_apply_transformed = pca.transform(X_apply_scaled)

        return X_fit_transformed, X_apply_transformed, (scaler, pca)

    X_fit_transformed = transformer.fit_transform(X_fit)
    X_apply_transformed = transformer.transform(X_apply)

    return X_fit_transformed, X_apply_transformed, transformer


def CV_dates(dates, split = 5):
    dates = pd.Series(dates).reset_index(drop=True)
    unique_dates = np.sort(dates.unique())

    splitter = TimeSeriesSplit(n_splits=split)

    splits = []

    prev_val_start = None

    for train_idx, val_idx in splitter.split(unique_dates):
        train_start = train_idx[0] if prev_val_start is None else prev_val_start
        train_dates = unique_dates[train_start:val_idx[0]]
        val_dates = unique_dates[val_idx]

        train_rows = np.flatnonzero(
            dates.isin(train_dates).to_numpy()
        )

        val_rows = np.flatnonzero(
            dates.isin(val_dates).to_numpy()
        )

        splits.append((train_rows, val_rows))
        prev_val_start = val_idx[0]

    return splits

def date_folds(dates, split = 10):
    dates = pd.Series(dates).reset_index(drop=True)
    unique_dates = dates.sort_values().unique()

    return [
        dates.index[dates.isin(date_group)].to_numpy()
        for date_group in np.array_split(unique_dates, min(split, len(unique_dates)))
    ]

def model_train(X_train, y_train, X_test, y_test, model, operation, split, lag, save_dir=None):

    train_dates = X_train["GAME_DATE"]
    test_dates = X_test["GAME_DATE"]

    results = []
    best_models = {}

    drop_columns = ["GAME_ID", "GAME_DATE", "TEAM_ABBREVIATION", "MATCHUP"]

    X_train = X_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_train = pd.Series(y_train).reset_index(drop=True)
    y_test = pd.Series(y_test).reset_index(drop=True)

    X_train, X_test = X_train.drop(columns=drop_columns), X_test.drop(columns=drop_columns)

    cv_splits = CV_dates(train_dates, split)
    test_splits = date_folds(test_dates, split)

    for model_name, params in models_with_params.items():

        best_score = -np.inf
        best_params = None
        best_fold_metrics = None

        print(f"Trenowanie modelu: {model_name}, lag: {lag}")

        for params in ParameterGrid(params["params"]):

            fold_results = []

            for train_idx, val_idx in cv_splits:
                X_fold_train = X_train.iloc[train_idx]
                X_fold_val = X_train.iloc[val_idx]

                y_fold_train = y_train.iloc[train_idx]
                y_fold_val = y_train.iloc[val_idx]

                # Transformacja bez leakage
                X_fold_train_t, X_fold_val_t, _ = dataset_transform(
                    X_fold_train,
                    X_fold_val,
                    operation
                )

                model = models_with_params[model_name]["model"].set_params(**params)

                model.fit(X_fold_train_t, y_fold_train)

                y_pred = model.predict(X_fold_val_t)

                y_prob = model.predict_proba(X_fold_val_t)[:, 1]
    
                metrics = {
                    "Accuracy": accuracy_score(
                        y_fold_val, y_pred
                    ),
                    "AUC": roc_auc_score(
                        y_fold_val, y_prob
                    ),
                    "F1": f1_score(
                        y_fold_val, y_pred
                    ),
                    "Log-loss": log_loss(
                        y_fold_val, y_prob,
                        labels=[0, 1]
                    )
                }

                fold_results.append(metrics)

            mean_results = pd.DataFrame(fold_results).mean()

            if mean_results["Accuracy"] > best_score:
                best_score = mean_results["Accuracy"]
                best_params = params
                best_cv_metrics = mean_results
                best_fold_metrics = [dict(metrics) for metrics in fold_results]

        X_train_t, X_test_t, transformer = dataset_transform(
            X_train, X_test, operation)

        best_model = models_with_params[model_name]["model"].set_params(**best_params)
        best_model.fit(X_train_t, y_train)

        y_pred_test = best_model.predict(X_test_t)
        Y_prob_test = best_model.predict_proba(X_test_t)[:, 1]

        test_metrics = {
            "Accuracy": accuracy_score(y_test, y_pred_test),
            "AUC": roc_auc_score(y_test, Y_prob_test),
            "F1": f1_score(y_test, y_pred_test),
            "Log-loss": log_loss(y_test, Y_prob_test, labels=[0, 1])
        }

        test_fold_metrics = []
        for test_idx in test_splits:
            y_test_fold = y_test.iloc[test_idx]
            y_prob_fold = Y_prob_test[test_idx]
            
            test_fold_metrics.append({
                "Accuracy": accuracy_score(y_test_fold, y_pred_test[test_idx]),
                "AUC": roc_auc_score(y_test_fold, y_prob_fold),
                "F1": f1_score(y_test_fold, y_pred_test[test_idx]),
                "Log-loss": log_loss(
                    y_test_fold, y_prob_fold, labels=[0, 1]
                )
            })

        results.append({
        "Lag": lag,
        "Method": operation,
        "Model": model_name,
        "Best_params": best_params,

        "CV_Accuracy": best_cv_metrics["Accuracy"],
        "CV_AUC": best_cv_metrics["AUC"],
        "CV_F1": best_cv_metrics["F1"],
        "CV_Log-loss": best_cv_metrics["Log-loss"],

        **test_metrics
    })
        best_models[model_name] = {
        "model": best_model,
        "transformer": transformer,
        "params": best_params,
        "cv_metrics": best_fold_metrics,
        "test_fold_metrics": test_fold_metrics,
    }
    results_df = pd.DataFrame(results)

    if save_dir is not None:
        for model_name, model_data in best_models.items():
            model_metrics = results_df.loc[
                results_df["Model"] == model_name
            ].iloc[0].to_dict()
            artifact = {
                **model_data,
                "lag": lag,
                "operation": operation,
                "model_name": model_name,
                "metrics": model_metrics,
            }
            model_path = Path(save_dir) / operation / model_name
            model_path.mkdir(parents=True, exist_ok=True)
            joblib.dump(
                artifact,
                model_path / f"best_lag_{lag}_{operation}_{model_name}.joblib",
                compress=3,
            )

    return results_df, best_models

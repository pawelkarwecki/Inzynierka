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
from sklearn.base import clone
import numpy as np
import pandas as pd
import joblib
import optuna
from pathlib import Path
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

models_with_params = {
    "KNN": {
        "model": KNeighborsClassifier(),
        "params": {
            "n_neighbors": [3, 5, 7, 10],
            "weights": ["uniform", "distance"]
        }
    },

    "SVM": {
        "model": SVC(probability=False, random_state=42),
        "params": {
            "C": [0.1, 1, 5, 10],
            "kernel": ["linear", "rbf"]
        }
    },

    "LogisticRegression": {
        "model": LogisticRegression(max_iter=5000, random_state=42),
        "params": {
            "C": [0.01, 0.1, 1, 10]
        }
    },

    "StochasticGradientBoosting": {
        "model": GradientBoostingClassifier(subsample=0.8, random_state=42),
        "params": {
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.01, 0.1]
        }
    },

    "XGBoost": {
        "model": XGBClassifier(random_state=42),
        "params": {
            "n_estimators": [50, 100, 200],
            "max_depth": [3, 5]
        }
    },

    "RandomForest": {
            "model": RandomForestClassifier(random_state=42),
            "params": {
                "n_estimators": [50, 100, 200],
                "max_depth": [None, 5, 10]
            }
        }
}


# Zakresy pod CV_dates z 20 foldami: w Optunie model uczy się na 1 bloku (~29 meczów),
# a końcowo na całym zbiorze treningowym (~610). Liście drzew podajemy jako ułamek liczby próbek,
# żeby ten sam parametr znaczył to samo przy każdej wielkości zbioru.
FIXED_PARAMS = {
    "KNN": {},
    "SVM": {"kernel": "rbf"},
    "LogisticRegression": {"max_iter": 5000},
    "StochasticGradientBoosting": {
        "min_samples_split": 2,
        "random_state": 42,
    },
    "XGBoost": {
        "gamma": 0.0,
        "reg_alpha": 0.0,
        "random_state": 42,
    },
    "RandomForest": {
        "n_estimators": 300,
        "min_samples_split": 2,
        "random_state": 42,
    },
}


def optuna_params(trial, model_name):
    fixed = dict(FIXED_PARAMS[model_name])

    if model_name == "KNN":
        tuned = {
            # górna granica < ~29 meczów w bloku treningowym CV
            "n_neighbors": trial.suggest_int("n_neighbors", 3, 25, step=2),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
            "p": trial.suggest_int("p", 1, 2),
        }

    elif model_name == "SVM":
        tuned = {
            "C": trial.suggest_float("C", 1e-2, 100, log=True),
            "gamma": trial.suggest_float("gamma", 1e-3, 10, log=True),
        }

    elif model_name == "LogisticRegression":
        tuned = {
            "C": trial.suggest_float("C", 1e-3, 10, log=True),
        }

    elif model_name == "StochasticGradientBoosting":
        tuned = {
            # liczba drzew i learning rate strojone razem - przy stałych 100 drzewach małe lr niedouczało
            "n_estimators": trial.suggest_int("n_estimators", 50, 400, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 1, 3),
            "min_samples_leaf": trial.suggest_float("min_samples_leaf", 0.01, 0.15, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 0.9),  # <1 => "stochastic"
        }

    elif model_name == "XGBoost":
        tuned = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 400, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 1, 4),
            # hesjan logloss to ok. 0.25 na mecz, więc 5 to ok. 20 meczów - więcej blokowałoby podziały na ~29 meczach
            "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 30.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        }

    elif model_name == "RandomForest":
        tuned = {
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "min_samples_leaf": trial.suggest_float("min_samples_leaf", 0.01, 0.15, log=True),
            "max_features": trial.suggest_float("max_features", 0.1, 0.7),
        }

    else:
        raise ValueError(f"Nieznany model: {model_name}")

    return {**fixed, **tuned}


def dataset_lag_prepare(df, n, lag_type = None, stats = ['FGM', 'FG_PCT', 'FG3M', 'FG3_PCT', 'FTM', 
            'FT_PCT', 'OREB', 'DREB', 'REB', 'AST', 'STL', 'BLK', 'PF', 
            'PTS', 'PLUS_MINUS', 'SPREAD', 'REST_DAYS', 'TOV_PCT', 'OREB_PCT', 'FT_RATE']):
    lagged_df = lagCreator.lag_create(df, n, lag_type)

    wspolne = ["GAME_ID", "GAME_DATE", "ELO", "ELO_OPP"]

    staty = stats

    home = lagged_df[lagged_df['HOME'] == 1][wspolne + ["TEAM_ABBREVIATION", "MATCHUP", "WL"] + staty]
    away = lagged_df[lagged_df['HOME'] == 0][["GAME_ID"] + staty]

    merged = home.merge(
        away,
        on='GAME_ID',
        suffixes=('', '_OPP')
    )

    merged.sort_values(by="GAME_DATE", ascending = True, inplace = True)
    return merged

def dataset_split(df):
    df_train = df[(df["GAME_DATE"] < "2026-02-09") & (df["GAME_DATE"] >= "2025-11-13")]
    df_test = df[df["GAME_DATE"] >= "2026-02-09"]
    X_train, y_train = df_train.drop(columns=["WL"]), df_train["WL"]
    X_test, y_test = df_test.drop(columns=["WL"]), df_test["WL"]
    return X_train, y_train, X_test, y_test

def dataset_transform(X_fit, X_apply, operation):

    if operation == "MinMax":
        transformer = MinMaxScaler()

    elif operation == "Standard":
        transformer = StandardScaler()

    X_fit_transformed = transformer.fit_transform(X_fit)
    X_apply_transformed = transformer.transform(X_apply)

    return X_fit_transformed, X_apply_transformed, transformer


def CV_dates(df, split = 20):
    n = len(df)
    n_blocks = split + 1                    
    bounds = np.linspace(0, n, num = n_blocks + 1).round().astype(int)

    splits = []
    for i in range(split):
        t_start = bounds[i]
        t_end = bounds[i + 1]                  
        v_end = bounds[i + 2] 
        splits.append([[i for i in range(t_start,t_end)], [i for i in range(t_end,v_end)]])

    return splits

def date_folds(df, split = 10):
    n = len(df)
    n_blocks = split
    bounds = np.linspace(0, n, num = n_blocks + 1).round().astype(int)

    splits = []
    for i in range(split):
        t_start = bounds[i]
        t_end = bounds[i+1]
        splits.append([i for i in range(t_start, t_end)])

    return splits


def cv_evaluate(X_train, y_train, model_name, params, operation, cv_splits):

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

        model = clone(models_with_params[model_name]["model"]).set_params(**params)

        model.fit(X_fold_train_t, y_fold_train)

        y_pred = model.predict(X_fold_val_t)

        if model_name == "SVM":
            y_prob = model.decision_function(X_fold_val_t)
            log_loss_val = np.nan
        else:
            y_prob = model.predict_proba(X_fold_val_t)[:, 1]
            log_loss_val = log_loss(y_fold_val, y_prob)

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
            "Log-loss": log_loss_val
        }

        fold_results.append(metrics)

    return fold_results

def model_train(X_train, y_train, X_test, y_test, model, operation, split, lag, save_dir=None,
                use_optuna=False, n_trials=100, features=None):


    results = []
    best_models = {}

    drop_columns = ["GAME_ID", "GAME_DATE", "TEAM_ABBREVIATION", "MATCHUP"]

    X_train = X_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_train = pd.Series(y_train).reset_index(drop=True)
    y_test = pd.Series(y_test).reset_index(drop=True)

    X_train, X_test = X_train.drop(columns=drop_columns), X_test.drop(columns=drop_columns)

    if features is not None:
        X_train, X_test = X_train[features], X_test[features]

    cv_splits = CV_dates(X_train, split)
    test_splits = date_folds(X_test, split)

    for model_name, params in model.items():

        best_score = -np.inf
        best_params = None
        best_fold_metrics = None

        print(f"Trenowanie modelu: {model_name}, lag: {lag}")

        if use_optuna:

            def objective(trial):
                trial_params = optuna_params(trial, model_name)
                fold_results = cv_evaluate(X_train, y_train, model_name, trial_params,
                                           operation, cv_splits)
                trial.set_user_attr("fold_results", fold_results)
                trial.set_user_attr("fold_results", fold_results)
                return pd.DataFrame(fold_results).mean()["Accuracy"]

            sampler = optuna.samplers.TPESampler(
                        n_startup_trials=20,
                        n_ei_candidates=64,
                        multivariate=True,
                        seed=42,
                    )

            study = optuna.create_study(direction="maximize", sampler=sampler)
            study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

            # study.best_params zawiera tylko strojone parametry - bez FIXED_PARAMS model końcowy różniłby się od tego z CV
            best_params = {**FIXED_PARAMS[model_name], **study.best_params}
            best_fold_metrics = study.best_trial.user_attrs["fold_results"]
            best_cv_metrics = pd.DataFrame(best_fold_metrics).mean()

        else:
            for params in ParameterGrid(params["params"]):

                fold_results = cv_evaluate(X_train, y_train, model_name, params, operation, cv_splits)

                mean_results = pd.DataFrame(fold_results).mean()

                if mean_results["Accuracy"] > best_score:
                    best_score = mean_results["Accuracy"]
                    best_params = params
                    best_cv_metrics = mean_results
                    best_fold_metrics = [dict(metrics) for metrics in fold_results]

        X_train_t, X_test_t, transformer = dataset_transform(
            X_train, X_test, operation)

        best_model = clone(models_with_params[model_name]["model"]).set_params(**best_params)
        best_model.fit(X_train_t, y_train)

        y_pred_test = best_model.predict(X_test_t)

        if model_name == "SVM":
            Y_prob_test = best_model.decision_function(X_test_t)
            log_loss_val = np.nan
        else:
            Y_prob_test = best_model.predict_proba(X_test_t)[:, 1]
            log_loss_val = log_loss(y_test, Y_prob_test, labels=[0,1])

        test_metrics = {
            "Accuracy": accuracy_score(y_test, y_pred_test),
            "AUC": roc_auc_score(y_test, Y_prob_test),
            "F1": f1_score(y_test, y_pred_test),
            "Log-loss": log_loss_val
        }

        test_fold_metrics = []
        for test_idx in test_splits:
            y_test_fold = y_test.iloc[test_idx]
            y_prob_fold = Y_prob_test[test_idx]
            log_loss_val = log_loss(y_test_fold, y_prob_fold, labels=[0,1]) if model_name != "SVM" else np.nan
            
            test_fold_metrics.append({
                "Accuracy": accuracy_score(y_test_fold, y_pred_test[test_idx]),
                "AUC": roc_auc_score(y_test_fold, y_prob_fold),
                "F1": f1_score(y_test_fold, y_pred_test[test_idx]),
                "Log-loss": log_loss_val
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
            if use_optuna:
                model_path = Path(save_dir) / "Optuna" / operation / model_name
            model_path.mkdir(parents=True, exist_ok=True)
            joblib.dump(
                artifact,
                model_path / f"best_lag_{lag}_{operation}_{model_name}.joblib",
                compress=3,
            )

    return results_df, best_models

# Ranking cech, a później zaimplenetować optunę
# feature importance, stepwise, boruta i dojść do wniosków
# random forest, sgb i xgboost bo mają wbudowane 
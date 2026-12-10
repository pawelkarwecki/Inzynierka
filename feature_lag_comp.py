import feature_ranking as fr
import pandas as pd
import pipeline

from pathlib import Path
import joblib

TOP_N = 15
SPLIT = 20
N_TRIALS = 100

def feat_lag_comp(dane=pd.read_csv("dane_trening.csv"), lag_n=9, top_n=15, split=20, n_trials=100, lag_type="NormalLag", operation="MinMax"):
    OUTPUT_DIR = Path(f"models_optuna_features_accuracy/{lag_type}/{operation}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pipeline.dataset_lag_prepare(dane, lag_n, lag_type)
    X_train, y_train, X_test, y_test = pipeline.dataset_split(df)

    # Załaduj modele selekcyjne wyłącznie z models/.
    print(f"Lag: {lag_n}. Ładowanie zapisanych modeli...")
    saved_models = {}
    models_dir = Path("models") / "WeightLag" if lag_type == "WeightLag" else Path("models")

    for name in fr.ALL_MODELS:
        model_path = (
            models_dir / operation / name
            / f"best_lag_{lag_n}_{operation}_{name}.joblib"
        )
        if not model_path.is_file():
            raise FileNotFoundError(f"Brak modelu: {model_path}")
        saved_models[name] = joblib.load(model_path)["model"]

    tree_models = {name: saved_models[name] for name in fr.MODELS}

    # Zbiór treningowy do selekcji.
    X_select, y_select, _, _, _ = fr.load_data(lag_n, dane, lag_type)

    print("Wyznaczanie Stepwise dla wszystkich modeli...")
    stepwise_features = fr.stepwise(
        saved_models, X_select, y_select, "CV_Accuracy", operation, pipeline.CV_dates(X_train, split)
    )

    print("Wyznaczanie feature importance i Boruty dla modeli drzewiastych...")
    importance = fr.importance(tree_models, X_select, y_select, operation)
    boruta = fr.boruta(tree_models, X_select, y_select, operation)

    importance_features = {
        name: importance[name].nlargest(top_n).index.tolist()
        for name in fr.MODELS
    }
    boruta_features = {
        name: X_select.columns[
            selector.support_ | selector.support_weak_
        ].tolist()
        for name, selector in boruta.items()
    }

    # Ranking wykorzystuje wyłącznie wyniki modeli drzewiastych.
    stepwise_tree_features = {
        name: stepwise_features[name]
        for name in fr.MODELS
    }
    ranking = fr.rank_features(
        importance,
        stepwise_tree_features,
        boruta,
    )
    common_ranking_features = ranking.head(top_n).index.tolist()

    print("\nRanking cech — modele drzewiaste:")
    print(ranking.head(top_n).to_string())

    feature_sets = {
        "stepwise": stepwise_features,            # wszystkie modele
        "importance": importance_features,        # tylko drzewa
        "boruta": boruta_features,                # tylko drzewa
        "ranking": {                               # wspólny zestaw dla wszystkich
            name: common_ranking_features
            for name in fr.ALL_MODELS
        },
    }

    # Zapisz ranking i dokładne zestawy cech przed długim treningiem.
    ranking.to_csv(OUTPUT_DIR / "feature_ranking.csv")

    selected_features_df = pd.DataFrame([
        {
            "Lag": lag_n,
            "Method": method,
            "Model": model_name,
            "Feature_order": position,
            "Feature": feature,
        }
        for method, models_features in feature_sets.items()
        for model_name, features in models_features.items()
        for position, feature in enumerate(features, start=1)
    ])

    selected_features_df.to_csv(
        OUTPUT_DIR / "selected_features.csv",
        index=False,
    )

    print(f"Zapisano zestawy cech: {OUTPUT_DIR / 'selected_features.csv'}")
    print(f"Zapisano ranking: {OUTPUT_DIR / 'feature_ranking.csv'}")

    jobs = [
        (method, model_name, features)
        for method, models_features in feature_sets.items()
        for model_name, features in models_features.items()
    ]
    total = len(jobs)
    all_results = []

    for number, (method, model_name, features) in enumerate(jobs, start=1):
        print(f"\n[{number}/{len(jobs)}] {method} | {model_name}")
        print(f"Wybrane cechy: {features}")

        model_config = {
            model_name: pipeline.models_with_params[model_name]
        }

        result, _ = pipeline.model_train(
            X_train,
            y_train,
            X_test,
            y_test,
            model_config,
            operation,
            split,
            lag_n,
            save_dir=f"{OUTPUT_DIR}/{method}",
            use_optuna=True,
            n_trials=n_trials,
            features=features,
        )

        result.insert(0, "Feature_selection", method)
        all_results.append(result)
        print(f"[{number}/{total}] Zakończono; pozostało: {total - number}")

    results_df = pd.concat(all_results, ignore_index=True)
    results_df.to_csv(OUTPUT_DIR / "optuna_results.csv", index=False)

    print(f"\nZapisano wyniki: {OUTPUT_DIR / 'optuna_results.csv'}")
    print(results_df.to_string(index=False))
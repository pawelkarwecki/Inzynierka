import pandas as pd
import joblib
import numpy as np
import warnings
warnings.filterwarnings("ignore")


def metrics_rank(model_name, final_results):

    metrics = {"CV_Accuracy": 0.4,
                "CV_AUC": 0.3,
                "CV_F1": 0.15, 
                "CV_Log-loss": 0.15}

    df = final_results[final_results["Model"] == model_name].copy()

    rank_df = []

    for stat in list(metrics.keys()):
        if stat == "CV_Log-loss":
            df[stat] = -df[stat]  # Negatywna log-loss, aby rankować w kolejności rosnącej
        stat_rank = (
            df.groupby("Lag", sort=True)[stat]
                .mean()
                .rank(ascending=False)
                .reset_index()
        )[stat] * metrics[stat]
        stat_rank.columns = [f"{stat}_Rank"]
        rank_df.append(stat_rank)

    rank_df = pd.concat(rank_df, axis=1)
    rank_df["Lag"] = [i for i in range(2, 11)]
    rank_df["Avg_Rank"] = rank_df.iloc[:, :-1].mean(axis=1)
    rank_df = rank_df.iloc[:, [-2, 0, 1, 2, 3, -1]]
    return rank_df

def details_resolve(freq, final_results, operation, lag_type): 
    metrics = {
                "Accuracy": 1,
                "AUC": 1,
                "F1": 1,
                "Log-loss": -1
    }
    
    comparison = []
    
    for model in final_results["Model"].unique():

        for metric, direction in metrics.items():
            if lag_type == "WeightLag":
                path1 = f"models/WeightLag/{operation}/{model}/best_lag_{freq[0][0]}_{operation}_{model}.joblib"
                artifact1 = joblib.load(path1)

                lag1 = np.array([fold[metric] for fold in artifact1["cv_metrics"]
                                if pd.notna(fold[metric])])

                path2 = f"models/WeightLag/{operation}/{model}/best_lag_{freq[1][0]}_{operation}_{model}.joblib"
                artifact2 = joblib.load(path2)

                lag2 = np.array([fold[metric] for fold in artifact2["cv_metrics"]
                                if pd.notna(fold[metric])])
            else:
                path1 = f"models/{operation}/{model}/best_lag_{freq[0][0]}_{operation}_{model}.joblib"
                artifact1 = joblib.load(path1)

                lag1 = np.array([fold[metric] for fold in artifact1["cv_metrics"]
                                if pd.notna(fold[metric])])

                path2 = f"models/{operation}/{model}/best_lag_{freq[1][0]}_{operation}_{model}.joblib"
                artifact2 = joblib.load(path2)

                lag2 = np.array([fold[metric] for fold in artifact2["cv_metrics"]
                                if pd.notna(fold[metric])])

            diff = direction * (lag1 - lag2)

            better_avg = None
            most_wins = None

            if direction * lag1.mean() > direction * lag2.mean():
                better_avg = f"{freq[0][0]}"
            elif direction * lag1.mean() < direction * lag2.mean():
                better_avg = f"{freq[1][0]}"
            else:
                better_avg = "Draw"

            if np.sum(diff > 0) > np.sum(diff < 0):
                most_wins = f"{freq[0][0]}"
            elif np.sum(diff > 0) == np.sum(diff < 0):
                most_wins = "Draw"
            else:
                most_wins = f"{freq[1][0]}"

            comparison.append({
                "Model": model,
                "Metric": metric,
                "Lag1_mean": lag1.mean(),
                "Lag2_mean": lag2.mean(),
                "Mean_difference": diff.mean(),
                "Lag1_wins": np.sum(diff > 0),
                "Lag2_wins": np.sum(diff < 0),
                "Ties": np.sum(diff == 0),
                "Better_AVG": better_avg,
                "Most_wins": most_wins
            })

    comparison_df = pd.DataFrame(comparison)
    lag1_wins = sum(comparison_df["Better_AVG"] == f"{freq[0][0]}") + sum(comparison_df["Most_wins"] == f"{freq[0][0]}")
    lag2_wins = sum(comparison_df["Better_AVG"] == f"{freq[1][0]}") + sum(comparison_df["Most_wins"] == f"{freq[1][0]}")
    if lag1_wins > lag2_wins:
        return freq[0][0]
    elif lag1_wins == lag2_wins:
        return max(freq[0][0], freq[1][0])
    else:
        return freq[1][0]

def choose_lag(model_names, final_results, operation, lag_type):
    rank_pos = {i: 0 for i in range(2, 11)}
    for name in model_names:
        df = metrics_rank(name, final_results)
        df.sort_values(by = "Avg_Rank", ascending = True, inplace = True)
        for i in range(0, len(df)):
            lag = df.iloc[i,0]
            rank_pos[lag] += i

    rank_pos = sorted(rank_pos.items(), key = lambda x: x[1])

    if rank_pos[0][1] < rank_pos[1][1]:
        return rank_pos[0][0]
    else:
        winners = {rank_pos[i][0]: 0 for i in range(0, 3)}

        compare_1 = details_resolve(rank_pos[0:2], final_results, operation, lag_type)
        compare_2 = details_resolve([rank_poss for index, rank_poss in enumerate(rank_pos) if (index == 0) or (index == 2)], final_results, operation, lag_type)
        compare_3 = details_resolve(rank_pos[1:3], final_results, operation, lag_type)

        winners[compare_1] +=1
        winners[compare_2] += 1
        winners[compare_3] += 1

        if max(list(winners.values())) != 2:
            return rank_pos[0][0]
        else:
            winner = [win for win in winners.keys() if winners[win] == 2][0]
            return winner

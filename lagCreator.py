import pandas as pd
import numpy as np

def lag_create(df, n_lag, weights = None):
    final_df = []
    for team in df['TEAM_ABBREVIATION'].unique():
        team_df = df[df['TEAM_ABBREVIATION'] == team].sort_values(by='GAME_DATE', ascending=True)
        not_lagged_df = team_df[['WL', 'HOME', 'SPREAD', 'SPREAD_WIN', 'REST_DAYS']]

        if weights is not None:
            lagged_df = team_df.drop(columns=['WL', 'HOME', 'SPREAD', 'SPREAD_WIN', 'REST_DAYS', 'TEAM_ABBREVIATION', 'GAME_DATE', 'GAME_ID', 'MATCHUP']).shift(1).rolling(n_lag).apply(lambda x: np.dot(x, weights) / sum(weights), raw=True)
        else:
            lagged_df = team_df.drop(columns=['WL', 'HOME', 'SPREAD', 'SPREAD_WIN', 'REST_DAYS', 'TEAM_ABBREVIATION', 'GAME_DATE', 'GAME_ID', 'MATCHUP'])
            lagged_df = lagged_df.shift(1).rolling(n_lag).mean()

        lagged_df.columns = [f"{col}_lag_{n_lag}" for col in lagged_df.columns]
        final_team_df = pd.concat([not_lagged_df, lagged_df], axis=1).dropna()
        final_df.append(final_team_df)

    return pd.concat(final_df).reset_index(drop=True)
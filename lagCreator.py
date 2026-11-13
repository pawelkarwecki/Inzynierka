import pandas as pd
import numpy as np

def win_rate_create(df, n_lag, weights = None):
    sorted_df = df.sort_values(by='GAME_DATE', ascending=True)

    #Odsetek wygranych z n_lag poprzednich meczów 
    def team_win_rate(wl):
        rolled = wl.shift(1).rolling(n_lag)
        if weights is not None:
            return rolled.apply(lambda x: np.dot(x, weights) / sum(weights), raw=True)
        return rolled.mean()

    win_rate = sorted_df.groupby('TEAM_ABBREVIATION')['WL'].transform(team_win_rate)
    win_rate.index = pd.MultiIndex.from_arrays([sorted_df['GAME_ID'], sorted_df['TEAM_ABBREVIATION']])
    return win_rate


def lag_create(df, n_lag, weights = None):
    final_df = []
    win_rate = win_rate_create(df, n_lag, weights)

    for team in df['TEAM_ABBREVIATION'].unique():
        team_df = df[df['TEAM_ABBREVIATION'] == team].sort_values(by='GAME_DATE', ascending=True)
        #Identyfikatory zostają w wyniku - workflow dzieli dane chronologicznie po GAME_DATE
        not_lagged_df = team_df[['GAME_ID', 'GAME_DATE', 'TEAM_ABBREVIATION', 'MATCHUP', 'WL', 'HOME', 'SPREAD', 'SPREAD_WIN', 'REST_DAYS', 'ELO', 'ELO_OPP']].copy()

        #DIFF 
        own_wr = win_rate.reindex(pd.MultiIndex.from_arrays([team_df['GAME_ID'], team_df['TEAM_ABBREVIATION']])).values
        opp_wr = win_rate.reindex(pd.MultiIndex.from_arrays([team_df['GAME_ID'], team_df['MATCHUP']])).values
        not_lagged_df[f"DIFF"] = np.where(team_df['HOME'] == 1, own_wr - opp_wr, opp_wr - own_wr)

        if weights is not None:
            lagged_df = team_df.drop(columns=['WL', 'HOME', 'SPREAD', 'SPREAD_WIN', 'REST_DAYS', 
                                              'TEAM_ABBREVIATION', 'GAME_DATE', 'GAME_ID', 'MATCHUP', 
                                              'ELO', 'ELO_OPP']).shift(1).rolling(n_lag).apply(lambda x: np.dot(x, weights) / sum(weights), raw=True)
        else:
            lagged_df = team_df.drop(columns=['WL', 'HOME', 'SPREAD', 'SPREAD_WIN', 'REST_DAYS', 'TEAM_ABBREVIATION', 'GAME_DATE', 'GAME_ID', 'MATCHUP', 'ELO', 'ELO_OPP'])
            lagged_df = lagged_df.shift(1).rolling(n_lag).mean()

        lagged_df.columns = [f"{col}" for col in lagged_df.columns]
        final_team_df = pd.concat([not_lagged_df, lagged_df], axis=1).dropna()
        final_df.append(final_team_df)

    return pd.concat(final_df).reset_index(drop=True)
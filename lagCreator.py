import pandas as pd
import numpy as np

def win_rate_create(df, n_lag, lag_type):
    sorted_df = df.sort_values(by='GAME_DATE', ascending=True)

    #Odsetek wygranych z n_lag poprzednich meczów 
    def team_win_rate(wl):
        rolled = wl.shift(1).rolling(n_lag)
        if lag_type == "WeightLag":
            j = np.arange(1, n_lag + 1)
            weight = j / np.sum(j) #x[0] najstarsze, x[-1] najnowsze
            return rolled.apply(lambda x: np.dot(x, weight), raw=True)
        return rolled.mean()

    win_rate = sorted_df.groupby('TEAM_ABBREVIATION')['WL'].transform(team_win_rate)
    win_rate.index = pd.MultiIndex.from_arrays([sorted_df['GAME_ID'], sorted_df['TEAM_ABBREVIATION']])
    return win_rate


def lag_create(df, n_lag, lag_type):
    final_df = []
    win_rate = win_rate_create(df, n_lag, lag_type)

    for team in df['TEAM_ABBREVIATION'].unique():
        team_df = df[df['TEAM_ABBREVIATION'] == team].sort_values(by='GAME_DATE', ascending=True)
        #Identyfikatory zostają w wyniku - workflow dzieli dane chronologicznie po GAME_DATE
        not_lagged_df = team_df[['GAME_ID', 'GAME_DATE', 'TEAM_ABBREVIATION', 'MATCHUP', 'WL', 'HOME', 'SPREAD', 'SPREAD_WIN', 'REST_DAYS', 'ELO', 'ELO_OPP']].copy()

        #DIFF 
        own_wr = win_rate.reindex(pd.MultiIndex.from_arrays([team_df['GAME_ID'], team_df['TEAM_ABBREVIATION']])).values
        opp_wr = win_rate.reindex(pd.MultiIndex.from_arrays([team_df['GAME_ID'], team_df['MATCHUP']])).values
        not_lagged_df[f"DIFF"] = np.where(team_df['HOME'] == 1, own_wr - opp_wr, opp_wr - own_wr)

        lagged_df = team_df.drop(columns=['WL', 'HOME', 'SPREAD', 'SPREAD_WIN', 'REST_DAYS', 'TEAM_ABBREVIATION', 'GAME_DATE', 'GAME_ID', 'MATCHUP', 'ELO', 'ELO_OPP'])
        lagged_df = lagged_df.shift(1).rolling(n_lag)

        if lag_type == "WeightLag":
            j = np.arange(1, n_lag + 1)
            weight = j / np.sum(j) #x[0] najstarsze, x[-1] najnowsze
            lagged_df = lagged_df.apply(lambda x: np.dot(x, weight), raw=True)
        elif lag_type == "NormalLag":
            lagged_df = lagged_df.mean()
        else:
            raise ValueError("Nie istnieje podany typ lagu")
        
        lagged_df.columns = [f"{col}" for col in lagged_df.columns]
        final_team_df = pd.concat([not_lagged_df, lagged_df], axis=1).dropna()
        final_df.append(final_team_df)

    return pd.concat(final_df).reset_index(drop=True)
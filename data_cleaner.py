import pandas as pd
import numpy as np

def data_preprocessing(df):
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df.sort_values(by='GAME_DATE', ascending=True)

    spread_data = pd.read_csv("spread_data.csv")
    spread_data['game_date'] = pd.to_datetime(spread_data['game_date'])

    #Usuwanie niepotrzebnych kolumn
    df.drop(columns=['SEASON_ID', 'TEAM_ID', 'TEAM_NAME', 'MIN', 'VIDEO_AVAILABLE'], inplace=True)

    #Zindeksowanie kolumny game_id
    df['GAME_ID'] = df['GAME_ID'].astype(int)
    df.reset_index().set_index("GAME_ID", inplace=True)

    #Zmiana kolumny MATCHUP na nazwę przeciwnika
    df['HOME'] = df['MATCHUP'].apply(lambda x: 1 if x.split(' ')[1] == 'vs.' else 0)
    df['MATCHUP'] = df['MATCHUP'].apply(lambda x: x.split(' ')[-1])


    #Dodanie kolumny ze spreadem
    merged_df = pd.merge(df, spread_data, how='left', left_on=['GAME_DATE', "TEAM_ABBREVIATION", "MATCHUP"], right_on=['game_date', 'home_team_name', 'away_team_name'])
    merged_df.drop(columns=['game_date', 'Unnamed: 0', 'home_team_name', 'away_team_name'], inplace=True)
    merged_df = pd.merge(merged_df, spread_data, how='left', left_on=['GAME_DATE', "TEAM_ABBREVIATION", "MATCHUP"], right_on=['game_date', 'away_team_name', 'home_team_name'])
    merged_df.drop(columns=['game_date', 'Unnamed: 0', 'home_team_name', 'away_team_name'], inplace=True)
    merged_df['home_team_spread'] = merged_df['home_team_spread_x'].combine_first(merged_df['home_team_spread_y'])
    merged_df.drop(columns=['home_team_spread_x', 'home_team_spread_y'], inplace=True)


    #Dodanie kolumny ze spreadem w zależności od tego czy drużyna gra u siebie czy na wyjeździe
    merged_df['SPREAD'] = merged_df['home_team_spread'].where(
        merged_df['HOME'] == 1,
        -merged_df['home_team_spread']
    )

    merged_df.drop(columns=['home_team_spread'], inplace=True)

    #Dodanie kolumny informującej czy drużyna wygrała z uwzględnieniem spreadu (1 - wygrała, 0 - przegrała)
    merged_df["SPREAD_WIN"] = (merged_df["PLUS_MINUS"] + merged_df["SPREAD"] > 0).astype(int)

    #Zamiana kolumny WL na wartości 1/0
    merged_df['WL'] = (merged_df['WL'] == 'W').astype(int)

    #Dni odpoczynku
    merged_df['REST_DAYS'] = merged_df.groupby('TEAM_ABBREVIATION')['GAME_DATE'].diff().dt.days.fillna(0).astype(int)
    merged_df["REST_DAYS"] = merged_df["REST_DAYS"].clip(lower=0, upper=5)

    #Statystyki rywala z tego samego meczu 
    opp_dreb = merged_df.groupby('GAME_ID')['DREB'].transform('sum') - merged_df['DREB']

    #Four Factors
    merged_df['EFG_PCT'] = (merged_df['FGM'] + 0.5 * merged_df['FG3M']) / merged_df['FGA'] * 100
    merged_df['TOV_PCT'] = merged_df['TOV'] / (merged_df['FGA'] + 0.44 * merged_df['FTA'] + merged_df['TOV']) * 100
    merged_df['OREB_PCT'] = merged_df['OREB'] / (merged_df['OREB'] + opp_dreb) * 100
    merged_df['FT_RATE'] = merged_df['FTA'] / merged_df['FGA'] * 100

    #True Shooting %
    merged_df['TS_PCT'] = merged_df['PTS'] / (2 * (merged_df['FGA'] + 0.44 * merged_df['FTA'])) * 100 

    merged_df['FG_PCT'] = merged_df['FG_PCT'] * 100
    merged_df['FG3_PCT'] = merged_df['FG3_PCT'] * 100
    merged_df['FT_PCT'] = merged_df['FT_PCT'] * 100
    
    return merged_df

start_elo = 1500
mean_elo = 1505
home_advantage = 100
K = 20

class EloRating:
    def __init__(self, start_elo=start_elo, mean_elo=mean_elo, home_advantage=home_advantage, K=K):
        self.start_elo = start_elo
        self.mean_elo = mean_elo
        self.home_advantage = home_advantage
        self.K = K

    def calculate_K(self, mov, elo_diff_winner):
        return self.K * (mov + 3) ** 0.8 / (7.5 + 0.006 * elo_diff_winner)

    def new_season(self, elo):
        return 0.75 * elo + 0.25 * self.mean_elo

    def compute_elo(self, df):
        out = df.copy()
        work = out.sort_values(["GAME_DATE"]).reset_index(drop=True)
        season_col = None

        if season_col is None:
            season = (work["GAME_DATE"].diff().dt.days > 60).cumsum()
        else:
            season = work[season_col]

        game_id = work["GAME_ID"]
        team = work["TEAM_ABBREVIATION"]
        points = work["PTS"]
        is_home = work["HOME"]
        rows_by_game = work.groupby("GAME_ID").indices

        n = len(work)
        elo = np.zeros(n)
        elo_opp = np.zeros(n)

        ratings = {}
        ids = set()
        prev_season = None

        for i in range(n):
            gameid = game_id[i]
            if gameid in ids:
                continue
            ix = rows_by_game[gameid]
            h, a = (ix[0], ix[1]) if is_home[ix[0]] else (ix[1], ix[0])

            if prev_season is not None and season[i] != prev_season:
                ratings = {t: self.new_season(r) for t, r in ratings.items()}
            prev_season = season[i]

            home_elo = ratings.get(team[h], self.start_elo)
            away_elo = ratings.get(team[a], self.start_elo)
            home_adj = home_elo + self.home_advantage

            E_home = 1 / (1 + 10 ** ((away_elo - home_adj) / 400))
            E_away = 1 - E_home

            home_won = points[h] > points[a]
            result_home, result_away = (1, 0) if home_won else (0, 1)

            elo_diff_winner = (home_adj - away_elo) if home_won else (away_elo - home_adj)
            K = self.calculate_K(abs(points[h] - points[a]), elo_diff_winner)

            # stan sprzed meczu zapisany w obu wierszach
            elo[h], elo_opp[h] = home_elo, away_elo
            elo[a], elo_opp[a] = away_elo, home_elo

            ratings[team[h]] = home_elo + K * (result_home - E_home)
            ratings[team[a]] = away_elo + K * (result_away - E_away)
            ids.add(gameid)

        work["ELO"] = elo
        work["ELO_OPP"] = elo_opp

        return work
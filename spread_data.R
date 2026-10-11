library(hoopR)
library(dplyr)

# Pobierz dane NBA z sezonu 2025/26
nba <- load_nba_pbp(seasons = 2026)

# Znajdź pierwszy mecz, dla którego dostępny jest spread
example_game <- nba %>%
  filter(game_spread_available == TRUE) %>%
  select(
    game_id,
    game_date,
    home_team_spread
  ) %>%
  distinct(game_id, .keep_all = TRUE) %>%
  arrange(game_date) %>%
  filter(game_date <= "2026-04-12") 

example_game["home_team_spread"] <- example_game["home_team_spread"] * (-1)
example_game['game_id'] <- 22500000 + seq(1, dim(example_game)[1])
print(example_game)

write.csv(example_game, "C:/Users/pkarw/OneDrive/Pulpit/Inzynierka/spread_data.csv")
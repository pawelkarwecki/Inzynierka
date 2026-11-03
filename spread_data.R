library(hoopR)
library(dplyr)

# Pobierz dane NBA z sezonu 2025/26
nba <- load_nba_pbp(seasons = 2026)

# Skróty drużyn w ESPN, które różnią się od skrótów w NBA API
skroty_nba <- c(GS = "GSW", NO = "NOP", NY = "NYK", SA = "SAS", UTAH = "UTA", WSH = "WAS")

# Jeden wiersz na mecz sezonu zasadniczego, dla którego dostępny jest spread
mecze <- nba %>%
  filter(game_spread_available == TRUE) %>%
  distinct(game_id, .keep_all = TRUE) %>%
  filter(game_date <= "2026-04-12") %>%
  mutate(home_team_spread = home_team_spread * (-1))

# Jeden wiersz na drużynę w meczu - spread z perspektywy tej drużyny.
# Mecze łączymy z danymi NBA po dacie i drużynie, bo ID meczów z ESPN i NBA się nie pokrywają
spread_data <- bind_rows(
  mecze %>% transmute(GAME_DATE = game_date, TEAM_ABBREVIATION = recode(home_team_abbrev, !!!skroty_nba), SPREAD = home_team_spread),
  mecze %>% transmute(GAME_DATE = game_date, TEAM_ABBREVIATION = recode(away_team_abbrev, !!!skroty_nba), SPREAD = -home_team_spread)
) %>%
  arrange(GAME_DATE, TEAM_ABBREVIATION)

print(spread_data)

write.csv(spread_data, "spread_data.csv", row.names = FALSE)

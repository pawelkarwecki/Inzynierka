library(hoopR)
library(dplyr)

# Pobierz dane NBA z sezonu 2025/26
nba <- load_nba_pbp(seasons = 2026)

team_abbrev <- c(
  "Oklahoma City" = "OKC",
  "Los Angeles"   = "LAL",
  "New York"      = "NYK",
  "Dallas"        = "DAL",
  "Charlotte"     = "CHA",
  "Orlando"       = "ORL",
  "Atlanta"       = "ATL",
  "Boston"        = "BOS",
  "Chicago"       = "CHI",
  "Memphis"       = "MEM",
  "Milwaukee"     = "MIL",
  "Utah"          = "UTA",
  "Phoenix"       = "PHX",
  "Portland"      = "POR",
  "Indiana"       = "IND",
  "Golden State"  = "GSW",
  "Brooklyn"      = "BKN",
  "Toronto"       = "TOR",
  "Houston"       = "HOU",
  "New Orleans"   = "NOP",
  "Sacramento"    = "SAC",
  "LA"            = "LAC",
  "Philadelphia"  = "PHI",
  "Denver"        = "DEN",
  "San Antonio"   = "SAS",
  "Detroit"       = "DET",
  "Cleveland"     = "CLE",
  "Miami"         = "MIA",
  "Washington"    = "WAS",
  "Minnesota"     = "MIN"
)


games <- nba %>%
  filter(game_spread_available == TRUE) %>%
  distinct(game_id, .keep_all = TRUE) %>%
  mutate(
  home_team_name = unname(team_abbrev[home_team_name]),
  away_team_name = unname(team_abbrev[away_team_name]),
  home_team_spread = -home_team_spread,
  ) %>%
  select(
    game_date,
    home_team_name,
    away_team_name,
    home_team_spread
  ) %>%
  filter(game_date <= as.Date("2026-04-12", "%Y-%m-%d")) %>%
  arrange(game_date)

games <- as.data.frame(games)

games[nrow(games)[1] + 1, ] <- c(as.Date("2026-01-20"), "CHI", "LAC", -2.5)
games <- games[games$game_date != "2025-12-16", ]

write.csv(games, "C:/Users/pkarw/OneDrive/Pulpit/Inzynierka/spread_data.csv")


#Okazało się, że brakuje danych dla jednego meczu z 2026-01-20: poniższy kod to znalezienie spreada dla tego meczu
length(unique(games$home_team_name))
dim(unique(games))[1]
dim(games)[1]
games %>% filter(game_date == "2026-01-20")

sched <- load_nba_schedule(seasons = 2026)
sched %>%
  filter(game_date >= as.Date("2026-01-18"), game_date <= as.Date("2026-01-22"),
         home_abbreviation %in% c("CHI", "LAC") | away_abbreviation %in% c("CHI", "LAC")) %>%
  select(game_id, game_date, home_abbreviation, away_abbreviation)


bet <- espn_nba_betting(401810469)
bet$pickcenter

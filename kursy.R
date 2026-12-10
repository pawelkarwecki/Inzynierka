library(hoopR)
library(dplyr)
library(lubridate)

sched <- load_nba_schedule(seasons = 2026)

espn_to_std <- c(
  "GS"   = "GSW",
  "NY"   = "NYK",
  "NO"   = "NOP",
  "SA"   = "SAS",
  "WSH"  = "WAS",
  "UTAH" = "UTA"
)


# 2. Wybierz mecz i pobierz jego game_id
games <- sched |>
  filter(game_date >= as.Date("2025-11-13"), game_date <= as.Date("2026-04-09"))


game.ids <- games$game_id

ramka.kursy <- data.frame("GAME_DATE" = character(0),
                          "TEAM_ABBREVIATION"	= character(0),
                          "MATCHUP" = character(0),
                          "KURS_H" = numeric(0),
                          "KURS_A" = numeric(0))

# 3. Pobierz dane bukmacherskie
n <- length(game.ids)
for (i in 1:n) {
  betting <- tryCatch(
    suppressMessages(espn_nba_betting(game_id = game.ids[i])),
    error = function(e) NULL
  )
  pc <- if (is.null(betting)) NULL else betting$pickcenter
  
  # zawsze dokładnie jedna wartość: pierwsza dostępna albo NA
  home.ml <- if (!is.null(pc) && "home_team_odds_money_line" %in% names(pc)) pc$home_team_odds_money_line[1] else NA
  away.ml <- if (!is.null(pc) && "away_team_odds_money_line" %in% names(pc)) pc$away_team_odds_money_line[1] else NA
  
  ramka.kursy[nrow(ramka.kursy) + 1, ] <- c(games$date[i],
                                            games$home_abbreviation[i],
                                            games$away_abbreviation[i],
                                            home.ml,
                                            away.ml)
}

ramka.kursy$GAME_DATE <- as_date(with_tz(ymd_hm(ramka.kursy$GAME_DATE), "America/New_York"))
ramka.kursy$KURS_H <- as.numeric(ramka.kursy$KURS_H)
ramka.kursy$KURS_A <- as.numeric(ramka.kursy$KURS_A)
ramka.kursy$KURS_H <- ifelse(ramka.kursy$KURS_H < 0, round(1 + 100 / abs(ramka.kursy$KURS_H), 2), round(1 + ramka.kursy$KURS_H / 100, 2))
ramka.kursy$KURS_A <- ifelse(ramka.kursy$KURS_A < 0, round(1 + 100 / abs(ramka.kursy$KURS_A), 2), round(1 + ramka.kursy$KURS_A / 100, 2))
ramka.kursy <- ramka.kursy %>% filter(!is.na(KURS_H)) %>% mutate(
  home_team_name = unname(espn_to_std[TEAM_ABBREVIATION]),
  away_team_name = unname(espn_to_std[MATCHUP]))
ramka.kursy$TEAM_ABBREVIATION <- ifelse(is.na(ramka.kursy$home_team_name), ramka.kursy$TEAM_ABBREVIATION, ramka.kursy$home_team_name)
ramka.kursy$MATCHUP <- ifelse(is.na(ramka.kursy$away_team_name), ramka.kursy$MATCHUP, ramka.kursy$away_team_name)

ramka.kursy$KURS_H <- round(ramka.kursy$KURS_H, 2)
ramka.kursy$KURS_A <- round(ramka.kursy$KURS_A, 2)
ramka.kursy <- ramka.kursy %>% select(-c(home_team_name, away_team_name))
write.csv(ramka.kursy, "C:/Users/pkarw/OneDrive/Pulpit/Inzynierka/kursy.csv")

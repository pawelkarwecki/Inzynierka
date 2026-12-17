# Predykcja wyników spotkań NBA w sezonie 2025/26

Repozytorium zawiera kod, dane i wyniki do projektu inżynierskiego, w którym przewidujemy, czy mecz NBA wygrają gospodarze. Porównujemy sześć klasyfikatorów (KNN, SVM, regresja logistyczna, SGB, XGBoost, Random Forest), trzy warianty przygotowania danych (MinMax + NormalLag, MinMax + WeightLag, Standard + NormalLag), kilka metod selekcji cech i strojenie hiperparametrów w Optunie.

Projekt był uruchamiany na Pythonie 3.12. Biblioteki instaluje się poleceniem:

```
pip install -r requirements.txt
```

Skrypty R wymagają pakietów hoopR, dplyr i lubridate.

## Opis plików

### Skrypty Python

- `data_cleaner.py` - czyści surowe dane z nba_api, dokleja spread, liczy cechy pochodne (HOME, REST_DAYS, EFG_PCT, TOV_PCT, OREB_PCT, FT_RATE, TS_PCT). Zawiera też klasę `EloRating`, która wyznacza ranking Elo drużyn przed każdym meczem.
- `lagCreator.py` - tworzy cechy historyczne, czyli średnie ze statystyk z ostatnich k meczów drużyny. Obsługuje średnią zwykłą (NormalLag) i ważoną (WeightLag).
- `pipeline.py` - główny moduł eksperymentu. Łączy wiersze gospodarzy i gości w jeden wiersz na mecz, dzieli dane na zbiór uczący i testowy, buduje chronologiczną walidację krzyżową (20 foldów) i trenuje modele przez przeszukiwanie siatki albo przez Optunę.
- `rank_lag.py` - wybiera najlepszą długość lagu na podstawie rang czterech metryk z walidacji. Jeśli dwa lagi mają taki sam wynik, rozstrzyga remis porównując je na pojedynczych foldach.
- `feature_ranking.py` - funkcje do selekcji cech: wbudowana ważność cech, selekcja krokowa w przód, Boruta oraz ranking łączący te trzy metody głosowaniem.
- `feature_lag_comp.py` - dla wybranego lagu uruchamia wszystkie metody selekcji cech, zapisuje wybrane zestawy, a potem stroi w Optunie każdą parę (model, zestaw cech) i zapisuje wyniki.

### Skrypty R

- `spread_data.R` - pobiera z pakietu hoopR linie bukmacherskie (spread) dla meczów sezonu 2025/26 i zapisuje je do `spread_data.csv`. Na końcu jest kod, którym ręcznie uzupełniliśmy brakujący mecz z 20.01.2026.
- `kursy.R` - pobiera kursy DraftKings (moneyline) przez funkcję `espn_nba_betting`, zamienia je na kursy dziesiętne i zapisuje do `kursy.csv`.

Oba skrypty zapisują plik pod ścieżką bezwzględną z komputera autora, więc przed uruchomieniem trzeba ją zmienić.

### Notatniki Jupyter

- `EDA.ipynb` - pobiera dane z nba_api dla sezonów 2022/23 do 2025/26, czyści je i liczy Elo, a potem przeprowadza analizę eksploracyjną (histogramy, wykresy pudełkowe, korelacje, VIF, wartości odstające). Na końcu jest podsumowanie, które cechy odrzucamy.
- `Analiza_workflow_I.ipynb` - tworzy `dane_trening.csv`, trenuje modele bazowe dla lagów od 2 do 10 we wszystkich trzech wariantach i wybiera najlepszy lag. Tu powstają tabele 5.1 do 5.3 i wykresy metryk w zależności od lagu.
- `Analiza_workflow_II.ipynb` - uruchamia selekcję cech i strojenie w Optunie dla wybranych lagów, a następnie analizuje wyniki: najczęściej wybierane cechy, najlepsze modele, wykresy pudełkowe, testy Wilcoxona i weryfikację na rynku bukmacherskim (ROI). Rozdział 4 notatnika dodatkowo stroi modele na wszystkich cechach, bez selekcji.

### Dane

- `zbior_danych.csv` - pełny zbiór po czyszczeniu, z sezonów 2022/23 do 2025/26. Starsze sezony służą tylko do policzenia rankingu Elo, dlatego braki w kolumnie SPREAD dla tych sezonów nie mają znaczenia.
- `dane_analiza.csv` - sam sezon 2025/26 (2460 wierszy, po jednym na drużynę w meczu, 36 kolumn). Na nim robiona jest analiza eksploracyjna.
- `dane_trening.csv` - to samo co `dane_analiza.csv`, ale bez dwóch ostatnich meczów każdej drużyny (2400 wierszy). To wejście do całego eksperymentu.
- `spread_data.csv` - spread dla każdego meczu sezonu 2025/26 z perspektywy gospodarzy.
- `kursy.csv` - kursy dziesiętne na gospodarzy i gości, używane w analizie ROI.

### Wyniki

- `final_results_NormalLag_MinMax.csv`, `final_results_WeightLag_MinMax.csv`, `final_results_NormalLag_Standard.csv` - wyniki modeli bazowych (6 modeli razy 9 lagów) z najlepszymi parametrami z siatki, metrykami z walidacji i metrykami na zbiorze testowym.
- `models/` - zapisane modele bazowe w plikach joblib. Foldery `MinMax` i `Standard` dotyczą wariantu NormalLag, a `WeightLag/MinMax` wariantu z lagiem ważonym. Podfoldery `Optuna` zawierają modele strojone na wszystkich cechach, bez selekcji.
- `models_optuna_features_accuracy/` - wyniki drugiego przejścia, osobno dla każdego wariantu. W każdym folderze są pliki `feature_ranking.csv` (ranking cech z głosowania), `selected_features.csv` (cechy wybrane przez każdą metodę dla każdego modelu), `optuna_results.csv` (metryki modeli po strojeniu, z tego pliku pochodzą tabele 5.6 do 5.9) oraz modele joblib w podfolderach nazwanych od metody selekcji.

Każdy plik joblib to słownik z modelem, dopasowanym skalerem, parametrami, metrykami z każdego foldu walidacji i metrykami z bloków zbioru testowego.

### Pozostałe

- `requirements.txt` - lista bibliotek Pythona z wersjami.
- `__pycache__/` i `.Rhistory` to pliki generowane automatycznie i można je pominąć.

## W jakiej kolejności to sprawdzać

1. `EDA.ipynb` - najpierw warto zobaczyć, skąd są dane i dlaczego część cech odrzuciliśmy. Przy czytaniu dobrze mieć otwarty `data_cleaner.py`, bo pierwsza komórka z niego korzysta. Pierwszej komórki nie trzeba uruchamiać, bo pobiera dane z API i nadpisuje pliki CSV.
2. `lagCreator.py` i `pipeline.py` - tu jest cała logika budowy cech, podziału danych, walidacji krzyżowej i trenowania. To najważniejsze pliki do sprawdzenia poprawności metody (np. czy nie ma wycieku informacji z przyszłości).
3. `rank_lag.py`, a potem `Analiza_workflow_I.ipynb` - sposób wyboru lagu i wyniki modeli bazowych. Wyniki można porównać z plikami `final_results_*.csv`.
4. `feature_ranking.py` i `feature_lag_comp.py` - selekcja cech i strojenie w Optunie.
5. `Analiza_workflow_II.ipynb` razem z folderem `models_optuna_features_accuracy/` - wyniki po strojeniu, testy statystyczne i analiza ROI. Liczby z tabel w prezentacji można sprawdzić bezpośrednio w plikach `optuna_results.csv`.
6. Na koniec `spread_data.R` i `kursy.R`, jeśli ktoś chce sprawdzić, skąd pochodzą spread i kursy.

Pełne przeliczenie wszystkiego od zera trwa długo (każde badanie Optuny to 2000 treningów), dlatego do sprawdzenia wyników wystarczą zapisane pliki CSV i modele joblib.

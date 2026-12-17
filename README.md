# Predykcja wyników spotkań NBA w sezonie 2025/26

Repozytorium zawiera kod, dane i wyniki do projektu inżynierskiego, w którym przewidujemy, czy mecz NBA wygrają gospodarze. Porównujemy sześć klasyfikatorów (KNN, SVM, regresja logistyczna, SGB, XGBoost, Random Forest), trzy warianty przygotowania danych (MinMax + NormalLag, MinMax + WeightLag, Standard + NormalLag), kilka metod selekcji cech i strojenie hiperparametrów w Optunie.

Projekt był uruchamiany na Pythonie 3.12. Biblioteki instaluje się poleceniem:

```
pip install -r requirements.txt
```

Skrypty R wymagają pakietów hoopR, dplyr i lubridate.

## Opis plików

### Skrypty Python

- `data_cleaner.py` - czyści surowe dane z nba_api, dokleja spread i liczy cechy pochodne (HOME, REST_DAYS, EFG_PCT, TOV_PCT, OREB_PCT, FT_RATE, TS_PCT). Jest tu też klasa `EloRating`, która liczy ranking Elo drużyn przed każdym meczem. 
- `lagCreator.py` - tworzy cechy historyczne, czyli średnie ze statystyk z ostatnich k meczów drużyny, zwykłe (NormalLag) albo ważone (WeightLag). Dane są przesuwane o jeden mecz, więc bieżące spotkanie nigdy nie wchodzi do własnej średniej.
- `pipeline.py` - najważniejszy plik w projekcie. Zamienia dane na układ jeden wiersz = jeden mecz (kolumny gości dostają przyrostek `_OPP`), dzieli je na zbiór uczący (13.11.2025 do 08.02.2026) i testowy (od 09.02.2026) oraz buduje walidację krzyżową z zachowaniem kolejności meczów (21 bloków, 20 foldów). W funkcji `model_train` są oba sposoby trenowania: przeszukiwanie siatki dla modeli bazowych i Optuna w drugim przejściu. Skaler jest zawsze dopasowywany tylko do części uczącej, a dla SVM AUC liczymy z funkcji decyzyjnej, bo model nie zwraca prawdopodobieństw.
- `rank_lag.py` - wybiera długość lagu. Dla każdego modelu lagi dostają rangi według czterech metryk z wagami 0,4 / 0,3 / 0,15 / 0,15, potem rangi są sumowane po wszystkich modelach. Przy remisie lagi są porównywane parami na poziomie pojedynczych foldów.
- `feature_ranking.py` - funkcje do selekcji cech (ważność cech, selekcja krokowa w przód, Boruta) i ranking, który łączy te trzy metody głosowaniem. Funkcja `feature_ranking` na samym dole to starsza wersja i notatniki z niej nie korzystają.
- `feature_lag_comp.py` - spina cały drugi etap dla jednego wariantu. Wczytuje modele bazowe dla wybranego lagu, puszcza na nich selekcję cech, zapisuje wybrane zestawy, a potem dla każdej pary (model, zestaw cech) robi badanie Optuny na 100 prób.

### Skrypty R

- `spread_data.R` - pobiera z hoopR spread dla meczów sezonu 2025/26 i zapisuje go do `spread_data.csv`. Jednego meczu (20.01.2026) brakowało w danych, więc na końcu skryptu jest kod, którym go znaleźliśmy i dopisaliśmy ręcznie.
- `kursy.R` - pobiera kursy DraftKings przez `espn_nba_betting` i zamienia je z amerykańskich na dziesiętne.

Oba skrypty zapisują wynik pod ścieżką bezwzględną z komputera autora, więc przed uruchomieniem trzeba ją zmienić.

### Notatniki Jupyter

- `EDA.ipynb` - od tego notatnika zaczyna się cały projekt. Pierwsza komórka pobiera dane z nba_api dla sezonów 2022/23 do 2025/26, czyści je przez `data_cleaner.py` i zapisuje pliki CSV. Reszta to analiza eksploracyjna (histogramy, wykresy pudełkowe, korelacje, VIF, wartości odstające), a na końcu jest podsumowanie, które cechy odrzucamy i dlaczego.
- `Analiza_workflow_I.ipynb` - tworzy `dane_trening.csv`, trenuje modele bazowe dla lagów od 2 do 10 we wszystkich trzech wariantach i wybiera najlepszy lag. Stąd pochodzą tabele 5.1 do 5.3 i wykresy metryk w zależności od lagu.
- `Analiza_workflow_II.ipynb` - najdłuższy notatnik. W pierwszych trzech rozdziałach uruchamia `feature_lag_comp.py` dla każdego wariantu, a czwarty dodatkowo stroi modele na wszystkich cechach, bez selekcji. Dalej są wyniki: najczęściej wybierane cechy, najlepsze modele, wykresy pudełkowe, testy Wilcoxona i na końcu sprawdzenie najlepszego modelu na kursach bukmacherskich (ROI).

### Dane

- `zbior_danych.csv` - pełny zbiór po czyszczeniu, z sezonów 2022/23 do 2025/26. Starsze sezony są potrzebne tylko do policzenia Elo, dlatego nie mają spreadu i nie przeszkadza to w niczym.
- `dane_analiza.csv` - sam sezon 2025/26, 2460 wierszy (każdy mecz dwa razy, raz z perspektywy każdej drużyny) i 36 kolumn.
- `dane_trening.csv` - to samo co wyżej, tylko bez dwóch ostatnich meczów każdej drużyny, bo pod koniec sezonu drużyny często oszczędzają zawodników. To jest wejście do całego eksperymentu.
- `spread_data.csv` - spread z perspektywy gospodarzy.
- `kursy.csv` - kursy dziesiętne na gospodarzy i gości.

### Wyniki

- `final_results_NormalLag_MinMax.csv`, `final_results_WeightLag_MinMax.csv`, `final_results_NormalLag_Standard.csv` - wyniki modeli bazowych, po 54 wiersze (6 modeli razy 9 lagów).
- `models/` - modele bazowe zapisane w plikach joblib. Nazwy folderów mogą trochę mylić: `MinMax` i `Standard` to wariant NormalLag, a lag ważony jest w osobnym folderze `WeightLag/MinMax`. W podfolderach `Optuna` są modele strojone na wszystkich cechach, bez selekcji.
- `models_optuna_features_accuracy/` - wyniki drugiego przejścia, osobny folder dla każdego wariantu. Najważniejszy jest `optuna_results.csv`, z którego pochodzą tabele 5.6 do 5.9. Obok leżą `selected_features.csv` (jakie cechy wybrała każda metoda dla każdego modelu), `feature_ranking.csv` (wynik głosowania) i modele joblib w podfolderach nazwanych od metody selekcji.

Każdy plik joblib to słownik, w którym oprócz samego modelu jest dopasowany skaler, parametry, metryki z każdego foldu walidacji i metryki z bloków zbioru testowego. Z metryk z foldów korzystają testy Wilcoxona.

### Pozostałe

- `requirements.txt` - lista bibliotek z wersjami.

## W jakiej kolejności to sprawdzać

1. `EDA.ipynb`, żeby zobaczyć, skąd są dane i dlaczego część cech odrzuciliśmy. Dobrze mieć przy tym otwarty `data_cleaner.py`. Pierwszej komórki lepiej nie uruchamiać, bo pobiera wszystko od nowa z API i nadpisuje pliki CSV.
2. `lagCreator.py` i `pipeline.py`. Tu jest cała logika budowy cech, podziału danych, walidacji krzyżowej i trenowania, więc jeśli ktoś chce sprawdzić, czy nigdzie nie ma wycieku informacji z przyszłości, to właśnie tutaj.
3. `rank_lag.py` i `Analiza_workflow_I.ipynb`, czyli modele bazowe i wybór lagu.
4. `feature_ranking.py` i `feature_lag_comp.py`.
5. `Analiza_workflow_II.ipynb` razem z folderem `models_optuna_features_accuracy/`. Liczby z tabel w prezentacji najłatwiej sprawdzić bezpośrednio w plikach `optuna_results.csv`.
6. Skrypty R, jeśli ktoś chce wiedzieć, skąd dokładnie są spread i kursy.

Przeliczenie wszystkiego od zera trwa bardzo długo (każde badanie Optuny to 2000 treningów modelu), ale do sprawdzenia wyników wystarczą zapisane pliki CSV i modele joblib.

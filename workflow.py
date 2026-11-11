"""Workflow: dane -> lagi -> podział chronologiczny -> MinMax -> tuning Optuną -> wytrenowany model.

Wszystkie parametry (sezon, lagi, cechy, modele i ich przestrzenie przeszukiwania) są w config.yml.

    python workflow.py                                   # wszystkie modele x wszystkie lagi z configu
    python workflow.py --models xgboost knn --lags 4 6   # tylko wybrane
    python workflow.py --trials 5                        # szybki test
    python workflow.py --config inny.yml

Wyniki trafiają do results/<name>/:
    <model>_lag<n>.json         metryki CV i testowe, oba baseline'y, najlepsze hiperparametry, wyniki na foldach
    <model>_lag<n>.joblib       wytrenowany pipeline (MinMaxScaler + model)
    <model>_lag<n>_trials.csv   cała historia prób Optuny
    results.csv                 zbiorcza tabela ze wszystkich plików .json
    config.yml                  kopia użytej konfiguracji
"""
import argparse
import contextlib
import importlib
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
import yaml
from sklearn.metrics import get_scorer
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

import data_cleaner
import lagCreator

ROOT = Path(__file__).parent
METRICS = ['accuracy', 'roc_auc']
OUTCOMES = {'WL', 'SPREAD_WIN'}  # znane dopiero po meczu - jako cechy byłyby wyciekiem danych

optuna.logging.set_verbosity(optuna.logging.WARNING)


def load_config(path=ROOT / 'config.yml'):
    return yaml.safe_load(Path(path).read_text(encoding='utf-8'))


def load_data(cfg):
    """Surowe logi z NBA API (z cache'u, jeśli jest) -> data_cleaner -> ELO -> wiersze wybranego sezonu."""
    cache = ROOT / cfg['cache']
    if not cache.exists():
        from nba_api.stats.endpoints import leaguegamelog, teamgamelogs
        logs = pd.concat([leaguegamelog.LeagueGameLog(season=s, season_type_all_star='Regular Season').get_data_frames()[0]
                          for s in cfg['seasons']])
        poss = pd.concat([teamgamelogs.TeamGameLogs(season_nullable=s, season_type_nullable='Regular Season',
                                                    measure_type_player_game_logs_nullable='Advanced')
                          .get_data_frames()[0][['GAME_ID', 'TEAM_ID', 'POSS']] for s in cfg['seasons']])
        cache.parent.mkdir(parents=True, exist_ok=True)
        logs.merge(poss, on=['GAME_ID', 'TEAM_ID'], how='left', validate='one_to_one').to_csv(cache, index=False)
    with contextlib.chdir(ROOT):  # data_cleaner czyta spread_data.csv ścieżką względną
        dane = data_cleaner.EloRating().compute_elo(data_cleaner.data_preprocessing(pd.read_csv(cache)))
    start = pd.Timestamp(f"{cfg['season'][:4]}-09-01")
    return dane[(dane['GAME_DATE'] >= start) & (dane['GAME_DATE'] < start + pd.DateOffset(years=1))]


def make_dataset(dane, cfg, lag):
    """Lagi + chronologiczny podział na (train, test); oba wiersze meczu są zawsze po tej samej stronie."""
    weights = list(range(1, lag + 1)) if cfg['lag_weights'] == 'linear' else None
    df = lagCreator.lag_create(dane, lag, weights).sort_values(['GAME_DATE', 'GAME_ID'], ignore_index=True)
    # granica liczona na całym sezonie (przed lagami), więc zbiór testowy jest ten sam dla każdego lagu
    cutoff = dane['GAME_DATE'].sort_values().iloc[int(len(dane) * (1 - cfg['test_size']))]
    train, test = df[df['GAME_DATE'] < cutoff], df[df['GAME_DATE'] >= cutoff]
    assert len(train) and len(test), f"pusty zbiór dla sezonu {cfg['season']} - czy spread_data.csv obejmuje ten sezon?"
    return train, test


def time_folds(dates, n_splits):
    """Expanding window po unikalnych datach: uczymy na przeszłości, walidujemy na kolejnym okresie."""
    days = np.sort(dates.unique())
    for tr, va in TimeSeriesSplit(n_splits).split(days):
        yield np.flatnonzero(dates.isin(days[tr])), np.flatnonzero(dates.isin(days[va]))


def build(spec, params, seed):
    """Pipeline MinMaxScaler + model: skaler widzi tylko te dane, na których wołamy fit (żadnego wycieku z walidacji)."""
    module, _, name = spec['class'].rpartition('.')
    cls = getattr(importlib.import_module(module), name)
    kwargs = {**spec.get('fixed', {}), **params}
    if 'random_state' in cls().get_params():
        kwargs.setdefault('random_state', seed)
    return make_pipeline(MinMaxScaler(), cls(**kwargs))


def run(cfg, dane, model_name, lag):
    """Tuning i trening jednego modelu dla jednego lagu. Zwraca (wytrenowany pipeline, słownik z wynikami)."""
    spec, target, seed = cfg['models'][model_name], cfg['target'], cfg['seed']
    features = cfg['feature_sets'][cfg['features']]
    assert not OUTCOMES & set(features), f'wyciek danych - w cechach jest wynik meczu: {OUTCOMES & set(features)}'

    train, test = make_dataset(dane, cfg, lag)
    X, y = train[features], train[target]
    folds = list(time_folds(train['GAME_DATE'], cfg['n_splits']))
    assert all(train['GAME_DATE'].iloc[tr].max() < train['GAME_DATE'].iloc[va].min() for tr, va in folds), \
        'fold walidacyjny musi być późniejszy niż treningowy'

    def objective(trial):
        params = {name: getattr(trial, f"suggest_{s['type']}")(name, **{k: v for k, v in s.items() if k != 'type'})
                  for name, s in spec.get('search', {}).items()}
        cv = cross_validate(build(spec, params, seed), X, y, cv=folds, scoring=METRICS, error_score='raise')
        for m in METRICS:
            trial.set_user_attr(m, cv[f'test_{m}'].tolist())
        return cv[f"test_{cfg['metric']}"].mean()

    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=cfg['n_trials'], show_progress_bar=True)

    model = build(spec, study.best_params, seed).fit(X, y)
    cv_folds = study.best_trial.user_attrs
    result = {
        'model': model_name, 'lag': lag, 'n_train': len(train), 'n_test': len(test),
        **{f'cv_{m}': float(np.mean(cv_folds[m])) for m in METRICS},
        **{f'test_{m}': float(get_scorer(m)(model, test[features], test[target])) for m in METRICS},
        'baseline_home': float((test['HOME'] == test[target]).mean()),  # trafność "zawsze wygrywa gospodarz"
        'baseline_spread': float(((test['SPREAD'] < 0) == test[target]).mean()),  # "wygrywa faworyt bukmachera"
        'params': study.best_params,
        **{f'folds_{m}': cv_folds[m] for m in METRICS},
    }

    out = ROOT / 'results' / cfg['name']
    out.mkdir(parents=True, exist_ok=True)
    stem = f'{model_name}_lag{lag}'
    joblib.dump(model, out / f'{stem}.joblib', compress=3)
    study.trials_dataframe().to_csv(out / f'{stem}_trials.csv', index=False)
    (out / f'{stem}.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return model, result


def summary(cfg):
    """Zbiera wszystkie <model>_lag<n>.json eksperymentu do results.csv, od najlepszego wyniku CV."""
    out = ROOT / 'results' / cfg['name']
    rows = [json.loads(p.read_text(encoding='utf-8')) for p in sorted(out.glob('*.json'))]
    df = pd.DataFrame(rows).sort_values(f"cv_{cfg['metric']}", ascending=False, ignore_index=True)
    df.to_csv(out / 'results.csv', index=False)
    return df


def main():
    ap = argparse.ArgumentParser(description='Tuning i trening modeli według config.yml')
    ap.add_argument('--config', default=ROOT / 'config.yml')
    ap.add_argument('--models', nargs='+', help='domyślnie wszystkie z configu')
    ap.add_argument('--lags', nargs='+', type=int, help='domyślnie wszystkie z configu')
    ap.add_argument('--trials', type=int, help='nadpisuje n_trials z configu')
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.trials:
        cfg['n_trials'] = args.trials
    dane = load_data(cfg)
    for lag in args.lags or cfg['lags']:
        for name in args.models or cfg['models']:
            _, r = run(cfg, dane, name, lag)
            print(f"{name:>20} lag={lag:<2} | CV acc={r['cv_accuracy']:.3f} auc={r['cv_roc_auc']:.3f}"
                  f" | test acc={r['test_accuracy']:.3f} auc={r['test_roc_auc']:.3f}"
                  f" | baseline: gospodarz={r['baseline_home']:.3f} spread={r['baseline_spread']:.3f}")
    shutil.copy(args.config, ROOT / 'results' / cfg['name'] / 'config.yml')
    print(summary(cfg).drop(columns=['params', 'folds_accuracy', 'folds_roc_auc']).round(3).to_string())


if __name__ == '__main__':
    main()

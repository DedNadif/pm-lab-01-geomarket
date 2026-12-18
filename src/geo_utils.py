"""Общие функции пространственных расчётов проекта.

Функции вынесены из ноутбуков, чтобы их можно было проверять автоматическими тестами
(tests/test_geo_utils.py) и использовать в нескольких ноутбуках одинаково.
В ноутбуке подключайте так:

    import sys; sys.path.append(str(BASE / "src"))   # в Colab BASE — папка на Диске с копией src/
    from geo_utils import to_metric, share_within
"""
from __future__ import annotations

import geopandas as gpd
import pandas as pd


def to_metric(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Возвращает слой в метрической проекции (зона UTM по центру слоя).

    Если слой уже в метрах, возвращает его без изменений.
    Если система координат не задана, выдаёт ошибку: угадывать её нельзя.
    """
    if gdf.crs is None:
        raise ValueError("У слоя не задана система координат (CRS)")
    if gdf.crs.is_projected:
        return gdf
    return gdf.to_crs(gdf.estimate_utm_crs())


def _require_metric(*layers: gpd.GeoDataFrame) -> None:
    for layer in layers:
        if layer.crs is None or not layer.crs.is_projected:
            raise ValueError("Расстояния считаются только в метрической проекции. Вызовите to_metric()")
    if len({layer.crs for layer in layers}) > 1:
        raise ValueError("Слои в разных системах координат. Приведите их к одной")


def nearest_distance(targets: gpd.GeoDataFrame, sources: gpd.GeoDataFrame) -> gpd.GeoSeries:
    """Расстояние в метрах от каждого объекта targets до ближайшего объекта sources."""
    _require_metric(targets, sources)
    if sources.empty:
        raise ValueError("Слой sources пуст: расстояние до ближайшего объекта не определено")
    joined = gpd.sjoin_nearest(targets[["geometry"]], sources[["geometry"]], how="left", distance_col="dist")
    return joined.groupby(level=0)["dist"].min().reindex(targets.index)


def share_within(targets: gpd.GeoDataFrame, sources: gpd.GeoDataFrame, distance_m: float) -> float:
    """Доля объектов targets, у которых ближайший объект sources не дальше distance_m метров."""
    if distance_m <= 0:
        raise ValueError("Расстояние должно быть положительным")
    if targets.empty:
        return 0.0
    dist = nearest_distance(targets, sources)
    return float((dist <= distance_m).mean())


def count_within(targets: gpd.GeoDataFrame, sources: gpd.GeoDataFrame, radius_m: float) -> pd.Series:
    """Число объектов sources не дальше radius_m метров от каждого объекта targets (FR-02).

    Пример: число конкурентов в радиусе 300 м от каждой кандидатной локации.
    Объект ровно на границе радиуса считается внутри.
    """
    if radius_m <= 0:
        raise ValueError("Радиус должен быть положительным")
    _require_metric(targets, sources)
    counts = pd.Series(0, index=targets.index, dtype="int64")
    if targets.empty or sources.empty:
        return counts
    pairs = gpd.sjoin(
        targets[["geometry"]], sources[["geometry"]], how="inner", predicate="dwithin", distance=radius_m
    )
    found = pairs.groupby(level=0).size()
    counts.loc[found.index] = found.to_numpy()
    return counts


def normalize(values: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """Приводит показатель к шкале 0–1 (min-max) для расчёта рейтинга.

    higher_is_better=False для показателей, где меньше — лучше (например, число конкурентов):
    тогда лучшее значение получает 1, худшее 0.
    Если у всех локаций значение одинаковое, показатель их не различает: все получают 0.5.
    """
    if values.isna().any():
        raise ValueError("В показателе есть пропуски. Заполните или исключите их до нормализации")
    lo, hi = values.min(), values.max()
    if hi == lo:
        return pd.Series(0.5, index=values.index)
    scaled = (values - lo) / (hi - lo)
    return scaled if higher_is_better else 1 - scaled


def weighted_score(
    indicators: pd.DataFrame, weights: dict[str, float], lower_is_better: tuple[str, ...] = ()
) -> pd.Series:
    """Итоговый балл привлекательности локаций, 0–1 (FR-04).

    indicators — таблица «локация × показатель» в исходных единицах;
    weights — вес каждого показателя, сумма весов равна 1;
    lower_is_better — показатели, где меньшее значение лучше (например, "competitors_300m").
    """
    if abs(sum(weights.values()) - 1) > 1e-9:
        raise ValueError(f"Сумма весов {sum(weights.values()):.3f}, должна быть 1")
    missing = set(weights) - set(indicators.columns)
    if missing:
        raise ValueError(f"В таблице нет показателей: {', '.join(sorted(missing))}")
    score = pd.Series(0.0, index=indicators.index)
    for name, weight in weights.items():
        score += weight * normalize(indicators[name], higher_is_better=name not in lower_is_better)
    return score

"""Тесты расчёта рейтинга локаций для кофейни (FR-02, FR-04). Ответы посчитаны вручную."""
import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point

from geo_utils import count_within, normalize, weighted_score

UTM_TANA = "EPSG:32738"  # зона UTM 38S, Антананариву


def layer(coords, crs=UTM_TANA):
    return gpd.GeoDataFrame(geometry=[Point(x, y) for x, y in coords], crs=crs)


def test_count_within_300m_inside_600m_outside():
    candidate = layer([(0, 0)])
    cafes = layer([(300, 0), (0, 500), (600, 0)])  # 300 м — внутри, 500 м — на границе, 600 м — вне
    assert count_within(candidate, cafes, 500).tolist() == [2]


def test_count_within_no_competitors_gives_zero():
    candidates = layer([(0, 0), (1000, 0)])
    assert count_within(candidates, layer([]), 300).tolist() == [0, 0]


def test_count_within_rejects_degrees():
    candidate = layer([(47.52, -18.91)], crs="EPSG:4326")
    cafes = layer([(47.521, -18.91)], crs="EPSG:4326")
    with pytest.raises(ValueError, match="метрической"):
        count_within(candidate, cafes, 300)


def test_normalize_competitors_fewer_is_better():
    competitors = pd.Series([0, 2, 4])
    assert normalize(competitors, higher_is_better=False).tolist() == pytest.approx([1, 0.5, 0])


def test_normalize_equal_values_do_not_divide_by_zero():
    assert normalize(pd.Series([3, 3, 3])).tolist() == [0.5, 0.5, 0.5]


def test_weighted_score_known_answer():
    # A: мало жителей, нет конкурентов; B: много жителей, 4 конкурента
    table = pd.DataFrame({"population": [100, 200], "competitors_300m": [0, 4]}, index=["A", "B"])
    score = weighted_score(table, {"population": 0.6, "competitors_300m": 0.4},
                           lower_is_better=("competitors_300m",))
    assert score["A"] == pytest.approx(0.4)  # 0.6·0 + 0.4·1
    assert score["B"] == pytest.approx(0.6)  # 0.6·1 + 0.4·0


def test_weighted_score_rejects_weights_not_summing_to_one():
    table = pd.DataFrame({"population": [100, 200]})
    with pytest.raises(ValueError, match="Сумма весов"):
        weighted_score(table, {"population": 0.8})

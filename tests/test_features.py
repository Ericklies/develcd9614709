import pickle

import numpy as np
import pandas as pd

from eda_predict_future_sales.features import (
    KEYS,
    LagFeatureBuilder,
    Mapper,
    Winsorizer,
    build_pair_grid,
    make_inference_frame,
    make_preprocessing_pipeline,
    parse_city,
)

# Producto 10 se lanza en el mes 30 (tiendas 2 y 3); producto 20 en el 31 (tienda 2).
MONTHLY = pd.DataFrame(
    {
        "date_block_num": [30, 30, 31, 32, 33, 31, 33],
        "shop_id": [2, 3, 2, 2, 2, 2, 3],
        "item_id": [10, 10, 10, 10, 10, 20, 20],
        "item_cnt_month": [1.0, 4.0, 2.0, 30.0, 5.0, 7.0, 1.0],
        "item_price": [100.0, 110.0, 100.0, 90.0, 95.0, 50.0, 55.0],
    }
)
TEST = pd.DataFrame({"ID": [0, 1, 2], "shop_id": [2, 3, 2], "item_id": [10, 20, 99]})
CATEGORIES = {10: 1, 20: 2, 99: 3}


def test_parse_city():
    assert parse_city("!Якутск Орджоникидзе, 56 фран") == "Якутск"
    assert parse_city("Сергиев Посад ТЦ \"7Я\"") == "Сергиев Посад"
    assert parse_city("Интернет-магазин ЧС") == "Онлайн"


def test_pair_grid_starts_at_launch_and_fills_zeros():
    grid = build_pair_grid(MONTHLY, TEST)
    pair_33 = grid[(grid.shop_id == 3) & (grid.item_id == 10)]
    assert pair_33["date_block_num"].tolist() == [30, 31, 32, 33]  # desde el lanzamiento
    assert pair_33["item_cnt_month"].tolist() == [4, 0, 0, 0]
    # Par 3-20 (producto lanzado en 31) solo existe desde el 31, y está en test.
    assert grid[(grid.shop_id == 3) & (grid.item_id == 20)]["date_block_num"].min() == 31
    # Producto nunca vendido: solo mes 34, sin objetivo.
    new_item = grid[grid.item_id == 99]
    assert new_item["date_block_num"].tolist() == [34]
    assert new_item["item_cnt_month"].isna().all()
    assert grid.duplicated(KEYS).sum() == 0


def test_lags_match_groupby_shift():
    grid = build_pair_grid(MONTHLY, TEST)
    builder = LagFeatureBuilder(MONTHLY, CATEGORIES, lags=(1, 2), rolling_windows=(2,))
    features = builder.fit(grid[KEYS]).transform(grid[KEYS])
    clipped = grid["item_cnt_month"].clip(0, 20)
    for lag in (1, 2):
        expected = clipped.groupby([grid.shop_id, grid.item_id]).shift(lag).fillna(0)
        np.testing.assert_allclose(features[f"item_cnt_lag_{lag}"], expected)
    row = features[(features.date_block_num == 33) & (features.shop_id == 2) & (features.item_id == 10)]
    assert row["item_cnt_lag_1"].item() == 20  # 30 recortado a 20
    assert row["item_cnt_roll_mean_2"].item() == (20 + 2) / 2


def test_first_sale_ignores_return_only_months():
    history = pd.concat([MONTHLY, pd.DataFrame({
        "date_block_num": [28], "shop_id": [2], "item_id": [10],
        "item_cnt_month": [-1.0], "item_price": [100.0]})], ignore_index=True)  # fmt: skip
    query = pd.DataFrame({"date_block_num": [33], "shop_id": [2], "item_id": [10]})
    features = LagFeatureBuilder(history, CATEGORIES).fit(query).transform(query)
    assert features["pair_months_since_first_sale"].item() == 3  # primera venta en 30, no en 28


def test_make_inference_frame_keeps_test_order():
    frame = make_inference_frame(TEST)
    assert frame["ID"].tolist() == TEST["ID"].tolist()
    assert frame["date_block_num"].eq(34).all()


def test_no_future_leakage():
    """Cambiar meses >= m no altera ninguna variable de las filas del mes m."""
    query = pd.DataFrame({"date_block_num": [32, 32], "shop_id": [2, 3], "item_id": [10, 20]})
    base = LagFeatureBuilder(MONTHLY, CATEGORIES).fit(query).transform(query)
    altered = MONTHLY.copy()
    future = altered["date_block_num"] >= 32
    altered.loc[future, ["item_cnt_month", "item_price"]] *= 1000
    changed = LagFeatureBuilder(altered, CATEGORIES).fit(query).transform(query)
    pd.testing.assert_frame_equal(base, changed)


def test_mapper_and_winsorizer():
    mapped = Mapper({"city": ("shop_id", {2: "Москва"})}).fit_transform(TEST)
    assert mapped.loc[mapped.shop_id == 2, "city"].eq("Москва").all()
    assert mapped.loc[mapped.shop_id == 3, "city"].isna().all()  # sin mapeo -> NaN
    values = pd.DataFrame({"x": np.arange(101, dtype=float)})
    clipped = Winsorizer(0.1, 0.9).fit(values).transform(values)
    assert clipped.min() == 10 and clipped.max() == 90


def test_pipeline_fits_transforms_and_pickles():
    grid = build_pair_grid(MONTHLY, TEST)
    train = grid[grid.date_block_num <= 32]
    pipeline = make_preprocessing_pipeline(
        MONTHLY, {2: "Москва", 3: "Якутск"}, CATEGORIES, categorical_encoding="ordinal"
    )
    pipeline.fit(train[KEYS], train["item_cnt_month"].clip(0, 20))
    restored = pickle.loads(pickle.dumps(pipeline))
    test_rows = grid[grid.date_block_num == 34][KEYS]
    transformed = restored.transform(test_rows)
    assert transformed.shape[0] == len(test_rows)
    assert np.isfinite(np.asarray(transformed, dtype=float)).all()

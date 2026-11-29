import pandas as pd

from eda_predict_future_sales.dataset import build_monthly_dataset, clean_sales


def make_sales():
    return pd.DataFrame(
        {
            "date": [
                "02.01.2013", "02.01.2013", "03.01.2013", "05.01.2013",
                "06.01.2013", "01.02.2013", "02.02.2013",
            ],
            "date_block_num": [0, 0, 0, 0, 0, 1, 1],
            "shop_id": [0, 0, 5, 5, 5, 57, 5],
            "item_id": [10, 10, 10, 20, 20, 10, 20],
            "item_price": [100.0, 100.0, 120.0, -1.0, 50.0, 110.0, 55.0],
            "item_cnt_day": [3.0, 3.0, 25.0, 1.0, -2.0, 1.0, 1.0],
        }
    )  # fmt: skip


ITEMS = pd.DataFrame({"item_id": [10, 20, 30], "item_category_id": [1, 2, 3]})
TEST = pd.DataFrame({"ID": [0, 1], "shop_id": [57, 5], "item_id": [20, 30]})


def test_clean_sales_drops_duplicates_invalid_prices_and_merges_shops():
    cleaned = clean_sales(make_sales())

    assert len(cleaned) == 5  # 1 duplicado exacto y 1 precio negativo eliminados
    assert cleaned["item_price"].gt(0).all()
    assert 0 not in set(cleaned["shop_id"])
    assert pd.api.types.is_datetime64_any_dtype(cleaned["date"])


def test_monthly_dataset_grid_target_and_test_block():
    dataset = build_monthly_dataset(make_sales(), ITEMS, TEST)
    train = dataset[dataset["is_test"].eq(0)].set_index(["date_block_num", "shop_id", "item_id"])

    # Bloque 0: tiendas {5, 57} × productos {10, 20}; bloque 1: {5, 57} × {10, 20}.
    assert len(train) == 8
    assert train.loc[(0, 57, 10), "item_cnt_month_raw"] == 3  # tienda 0 consolidada en 57
    assert train.loc[(0, 5, 10), "item_cnt_month_raw"] == 25
    assert train.loc[(0, 5, 10), "item_cnt_month"] == 20  # recorte superior
    assert train.loc[(0, 5, 20), "item_cnt_month"] == 0  # devolución neta recortada a 0
    assert train.loc[(0, 57, 20), "item_cnt_month_raw"] == 0  # celda rellenada con cero
    assert train.loc[(0, 57, 10), "item_category_id"] == 1

    test_rows = dataset[dataset["is_test"].eq(1)]
    assert test_rows["date_block_num"].eq(34).all()
    assert test_rows["item_cnt_month"].isna().all()
    assert sorted(test_rows["ID"].tolist()) == [0, 1]
    assert dataset.loc[dataset["date_block_num"].eq(34), "month"].eq(11).all()

"""Construye el dataset mensual tienda-producto para la etapa de forecasting.

Aplica el plan de preparación definido en la sección 10 del notebook de EDA:

1. Convierte ``date`` (``%d.%m.%Y``), elimina duplicados exactos y precios ``<= 0``.
2. Consolida tiendas duplicadas (``SHOP_ID_MAP``) conservando los IDs de ``test.csv``.
3. Agrega a ventas netas mensuales por (date_block_num, shop_id, item_id), con devoluciones.
4. Completa la cuadrícula tienda × producto de cada mes con ceros.
5. Recorta el objetivo a ``TARGET_CLIP`` (escala de evaluación de la competencia).
6. Añade categoría, calendario y precio mediano por producto y mes.
7. Añade los pares de ``test.csv`` como bloque 34 con el objetivo vacío.

Uso (desde la raíz del proyecto): ``python -m eda_predict_future_sales.dataset`` o ``make data``.
"""

from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
import typer

from eda_predict_future_sales.config import PROCESSED_DATA_DIR, RAW_DATA_DIR

# Tiendas con nombre casi idéntico y periodos de venta que no se solapan (EDA, sección 3).
SHOP_ID_MAP = {0: 57, 1: 58, 11: 10}
TARGET_CLIP = (0, 20)
TEST_BLOCK = 34
FIRST_YEAR = 2013

app = typer.Typer()


def clean_sales(sales: pd.DataFrame, shop_id_map: dict[int, int] = SHOP_ID_MAP) -> pd.DataFrame:
    """Parsea fechas, elimina duplicados exactos y precios no positivos y consolida tiendas."""
    cleaned = sales.drop_duplicates()
    cleaned = cleaned.loc[cleaned["item_price"].gt(0)].copy()
    cleaned["date"] = pd.to_datetime(cleaned["date"], format="%d.%m.%Y")
    cleaned["shop_id"] = cleaned["shop_id"].replace(shop_id_map)
    return cleaned


def aggregate_monthly(sales: pd.DataFrame) -> pd.DataFrame:
    """Suma unidades netas (incluye devoluciones) por tienda-producto-mes."""
    return sales.groupby(["date_block_num", "shop_id", "item_id"], as_index=False).agg(
        item_cnt_month_raw=("item_cnt_day", "sum"), n_transacciones=("item_cnt_day", "size")
    )


def build_grid(sales: pd.DataFrame) -> pd.DataFrame:
    """Producto cartesiano de tiendas y productos activos en cada mes."""
    blocks = []
    for block, month_sales in sales.groupby("date_block_num"):
        shop_ids = np.sort(month_sales["shop_id"].unique())
        item_ids = np.sort(month_sales["item_id"].unique())
        blocks.append(
            pd.DataFrame(
                {
                    "date_block_num": np.full(
                        len(shop_ids) * len(item_ids), block, dtype=np.int32
                    ),
                    "shop_id": np.repeat(shop_ids, len(item_ids)).astype(np.int32),
                    "item_id": np.tile(item_ids, len(shop_ids)).astype(np.int32),
                }
            )
        )
    return pd.concat(blocks, ignore_index=True)


def build_monthly_dataset(
    sales: pd.DataFrame,
    items: pd.DataFrame,
    test: pd.DataFrame,
    shop_id_map: dict[int, int] = SHOP_ID_MAP,
    target_clip: tuple[int, int] = TARGET_CLIP,
) -> pd.DataFrame:
    """Devuelve la cuadrícula mensual con el objetivo recortado y el bloque de test."""
    cleaned = clean_sales(sales, shop_id_map)
    monthly = aggregate_monthly(cleaned)

    dataset = build_grid(cleaned).merge(
        monthly, on=["date_block_num", "shop_id", "item_id"], how="left"
    )
    dataset[["item_cnt_month_raw", "n_transacciones"]] = dataset[
        ["item_cnt_month_raw", "n_transacciones"]
    ].fillna(0)
    dataset["item_cnt_month"] = dataset["item_cnt_month_raw"].clip(*target_clip)

    test_block = test[["ID", "shop_id", "item_id"]].assign(date_block_num=TEST_BLOCK)
    test_block["shop_id"] = test_block["shop_id"].replace(shop_id_map)
    dataset = pd.concat([dataset, test_block], ignore_index=True)

    # Precio mediano por producto y mes (sobre ventas positivas); vacío si no hubo ventas.
    item_price = (
        cleaned.loc[cleaned["item_cnt_day"].gt(0)]
        .groupby(["date_block_num", "item_id"], as_index=False)["item_price"]
        .median()
        .rename(columns={"item_price": "item_price_median"})
    )
    dataset = dataset.merge(item_price, on=["date_block_num", "item_id"], how="left")
    dataset = dataset.merge(items[["item_id", "item_category_id"]], on="item_id", how="left")

    dataset["year"] = FIRST_YEAR + dataset["date_block_num"] // 12
    dataset["month"] = dataset["date_block_num"] % 12 + 1
    dataset["is_december"] = dataset["month"].eq(12).astype("int8")
    dataset["days_in_month"] = pd.to_datetime(
        {"year": dataset["year"], "month": dataset["month"], "day": 1}
    ).dt.days_in_month
    dataset["is_test"] = dataset["date_block_num"].eq(TEST_BLOCK).astype("int8")

    int_columns = ["date_block_num", "shop_id", "item_id", "item_category_id", "year", "month"]
    dataset[int_columns] = dataset[int_columns].astype("int16")
    dataset["item_id"] = dataset["item_id"].astype("int32")
    dataset["ID"] = dataset["ID"].astype("Int32")

    columns = [
        "date_block_num", "year", "month", "days_in_month", "is_december", "shop_id",
        "item_id", "item_category_id", "item_price_median", "n_transacciones",
        "item_cnt_month_raw", "item_cnt_month", "is_test", "ID",
    ]  # fmt: skip
    return dataset[columns].sort_values(
        ["date_block_num", "shop_id", "item_id"], ignore_index=True
    )


@app.command()
def main(
    input_dir: Path = RAW_DATA_DIR,
    output_path: Path = PROCESSED_DATA_DIR / "monthly_sales.csv",
):
    logger.info(f"Leyendo CSV desde {input_dir}")
    sales = pd.read_csv(input_dir / "sales_train.csv")
    items = pd.read_csv(input_dir / "items.csv")
    test = pd.read_csv(input_dir / "test.csv")

    dataset = build_monthly_dataset(sales, items, test)
    train = dataset.loc[dataset["is_test"].eq(0)]
    logger.info(
        f"Cuadrícula de train: {len(train):,} filas en {train['date_block_num'].nunique()} meses; "
        f"test (bloque {TEST_BLOCK}): {int(dataset['is_test'].sum()):,} filas"
    )
    logger.info(
        f"Filas con ventas: {int(train['item_cnt_month_raw'].ne(0).sum()):,}; "
        f"recortadas por {TARGET_CLIP}: "
        f"{int(train['item_cnt_month_raw'].ne(train['item_cnt_month']).sum()):,}"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(output_path, index=False)
    logger.success(f"Dataset mensual guardado en {output_path}")


if __name__ == "__main__":
    app()

"""Ingeniería de características de la fase 2 (forecasting mensual tienda-producto).

Contenido:

- ``load_raw`` / ``monthly_history`` / ``build_pair_grid``: datos base y grid de pares
  observados + pares de test, desde el mes de lanzamiento de cada producto.
- ``parse_city``: ciudad a partir de ``shop_name``.
- Transformadores scikit-learn serializables con joblib:
    * ``Mapper``: agrega columnas mapeando otra columna con un diccionario.
    * ``LagFeatureBuilder``: lags, medias móviles y variables históricas.
    * ``Winsorizer``: recorte por percentiles aprendidos en el ajuste.
- ``make_preprocessing_pipeline``: ensambla el pipeline completo de preprocesamiento.

Regla anti-fuga: toda variable de una fila del mes ``m`` se calcula solo con meses ``< m``.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    TargetEncoder,
)
from sklearn.utils.validation import check_is_fitted

from eda_predict_future_sales.config import RAW_DATA_DIR
from eda_predict_future_sales.dataset import SHOP_ID_MAP, TARGET_CLIP, TEST_BLOCK, clean_sales

KEYS = ["date_block_num", "shop_id", "item_id"]
LAST_HISTORY_BLOCK = TEST_BLOCK - 1
FIRST_YEAR = 2013
DEFAULT_LAGS = (1, 2, 3, 6, 12)
DEFAULT_ROLLING_WINDOWS = (3, 6)
CITY_ALIASES = {
    "Сергиев": "Сергиев Посад",
    "Выездная": "Выездная торговля",
    "Интернет-магазин": "Онлайн",
    "Цифровой": "Онлайн",
}


# ---------------------------------------------------------------------------
# Datos base
# ---------------------------------------------------------------------------
def load_raw(raw_dir: Path = RAW_DATA_DIR) -> dict[str, pd.DataFrame]:
    """Lee los cinco CSV de Kaggle."""
    names = ["sales_train", "items", "item_categories", "shops", "test"]
    return {name: pd.read_csv(Path(raw_dir) / f"{name}.csv") for name in names}


def parse_city(shop_name: str) -> str:
    """Primera palabra del nombre de la tienda, sin ``!`` y con alias para casos especiales."""
    name = str(shop_name).strip().lstrip("!").strip()
    if not name:
        return "desconocida"
    token = name.split()[0]
    return CITY_ALIASES.get(token, token)


def shop_city_map(shops: pd.DataFrame) -> dict[int, str]:
    """Diccionario ``shop_id -> city`` (aplica la consolidación de tiendas de la fase 1)."""
    shops = shops.assign(shop_id=shops["shop_id"].replace(SHOP_ID_MAP))
    shops = shops.drop_duplicates("shop_id", keep="last")
    return {int(k): parse_city(v) for k, v in zip(shops["shop_id"], shops["shop_name"])}


def item_category_map(items: pd.DataFrame) -> dict[int, int]:
    """Diccionario ``item_id -> item_category_id``."""
    return dict(zip(items["item_id"].astype(int), items["item_category_id"].astype(int)))


def monthly_history(sales_clean: pd.DataFrame) -> pd.DataFrame:
    """Ventas netas y precio promedio por (mes, tienda, producto) con transacciones."""
    return sales_clean.groupby(KEYS, as_index=False).agg(
        item_cnt_month=("item_cnt_day", "sum"), item_price=("item_price", "mean")
    )


def build_pair_grid(monthly: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Grid de pares observados + pares de test, desde el lanzamiento del producto.

    - Cada par aparece desde el primer mes en que su producto se vendió en cualquier tienda
      hasta el mes 33, con ``item_cnt_month = 0`` en meses sin ventas.
    - Los pares de ``test.csv`` se agregan en el mes 34 con objetivo desconocido (NaN).
    - Los productos que nunca se vendieron solo aparecen en el mes 34.
    - ``item_price`` es el precio promedio del par en el mes (NaN si no hubo ventas).
    """
    test = test.assign(shop_id=test["shop_id"].replace(SHOP_ID_MAP))
    train_pairs = monthly[["shop_id", "item_id"]].drop_duplicates()
    test_pairs = test[["shop_id", "item_id"]].drop_duplicates()
    pairs = pd.concat([train_pairs, test_pairs]).drop_duplicates(ignore_index=True)

    launch = monthly.groupby("item_id")["date_block_num"].min()
    start = pairs["item_id"].map(launch).fillna(TEST_BLOCK).astype(np.int64).to_numpy()
    n_months = np.clip(LAST_HISTORY_BLOCK + 1 - start, 0, None)
    pair_index = np.repeat(np.arange(len(pairs)), n_months)
    offsets = np.arange(n_months.sum()) - np.repeat(np.cumsum(n_months) - n_months, n_months)

    history_grid = pd.DataFrame(
        {
            "date_block_num": start[pair_index] + offsets,
            "shop_id": pairs["shop_id"].to_numpy()[pair_index],
            "item_id": pairs["item_id"].to_numpy()[pair_index],
        }
    )
    test_grid = test_pairs.assign(date_block_num=TEST_BLOCK)[KEYS]
    grid = pd.concat([history_grid, test_grid], ignore_index=True)
    grid = grid.merge(monthly, on=KEYS, how="left")
    observed = grid["date_block_num"].le(LAST_HISTORY_BLOCK)
    grid.loc[observed, "item_cnt_month"] = grid.loc[observed, "item_cnt_month"].fillna(0)

    grid = grid.astype({"date_block_num": "int16", "shop_id": "int16", "item_id": "int32"})
    grid[["item_cnt_month", "item_price"]] = grid[["item_cnt_month", "item_price"]].astype(
        "float32"
    )
    return grid.sort_values(KEYS, ignore_index=True)


def make_inference_frame(test: pd.DataFrame, block: int = TEST_BLOCK) -> pd.DataFrame:
    """Filas a predecir (``ID`` + llaves) en el orden de ``test.csv``.

    El pipeline completo calcula el resto de variables (ciudad, categoría, lags desde los
    meses ``block - 1``, ``block - 2``, ...) a partir de estas llaves.
    """
    frame = test[["ID", "shop_id", "item_id"]].copy()
    frame["shop_id"] = frame["shop_id"].replace(SHOP_ID_MAP)
    frame.insert(1, "date_block_num", block)
    return frame.astype({"date_block_num": "int16", "shop_id": "int16", "item_id": "int32"})


def load_modeling_data(raw_dir: Path = RAW_DATA_DIR) -> dict:
    """Carga, limpia y arma todo lo necesario para los notebooks 02 a 05."""
    raw = load_raw(raw_dir)
    sales_clean = clean_sales(raw["sales_train"])
    monthly = monthly_history(sales_clean)
    return {
        **raw,
        "sales_clean": sales_clean,
        "monthly": monthly,
        "grid": build_pair_grid(monthly, raw["test"]),
        "shop_city_map": shop_city_map(raw["shops"]),
        "item_category_map": item_category_map(raw["items"]),
    }


# ---------------------------------------------------------------------------
# Transformadores
# ---------------------------------------------------------------------------
class Mapper(BaseEstimator, TransformerMixin):
    """Agrega columnas mapeando una columna existente con un diccionario.

    ``mappings = {"city": ("shop_id", {2: "Адыгея", ...})}`` crea ``city`` a partir de
    ``shop_id``. Los valores sin correspondencia quedan como NaN y los resuelve el imputador.
    """

    def __init__(self, mappings=None):
        self.mappings = mappings

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        check_is_fitted(self, "feature_names_in_")
        X = X.copy()
        for new_column, (source, mapping) in (self.mappings or {}).items():
            X[new_column] = X[source].map(mapping)
        return X

    def get_feature_names_out(self, input_features=None):
        new = [col for col in (self.mappings or {}) if col not in self.feature_names_in_]
        return np.asarray([*self.feature_names_in_, *new], dtype=object)


def _pair_key(block, shop, item):
    return (np.asarray(block, np.int64) * 100 + np.asarray(shop, np.int64)) * 100_000 + np.asarray(
        item, np.int64
    )


def _lookup(index: pd.Index, values: np.ndarray, keys: np.ndarray, default: float) -> np.ndarray:
    position = index.get_indexer(keys)
    return np.where(position >= 0, values[np.clip(position, 0, None)], default).astype(np.float32)


class LagFeatureBuilder(BaseEstimator, TransformerMixin):
    """Agrega lags, medias móviles y variables históricas a filas (mes, tienda, producto).

    Las variables se buscan en ``history`` (ventas mensuales observadas: ``date_block_num``,
    ``shop_id``, ``item_id``, ``item_cnt_month``, ``item_price``). Para una fila del mes
    ``m`` solo se consultan meses ``< m``, así que el histórico puede contener meses
    posteriores sin provocar fuga: nunca se leen.

    Variables generadas:

    - ``item_cnt_lag_k``: ventas del par en ``m - k`` (recortadas a ``target_clip``; 0 si no
      hubo ventas).
    - ``item_cnt_roll_mean_w``: media de los lags 1..w (ventana que termina en ``m - 1``).
    - ``item_total_lag_1``, ``shop_total_lag_1``, ``shop_category_total_lag_1``: ventas del
      producto (todas las tiendas), de la tienda y de la categoría en la tienda en ``m - 1``.
    - ``item_price_lag_1``: precio promedio del producto en ``m - 1`` (NaN si no se vendió).
    - ``pair_months_since_first_sale`` / ``item_months_since_first_sale``: meses desde la
      primera venta anterior a ``m`` (0 si no hay ventas previas).
    - ``month`` (1-12) y ``days_in_month``.
    """

    def __init__(
        self,
        history=None,
        item_category_map=None,
        lags=DEFAULT_LAGS,
        rolling_windows=DEFAULT_ROLLING_WINDOWS,
        target_clip=TARGET_CLIP,
    ):
        self.history = history
        self.item_category_map = item_category_map
        self.lags = lags
        self.rolling_windows = rolling_windows
        self.target_clip = target_clip

    def fit(self, X, y=None):
        history = self.history[[*KEYS, "item_cnt_month", "item_price"]]
        block = history["date_block_num"].to_numpy(np.int64)
        shop = history["shop_id"].to_numpy(np.int64)
        item = history["item_id"].to_numpy(np.int64)
        count = history["item_cnt_month"].clip(*self.target_clip).to_numpy(np.float32)
        category = history["item_id"].map(self.item_category_map).fillna(-1).to_numpy(np.int64)

        self.pair_index_ = pd.Index(_pair_key(block, shop, item))
        self.pair_count_ = count

        frame = pd.DataFrame(
            {"block": block, "shop": shop, "item": item, "cat": category, "count": count,
             "price": history["item_price"].to_numpy(np.float32)}
        )  # fmt: skip
        by_item = frame.groupby(["block", "item"]).agg(
            count=("count", "sum"), price=("price", "mean")
        )
        blocks, items = (by_item.index.get_level_values(i).to_numpy() for i in (0, 1))
        self.item_index_ = pd.Index(_pair_key(blocks, 0, items))
        self.item_count_ = by_item["count"].to_numpy(np.float32)
        self.item_price_ = by_item["price"].to_numpy(np.float32)

        by_shop = frame.groupby(["block", "shop"])["count"].sum()
        blocks, shops = (by_shop.index.get_level_values(i).to_numpy() for i in (0, 1))
        self.shop_index_ = pd.Index(_pair_key(blocks, shops, 0))
        self.shop_count_ = by_shop.to_numpy(np.float32)

        by_category = frame.groupby(["block", "shop", "cat"])["count"].sum()
        blocks, shops, cats = (by_category.index.get_level_values(i).to_numpy() for i in (0, 1, 2))
        self.category_index_ = pd.Index(_pair_key(blocks, shops, cats))
        self.category_count_ = by_category.to_numpy(np.float32)

        # "Primera venta" = primer mes con ventas netas positivas (no cuenta meses solo con
        # devoluciones).
        sold = frame.loc[frame["count"].gt(0)]
        first_pair = sold.groupby(["shop", "item"])["block"].min()
        shops, items = (first_pair.index.get_level_values(i).to_numpy() for i in (0, 1))
        self.first_pair_index_ = pd.Index(_pair_key(0, shops, items))
        self.first_pair_block_ = first_pair.to_numpy(np.float32)

        first_item = sold.groupby("item")["block"].min()
        self.first_item_index_ = pd.Index(_pair_key(0, 0, first_item.index.to_numpy()))
        self.first_item_block_ = first_item.to_numpy(np.float32)

        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.new_features_ = self._new_feature_names()
        return self

    def _new_feature_names(self):
        return [
            *(f"item_cnt_lag_{k}" for k in self.lags),
            *(f"item_cnt_roll_mean_{w}" for w in self.rolling_windows),
            "item_total_lag_1", "shop_total_lag_1", "shop_category_total_lag_1",
            "item_price_lag_1", "pair_months_since_first_sale",
            "item_months_since_first_sale", "month", "days_in_month",
        ]  # fmt: skip

    def transform(self, X):
        check_is_fitted(self, "pair_index_")
        block = X["date_block_num"].to_numpy(np.int64)
        shop = X["shop_id"].to_numpy(np.int64)
        item = X["item_id"].to_numpy(np.int64)
        category = (
            X["item_category_id"].fillna(-1).to_numpy(np.int64)
            if "item_category_id" in X
            else pd.Series(item).map(self.item_category_map).fillna(-1).to_numpy(np.int64)
        )

        needed = sorted(set(self.lags) | set(range(1, max(self.rolling_windows, default=0) + 1)))
        pair_lags = {
            k: _lookup(self.pair_index_, self.pair_count_, _pair_key(block - k, shop, item), 0.0)
            for k in needed
        }
        features = {f"item_cnt_lag_{k}": pair_lags[k] for k in self.lags}
        for window in self.rolling_windows:
            features[f"item_cnt_roll_mean_{window}"] = np.mean(
                [pair_lags[k] for k in range(1, window + 1)], axis=0
            ).astype(np.float32)

        previous = block - 1
        features["item_total_lag_1"] = _lookup(
            self.item_index_, self.item_count_, _pair_key(previous, 0, item), 0.0
        )
        features["shop_total_lag_1"] = _lookup(
            self.shop_index_, self.shop_count_, _pair_key(previous, shop, 0), 0.0
        )
        features["shop_category_total_lag_1"] = _lookup(
            self.category_index_, self.category_count_, _pair_key(previous, shop, category), 0.0
        )
        features["item_price_lag_1"] = _lookup(
            self.item_index_, self.item_price_, _pair_key(previous, 0, item), np.nan
        )

        first_pair = _lookup(
            self.first_pair_index_, self.first_pair_block_, _pair_key(0, shop, item), np.inf
        )
        first_item = _lookup(
            self.first_item_index_, self.first_item_block_, _pair_key(0, 0, item), np.inf
        )
        features["pair_months_since_first_sale"] = np.where(
            first_pair < block, block - first_pair, 0
        ).astype(np.float32)
        features["item_months_since_first_sale"] = np.where(
            first_item < block, block - first_item, 0
        ).astype(np.float32)

        month = block % 12 + 1
        features["month"] = month.astype(np.int8)
        features["days_in_month"] = pd.to_datetime(
            {"year": FIRST_YEAR + block // 12, "month": month, "day": 1}
        ).dt.days_in_month.to_numpy(np.int8)

        return pd.concat([X.reset_index(drop=True), pd.DataFrame(features)], axis=1).set_axis(
            X.index
        )

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "new_features_")
        return np.asarray([*self.feature_names_in_, *self.new_features_], dtype=object)


class Winsorizer(OneToOneFeatureMixin, BaseEstimator, TransformerMixin):
    """Recorta cada columna a los percentiles ``[lower, upper]`` aprendidos en el ajuste."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        values = np.asarray(X, dtype=np.float64)
        self.n_features_in_ = values.shape[1]
        self.lower_, self.upper_ = np.nanquantile(values, [self.lower, self.upper], axis=0)
        return self

    def transform(self, X):
        check_is_fitted(self, "lower_")
        return np.clip(np.asarray(X, dtype=np.float64), self.lower_, self.upper_)


def clip_non_negative(X):
    """Evita valores negativos antes de ``log1p`` (las ventas netas pueden ser < 0)."""
    return np.clip(X, 0, None)


# ---------------------------------------------------------------------------
# Pipeline de preprocesamiento
# ---------------------------------------------------------------------------
SKEWED_FEATURES = [
    "item_total_lag_1", "shop_total_lag_1", "shop_category_total_lag_1", "item_price_lag_1",
]  # fmt: skip
AGE_FEATURES = ["pair_months_since_first_sale", "item_months_since_first_sale", "days_in_month"]
ID_CATEGORICAL = ["shop_id", "item_id", "item_category_id"]
CITY_CATEGORICAL = ["city"]
CALENDAR_CATEGORICAL = ["month"]


def _log_transformer():
    return FunctionTransformer(np.log1p, feature_names_out="one-to-one")


def make_preprocessing_pipeline(
    history: pd.DataFrame,
    shop_city: dict,
    item_category: dict,
    lags=DEFAULT_LAGS,
    rolling_windows=DEFAULT_ROLLING_WINDOWS,
    categorical_encoding: str = "ordinal",
    winsor_limits=(0.01, 0.99),
) -> Pipeline:
    """Pipeline: Mapper -> LagFeatureBuilder -> ColumnTransformer (sub-pipelines por tipo).

    ``categorical_encoding``: ``"ordinal"`` (OrdinalEncoder, elegido en el notebook 02) o
    ``"target"`` (TargetEncoder con cross-fitting). El imputador de precio/totales agrega un
    indicador de faltante porque el NaN de ``item_price_lag_1`` es estructural (sin ventas).
    """
    lag_features = [
        *(f"item_cnt_lag_{k}" for k in lags),
        *(f"item_cnt_roll_mean_{w}" for w in rolling_windows),
    ]

    def make_encoder():
        if categorical_encoding == "target":
            cv = KFold(n_splits=5, shuffle=True, random_state=42)
            return TargetEncoder(target_type="continuous", cv=cv)
        if categorical_encoding == "ordinal":
            return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        raise ValueError(f"categorical_encoding no soportado: {categorical_encoding}")

    lag_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
            ("log", _log_transformer()),
            ("scaler", StandardScaler()),
        ]
    )
    skewed_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("winsor", Winsorizer(*winsor_limits)),
            (
                "non_negative",
                FunctionTransformer(clip_non_negative, feature_names_out="one-to-one"),
            ),
            ("log", _log_transformer()),
            ("scaler", StandardScaler()),
        ]
    )
    age_pipeline = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    # IDs numéricos y ciudad (texto) van separados para no mezclar tipos en el encoder.
    id_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value=-1)),
            ("encoder", make_encoder()),
            ("scaler", StandardScaler()),
        ]
    )
    city_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("encoder", make_encoder()),
            ("scaler", StandardScaler()),
        ]
    )
    calendar_pipeline = Pipeline(
        [("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    )

    column_transformer = ColumnTransformer(
        [
            ("lags", lag_pipeline, lag_features),
            ("skewed", skewed_pipeline, SKEWED_FEATURES),
            ("age", age_pipeline, AGE_FEATURES),
            ("categorical_ids", id_pipeline, ID_CATEGORICAL),
            ("categorical_city", city_pipeline, CITY_CATEGORICAL),
            ("calendar", calendar_pipeline, CALENDAR_CATEGORICAL),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        [
            ("mapper", Mapper({"city": ("shop_id", shop_city), "item_category_id": ("item_id", item_category)})),
            ("lags", LagFeatureBuilder(history, item_category, lags, rolling_windows)),
            ("columns", column_transformer),
        ]
    )  # fmt: skip

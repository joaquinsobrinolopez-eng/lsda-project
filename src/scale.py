"""Standardize Spark DataFrame feature columns without Vector columns."""

from collections.abc import Sequence
from typing import Self

from pyspark.sql import DataFrame, functions as F


class SparkStandardScaler:
    """Fit feature mean/std and scale columns into separate float32 columns."""

    def __init__(
        self,
        feature_columns: Sequence[str],
        label_column: str = "label",
    ) -> None:
        if not feature_columns:
            raise ValueError("feature_columns must not be empty")
        self.feature_columns = list(feature_columns)
        self.label_column = label_column
        self.stats_: dict[str, tuple[float, float]] | None = None

    def _validate_columns(self, df: DataFrame) -> None:
        required_columns = self.feature_columns + [self.label_column]
        missing = [column for column in required_columns if column not in df.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")

    def fit(self, df: DataFrame) -> Self:
        """Compute mean and population standard deviation from ``df``."""
        self._validate_columns(df)

        aggregations = []
        for column in self.feature_columns:
            aggregations.append(F.mean(F.col(column)).alias(f"{column}__mean"))
            aggregations.append(F.stddev_pop(F.col(column)).alias(f"{column}__std"))

        row = df.agg(*aggregations).first()
        if row is None:
            raise ValueError("Cannot fit scaler on an empty DataFrame")

        stats: dict[str, tuple[float, float]] = {}
        for column in self.feature_columns:
            mean = row[f"{column}__mean"]
            std = row[f"{column}__std"]
            if mean is None or std is None:
                raise ValueError(f"Cannot compute scaling statistics for {column!r}")
            stats[column] = (float(mean), float(std))

        self.stats_ = stats
        return self

    def transform(self, df: DataFrame) -> DataFrame:
        """Return a DataFrame with label and separate standardized float columns."""
        if self.stats_ is None:
            raise RuntimeError("Scaler must be fitted before calling transform")
        self._validate_columns(df)

        scaled_columns = []
        for column in self.feature_columns:
            mean, std = self.stats_[column]
            divisor = std if std > 0 else 1.0
            scaled_columns.append(
                ((F.col(column) - mean) / divisor).cast("float").alias(column)
            )

        return df.select(self.label_column, *scaled_columns)

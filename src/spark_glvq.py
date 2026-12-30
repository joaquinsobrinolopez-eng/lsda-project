"""Local Spark wrappers for fitting GLVQ on a sampled DataFrame."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame, SparkSession

from src.glvq import fit_glvq


def fit_glvq_to_dataframe(
    spark_df: DataFrame,
    spark: SparkSession,
    feature_columns: Sequence[str],
    prototype_n_per_class: int,
    solver_params: dict[str, Any] | None = None,
    random_state: int = 42,
) -> DataFrame:
    """Fit GLVQ on a Spark DataFrame and return prototypes as a Spark DataFrame.

    The input DataFrame must contain the columns ``features_scaled`` and ``label``.
    Prototypes are returned in the standardized feature space.
    """
    pdf = spark_df.select("features_scaled", "label").toPandas()
    features_scaled = np.vstack([vector.toArray() for vector in pdf["features_scaled"]])
    labels = pdf["label"].astype(int).to_numpy()

    prototypes, prototype_labels = fit_glvq(
        features_scaled,
        labels,
        prototype_n_per_class=prototype_n_per_class,
        solver_params=solver_params,
        random_state=random_state,
    )

    prototypes_pdf = pd.DataFrame(prototypes, columns=feature_columns)
    prototypes_pdf.insert(0, "label", prototype_labels)
    return spark.createDataFrame(prototypes_pdf)


def fit_glvq_partition(
    pdf_iterator,
    *,
    feature_columns: Sequence[str],
    prototype_n_per_class: int,
    solver_params: dict[str, Any] | None = None,
    random_state: int = 42,
):
    batches = list(pdf_iterator)
    if not batches:
        return

    pdf = pd.concat(batches, ignore_index=True)
    if pdf.empty:
        return

    partition_id = int(pdf["partition_id"].iloc[0])
    X = pdf[feature_columns].to_numpy(dtype="float32")
    y = pdf["label"].to_numpy(dtype=int)

    if np.unique(y).size < 2:
        raise ValueError(f"partition {partition_id} contains only one class")

    prototypes, prototype_labels = fit_glvq(
        X,
        y,
        prototype_n_per_class=prototype_n_per_class,
        solver_params=solver_params,
        random_state=random_state,
    )

    result = pd.DataFrame(prototypes, columns=feature_columns)
    result.insert(0, "label", prototype_labels.astype(np.int32))
    result.insert(
        0,
        "partition_id",
        np.full(len(result), np.int32(partition_id), dtype=np.int32),
    )
    yield result

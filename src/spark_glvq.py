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

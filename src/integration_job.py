import logging
import re
from pathlib import Path

import pandas as pd
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql import Window
from pyspark.sql.types import DoubleType, StringType, StructField, StructType

logger = logging.getLogger(__name__)

ROOT         = Path(__file__).parents[1]
MOVIES_CSV   = ROOT / "data" / "rotten_tomatoes_movies.csv"
REVIEWS_CSV  = ROOT / "data" / "rotten_tomatoes_critic_reviews.csv"
PARQUET_OUT  = str(ROOT / "data" / "peliculas_parquet")
CUTOFF_DATE  = "2019-01-01"

# Normalización de puntuaciones: mapeo de letras a números y parsing de fracciones
LETTER_GRADES = {
    "A+": 10.0, "A": 9.5, "A-": 9.0,
    "B+": 8.5,  "B": 8.0, "B-": 7.5,
    "C+": 7.0,  "C": 6.5, "C-": 6.0,
    "D+": 5.5,  "D": 5.0, "D-": 4.0,
    "F":  0.0,
}

_FRACTION_RE = re.compile(r"^([\d.]+)/([\d.]+)$")

def _normalize_score(raw: str) -> float | None:
    if raw is None:
        return None
    raw = str(raw).strip()

    # Fracción
    m = _FRACTION_RE.match(raw)
    if m:
        num, den = float(m.group(1)), float(m.group(2))
        return round(num / den * 10, 2) if den > 0 else None

    # Puntuación con letra
    if raw.upper() in LETTER_GRADES:
        return LETTER_GRADES[raw.upper()]
    
    try:
        val = float(raw)
        if 0.0 <= val <= 10.0:
            return round(val, 2)
    except ValueError:
        pass

    return None

# Carga en Pandas

def load_titles_pandas() -> pd.DataFrame:
    raw = pd.read_csv(MOVIES_CSV)

    df = raw[["rotten_tomatoes_link", "movie_title",
              "original_release_date", "genres"]].copy()

    df = df.rename(columns={
        "rotten_tomatoes_link": "pelicula_id",
        "movie_title":          "titulo",
        "genres":               "genero",
    })

    df["anio"] = pd.to_datetime(
        df["original_release_date"], errors="coerce"
    ).dt.year.astype("Int64")  # nullable int

    df = df.drop(columns=["original_release_date"])

    # Botar filas sin año o género.
    before = len(df)
    df = df.dropna(subset=["anio", "genero"])
    logger.info(
        "Titles: %d raw → %d after dropping null anio/genero (dropped %d)",
        before, len(df), before - len(df),
    )

    df["anio"] = df["anio"].astype(int)
    return df[["pelicula_id", "titulo", "anio", "genero"]].reset_index(drop=True)

# Carga en Spark

REVIEWS_SCHEMA = StructType([
    StructField("rotten_tomatoes_link", StringType(), True),
    StructField("critic_name",          StringType(), True),
    StructField("top_critic",           StringType(), True),
    StructField("publisher_name",       StringType(), True),
    StructField("review_type",          StringType(), True),
    StructField("review_score",         StringType(), True),
    StructField("review_date",          StringType(), True),
    StructField("review_content",       StringType(), True),
])

def load_reviews_spark(spark: SparkSession) -> DataFrame:
    normalize_udf = F.udf(_normalize_score, DoubleType())

    raw = (
        spark.read
        .option("header", "true")
        .option("inferSchema", "false")
        .option("multiLine", "true")
        .option("escape", '"')
        .schema(REVIEWS_SCHEMA)
        .csv(str(REVIEWS_CSV))
    )

    return (
        raw
        .select(
            F.col("rotten_tomatoes_link").alias("pelicula_id"),
            F.col("critic_name").alias("critico"),
            F.to_date("review_date", "yyyy-MM-dd").alias("fecha"),
            normalize_udf(F.col("review_score")).alias("puntuacion"),
        )
        .filter(F.col("critico").isNotNull())
        .filter(F.col("puntuacion").isNotNull())
        .filter(F.col("fecha") >= F.lit(CUTOFF_DATE))
    )

# Deduplicación de reviews

def deduplicate_reviews(df: DataFrame) -> DataFrame:
    w = (
        Window
        .partitionBy("pelicula_id", "critico", "fecha")
        .orderBy(F.col("puntuacion").desc())
    )
    return (
        df
        .withColumn("_rn", F.row_number().over(w))
        .filter(F.col("_rn") == 1)
        .drop("_rn")
    )

# Integración: join + agregación

def build_final(spark: SparkSession,
                titles_pd: pd.DataFrame,
                reviews_df: DataFrame) -> DataFrame:
    titles_spark = spark.createDataFrame(titles_pd)

    return (
        reviews_df
        .join(F.broadcast(titles_spark), on="pelicula_id", how="inner")
        .groupBy("pelicula_id", "titulo", "anio", "genero")
        .agg(
            F.round(F.avg("puntuacion"), 2).alias("promedio_puntuacion"),
            F.count("*").alias("n_resenas"),
            F.max("fecha").alias("ultima_fecha_resena"),
        )
        .drop("pelicula_id")
        .orderBy("anio", "titulo")
    )

def export_parquet(df: DataFrame, path: str) -> None:
    """Write final DataFrame to Parquet partitioned by anio."""
    (
        df
        .repartition("anio") # partición por año
        .write
        .partitionBy("anio")
        .mode("overwrite")
        .parquet(path)
    )
    logger.info("Parquet written to %s", path)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )

    spark = (
        SparkSession.builder
        .appName("RT_Integration")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    # Pandas
    logger.info("Loading titles (Pandas)…")
    titles_pd = load_titles_pandas()
    logger.info("Titles loaded: %d movies", len(titles_pd))

    # Spark
    logger.info("Loading reviews (Spark)…")
    reviews_raw = load_reviews_spark(spark)

    logger.info("Deduplicating reviews…")
    reviews = deduplicate_reviews(reviews_raw)
    reviews.cache()

    review_count = reviews.count()
    logger.info("Reviews after dedup & filter: %d", review_count)

    logger.info("Building final DataFrame…")
    final = build_final(spark, titles_pd, reviews)
    final.cache()

    movie_count = final.count()
    logger.info("Movies in final output: %d", movie_count)
    final.show(10, truncate=False)
    final.printSchema()
    
    export_parquet(final, PARQUET_OUT)
    logger.info("Done.")

    spark.stop()


if __name__ == "__main__":
    main()

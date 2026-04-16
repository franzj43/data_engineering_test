import logging
import time
from pathlib import Path

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql import Window
from pyspark.sql.types import (
    IntegerType, StringType, StructField, StructType,
)

logger = logging.getLogger(__name__)


# Esquema explícito para los archivos BTS ASQP ONTIME.TD ASC (71 campos)

def build_schema() -> StructType:

    """
        Función realizada con inteligencia artificial, basada en la documentación parcial de BTS ASQP 234 y en la inspección manual de los datos.
        Se han marcado como "VERIFIED" los campos que se han podido confirmar con certeza, y "unverified" los que requieren más validación.
        El esquema es flexible para acomodar futuras correcciones a medida que se obtenga más información sobre el formato de los datos.
    """
        
    fields = [
        # ── Identity / routing ────────────────────────────────────────────
        StructField("mkt_carrier",          StringType(),  True),   # 1
        StructField("mkt_fl_num",           StringType(),  True),   # 2
        StructField("origin_city_mkt_id",   StringType(),  True),   # 3  often blank
        StructField("dest_city_mkt_id",     StringType(),  True),   # 4  often blank
        StructField("op_carrier",           StringType(),  True),   # 5
        StructField("op_fl_num",            StringType(),  True),   # 6
        StructField("origin",               StringType(),  True),   # 7  VERIFIED
        StructField("dest",                 StringType(),  True),   # 8  VERIFIED
        StructField("fl_date",              StringType(),  True),   # 9  VERIFIED YYYYMMDD
        StructField("day_of_week",          IntegerType(), True),   # 10 VERIFIED 1=Mon
        # ── Departure ─────────────────────────────────────────────────────
        StructField("crs_dep_time",         StringType(),  True),   # 11
        StructField("dep_time",             StringType(),  True),   # 12
        StructField("col_13_unverified",    StringType(),  True),   # 13
        # ── Arrival ───────────────────────────────────────────────────────
        StructField("crs_arr_time",         StringType(),  True),   # 14
        StructField("col_15_unverified",    StringType(),  True),   # 15
        StructField("arr_time",             StringType(),  True),   # 16
        # ── Flight status ─────────────────────────────────────────────────
        StructField("cancelled",            IntegerType(), True),   # 17 VERIFIED 0/1
        StructField("diverted",             IntegerType(), True),   # 18
        # ── Elapsed times ─────────────────────────────────────────────────
        StructField("crs_elapsed_time",     IntegerType(), True),   # 19
        StructField("col_20_unverified",    IntegerType(), True),   # 20
        StructField("col_21_unverified",    IntegerType(), True),   # 21
        # ── Delays ────────────────────────────────────────────────────────
        StructField("arr_delay",            IntegerType(), True),   # 22 VERIFIED minutes
        StructField("dep_delay",            IntegerType(), True),   # 23
        StructField("col_24_unverified",    StringType(),  True),   # 24
        StructField("col_25_unverified",    StringType(),  True),   # 25
        # ── Aircraft ──────────────────────────────────────────────────────
        StructField("tail_num",             StringType(),  True),   # 26
        StructField("col_27_unverified",    IntegerType(), True),   # 27
        StructField("col_28_unverified",    IntegerType(), True),   # 28
        StructField("col_29_unverified",    IntegerType(), True),   # 29
        StructField("col_30_unverified",    StringType(),  True),   # 30
        # ── Delay-cause block (cols 31-69) ────────────────────────────────
        # Groups of fields per delay category (carrier / weather /
        # NAS / security / late aircraft). Named generically pending
        # full BTS ASQP 234 data dictionary verification.
        *[StructField(f"col_{i}_unverified", StringType(), True)
          for i in range(31, 70)],
        # ── Audit ─────────────────────────────────────────────────────────
        StructField("form_type",            StringType(),  True),   # 70
        StructField("correction_flag",      StringType(),  True),   # 71
        # ── Corrupt-record rescue column ──────────────────────────────────
        StructField("_corrupt_record",      StringType(),  True),
    ]
    return StructType(fields)

def get_spark(app_name: str = "BTS_OnTime") -> SparkSession:
    return (
        SparkSession.builder
        .appName(app_name)
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )

def load_raw(spark: SparkSession, path: str) -> DataFrame:
    return (
        spark.read
        .option("sep", "|")
        .option("header", "false")
        .option("mode", "PERMISSIVE")
        .option("columnNameOfCorruptRecord", "_corrupt_record")
        .option("inferSchema", "false")
        .schema(build_schema())
        .csv(path)
    )

def load_flights(spark: SparkSession, path: str) -> DataFrame:
    raw = load_raw(spark, path)
    return (
        raw
        .filter(F.col("cancelled") == 0) # No cancelados
        .filter(F.col("diverted")  == 0) # No desviados
        .filter(F.col("_corrupt_record").isNull())
        .withColumn("fl_date_d", F.to_date(F.col("fl_date"), "yyyyMMdd"))
        .withColumn("fl_month",  F.month("fl_date_d"))
        .withColumn("fl_year",   F.year("fl_date_d"))
        .withColumn("route",     F.concat_ws("-", "origin", "dest"))
    )

def avg_arr_delay_by_dest(df: DataFrame) -> DataFrame:
    return (
        df
        .groupBy("dest")
        .agg(
            F.round(F.avg("arr_delay"), 2).alias("avg_arr_delay_min"),
            F.count("*").alias("flight_count"),
        )
        .orderBy(F.col("avg_arr_delay_min").desc())
    )

def top10_routes(df: DataFrame) -> DataFrame:
    return (
        df
        .groupBy("origin", "dest", "route")
        .agg(
            F.count("*").alias("flight_count"),
            F.round(F.avg("arr_delay"), 2).alias("avg_arr_delay_min"),
        )
        .orderBy(F.col("flight_count").desc())
        .limit(10)
    )


def top3_routes_per_airport_monthly(df: DataFrame) -> DataFrame:
    route_vol = (
        df
        .groupBy("fl_year", "fl_month", "origin", "dest", "route")
        .agg(F.count("*").alias("flight_count"))
    )

    w = (
        Window
        .partitionBy("fl_year", "fl_month", "origin")
        .orderBy(F.col("flight_count").desc())
    )

    return (
        route_vol
        .withColumn("rank", F.row_number().over(w))
        .filter(F.col("rank") <= 3)
        .orderBy("fl_year", "fl_month", "origin", "rank")
    )
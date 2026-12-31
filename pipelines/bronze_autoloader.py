import dlt
from pyspark.sql.functions import col, current_timestamp

RAW_ROOT = "/Volumes/smart_claims_dev/landing/raw_data"


def _read_csv_stream(path: str):
    return (
        spark.readStream.format("cloudFiles")
        .option("cloudFiles.format", "csv")
        .option("header", "true")
        .option("cloudFiles.inferColumnTypes", "true")
        .load(path)
        .withColumn("_ingested_at", current_timestamp())
        .withColumn("_source_file", col("_metadata.file_path"))
    )


def _read_binary_stream(path: str):
    return (
        spark.readStream.format("cloudFiles")
        .option("cloudFiles.format", "binaryFile")
        .load(path)
        .withColumn("_ingested_at", current_timestamp())
        .withColumn("_source_file", col("_metadata.file_path"))
    )

def _read_parquet_stream(path: str):
    return (
        spark.readStream.format("cloudFiles")
        .option("cloudFiles.format", "parquet")
        .load(path)
        .withColumn("_ingested_at", current_timestamp())
        .withColumn("_source_file", col("_metadata.file_path"))
    )

@dlt.table(
    name="claims_raw",
    comment="Initial claims snapshot CSV ingested via Auto Loader",
    table_properties={"quality": "bronze"},
)
def claims_raw():
    return _read_csv_stream(f"{RAW_ROOT}/sql_server/claims")


@dlt.table(
    name="customers_raw",
    comment="Initial customers snapshot CSV ingested via Auto Loader",
    table_properties={"quality": "bronze"},
)
def customers_raw():
    return _read_csv_stream(f"{RAW_ROOT}/sql_server/customers")


@dlt.table(
    name="policies_raw",
    comment="Initial policies snapshot CSV ingested via Auto Loader",
    table_properties={"quality": "bronze"},
)
def policies_raw():
    return _read_csv_stream(f"{RAW_ROOT}/sql_server/policies")


@dlt.table(
    name="claim_images_meta_raw",
    comment="CDC claim image metadata ingested via Auto Loader",
    table_properties={"quality": "bronze"},
)
def claim_images_meta_raw():
    return _read_csv_stream(f"{RAW_ROOT}/claims/metadata")


@dlt.table(
    name="claim_images_raw",
    comment="CDC claim accident images ingested as binary files",
    table_properties={"quality": "bronze"},
)
def claim_images_raw():
    return _read_binary_stream(f"{RAW_ROOT}/claims/images")


@dlt.table(
    name="telematics_raw",
    comment="Telematics Parquet files ingested via Auto Loader",
    table_properties={"quality": "bronze"},
)
def telematics_raw():
    return _read_parquet_stream(f"{RAW_ROOT}/telematics")


@dlt.table(
    name="training_images_raw",
    comment="Training accident images ingested as binary files",
    table_properties={"quality": "bronze"},
)
def training_images_raw():
    return _read_binary_stream(f"{RAW_ROOT}/training_imgs")

import dlt
from pyspark.sql.functions import (
    abs as spark_abs,
    coalesce,
    col,
    concat,
    initcap,
    lit,
    regexp_extract,
    size,
    split,
    to_date,
    to_timestamp,
    trim,
    when,
)

CATALOG = "smart_claims_dev"
BRONZE_SCHEMA = "bronze"
SILVER_SCHEMA = "silver"


def _bronze_stream(table_name: str):
    return dlt.readStream(f"{CATALOG}.{BRONZE_SCHEMA}.{table_name}")


# --- 1. CLAIMS ---
@dlt.table(
    name=f"{CATALOG}.{SILVER_SCHEMA}.claims_silver",
    comment="Cleaned claims with standardized incident columns and domain expectations",
    table_properties={"quality": "silver"},
)
@dlt.expect_all_or_drop(
    {
        "valid_claim_number": "claim_no IS NOT NULL",
        "valid_incident_hour": "incident_hour BETWEEN 0 AND 23",
    }
)
def claims_silver():
    return (
        _bronze_stream("claims_raw")
        .withColumnRenamed("date", "incident_date")
        .withColumnRenamed("hour", "incident_hour")
        .drop("_rescued_data")
        .dropDuplicates(["claim_no"])
    )


# --- 2. CUSTOMERS ---
@dlt.table(
    name=f"{CATALOG}.{SILVER_SCHEMA}.customers_silver",
    comment="Cleaned customers with normalized names, DOB, and address fields",
    table_properties={"quality": "silver"},
)
@dlt.expect_or_drop("valid_customer_id", "customer_id IS NOT NULL")
def customers_silver():
    df = _bronze_stream("customers_raw")

    name_normalized = when(
        size(split(trim(col("name")), ",")) == 2,
        concat(
            initcap(trim(split(col("name"), ",").getItem(1))),
            lit(" "),
            initcap(trim(split(col("name"), ",").getItem(0))),
        ),
    ).otherwise(initcap(trim(col("name"))))

    dob_parsed = coalesce(
        to_date(trim(col("date_of_birth")), "dd-MM-yyyy"),
        to_date(trim(col("date_of_birth")), "yyyy-MM-dd"),
        to_date(trim(col("date_of_birth")), "MM/dd/yyyy"),
    )

    return (
        df.withColumn("customer_id", col("customer_id").cast("bigint"))
        .withColumn("date_of_birth", dob_parsed)
        .withColumn("firstname", split(name_normalized, " ").getItem(0))
        .withColumn("lastname", split(name_normalized, " ").getItem(1))
        .withColumn(
            "address",
            concat(
                initcap(trim(col("borough"))),
                lit(", "),
                trim(col("zip_code")),
            ),
        )
        .drop("name", "_rescued_data")
        .dropDuplicates(["customer_id"])
    )


# --- 3. POLICIES ---
@dlt.table(
    name=f"{CATALOG}.{SILVER_SCHEMA}.policies_silver",
    comment="Cleaned policies with standardized lowercase columns and non-negative premiums",
    table_properties={"quality": "silver"},
)
@dlt.expect_all_or_drop(
    {
        "valid_policy_no": "policy_no IS NOT NULL",
        "valid_cust_id": "cust_id IS NOT NULL",
    }
)
def policies_silver():
    df = _bronze_stream("policies_raw")
    renamed = df.toDF(*[c.lower() for c in df.columns])

    return (
        renamed.withColumn("cust_id", col("cust_id").cast("bigint"))
        .withColumn("premium", spark_abs(col("premium").cast("double")))
        .withColumn("sum_insured", col("sum_insured").cast("double"))
        .withColumn("model_year", trim(col("model_year")))
        .withColumn("chassis_no", trim(col("chassis_no")))
        .drop("_rescued_data")
        .dropDuplicates(["policy_no"])
    )


# --- 4. TELEMATICS ---
@dlt.table(
    name=f"{CATALOG}.{SILVER_SCHEMA}.telematics_silver",
    comment="Cleaned telematics events with parsed timestamps and coordinate checks",
    table_properties={"quality": "silver"},
)
@dlt.expect_all_or_drop(
    {
        "valid_chassis_no": "chassis_no IS NOT NULL",
        "valid_coordinates": "latitude BETWEEN -90 AND 90 AND longitude BETWEEN -180 AND 180",
    }
)
def telematics_silver():
    df = _bronze_stream("telematics_raw")
    ts_parsed = coalesce(
        to_timestamp(col("event_timestamp"), "yyyy-MM-dd HH:mm:ss"),
        to_timestamp(col("event_timestamp")),
    )

    return (
        df.withColumn("chassis_no", trim(col("chassis_no")))
        .withColumn("event_timestamp", ts_parsed)
        .withColumn("speed", col("speed").cast("double"))
        .drop("_rescued_data")
        .dropDuplicates(["chassis_no", "event_timestamp"])
    )


# --- 5. CLAIM IMAGES METADATA ---
@dlt.table(
    name=f"{CATALOG}.{SILVER_SCHEMA}.claim_images_meta_silver",
    comment="Cleaned claim image metadata records",
    table_properties={"quality": "silver"},
)
def claim_images_meta_silver():
    return (
        _bronze_stream("claim_images_meta_raw")
        .drop("_rescued_data")
        .dropDuplicates()
    )


# --- 6. CLAIM IMAGES (BINARY) ---
@dlt.table(
    name=f"{CATALOG}.{SILVER_SCHEMA}.claim_images_silver",
    comment="Enriched claim image binary records with extracted file names",
    table_properties={"quality": "silver"},
)
def claim_images_silver():
    return (
        _bronze_stream("claim_images_raw")
        .withColumn(
            "image_name",
            regexp_extract(col("path"), r".*/([^/]+\.jpg)$", 1),
        )
        .drop("_rescued_data")
    )


# --- 7. TRAINING IMAGES (BINARY) ---
@dlt.table(
    name=f"{CATALOG}.{SILVER_SCHEMA}.training_images_silver",
    comment="Enriched training image binary records with parsed labels",
    table_properties={"quality": "silver"},
)
def training_images_silver():
    return (
        _bronze_stream("training_images_raw")
        .withColumn(
            "label",
            regexp_extract(col("path"), r"/(\d+)-([a-zA-Z]+)(?: \(\d+\))?\.png$", 2),
        )
        .drop("_rescued_data")
    )
import dlt
from pyspark.sql.functions import (
    avg,
    col,
    count,
    current_timestamp,
    max as spark_max,
    min as spark_min,
    struct,
    lit,
)

CATALOG = "smart_claims_dev"
SILVER_SCHEMA = "silver"
GOLD_SCHEMA = "gold"


# --- 1. AGGREGATED TELEMATICS ---
@dlt.table(
    name=f"{CATALOG}.{GOLD_SCHEMA}.aggregated_telematics",
    comment="Vehicle-level telematics rollups keyed by chassis_no",
    table_properties={"quality": "gold"},
)
def aggregated_telematics():
    return (
        dlt.read(f"{CATALOG}.{SILVER_SCHEMA}.telematics_silver")
        .groupBy("chassis_no")
        .agg(
            count("*").alias("telematics_event_count"),
            avg("speed").alias("telematics_avg_speed"),
            spark_max("speed").alias("telematics_max_speed"),
            avg("latitude").alias("telematics_avg_latitude"),
            avg("longitude").alias("telematics_avg_longitude"),
            spark_min("event_timestamp").alias("telematics_first_seen_ts"),
            spark_max("event_timestamp").alias("telematics_last_seen_ts"),
        )
    )


# --- 2. CLAIM + POLICY + CUSTOMER ---
@dlt.table(
    name=f"{CATALOG}.{GOLD_SCHEMA}.customer_claim_policy",
    comment="Curated claims joined with policy and customer dimensions",
    table_properties={"quality": "gold"},
)
def customer_claim_policy():
    claims = (
        dlt.read(f"{CATALOG}.{SILVER_SCHEMA}.claims_silver")
        .withColumnRenamed("_ingested_at", "claim_ingested_at")
        .withColumnRenamed("_source_file", "claim_source_file")
    )
    policies = (
        dlt.read(f"{CATALOG}.{SILVER_SCHEMA}.policies_silver")
        .drop("_ingested_at", "_source_file")
    )
    customers = (
        dlt.read(f"{CATALOG}.{SILVER_SCHEMA}.customers_silver")
        .drop("_ingested_at", "_source_file")
    )

    return (
        claims.join(policies, on="policy_no", how="left")
        .join(
            customers,
            policies["cust_id"] == customers["customer_id"],
            how="left",
        )
        .drop(customers["customer_id"])
    )


# --- 3. CLAIM FEATURES (WITH TELEMATICS & IMAGE METADATA COUNTS) ---
@dlt.table(
    name=f"{CATALOG}.{GOLD_SCHEMA}.customer_claim_policy_telematics",
    comment="Gold claim feature table with telematics metrics and placeholder geo struct",
    table_properties={"quality": "gold"},
)
def customer_claim_policy_telematics():
    ccp = dlt.read(f"{CATALOG}.{GOLD_SCHEMA}.customer_claim_policy").where(
        col("borough").isNotNull()
    )
    telematics = dlt.read(f"{CATALOG}.{GOLD_SCHEMA}.aggregated_telematics")
    img_meta = (
        dlt.read(f"{CATALOG}.{SILVER_SCHEMA}.claim_images_meta_silver")
        .groupBy("claim_no")
        .agg(count("*").alias("claim_image_count"))
    )

    # Placeholder struct avoids Nominatim rate-limit failures during pipeline runs;
    # swap in a cached geocode lookup table if you need real address coordinates.
    geo_placeholder = struct(
        lit(None).cast("double").alias("latitude"),
        lit(None).cast("double").alias("longitude"),
    )

    return (
        ccp.join(telematics, on="chassis_no", how="left")
        .join(img_meta, on="claim_no", how="left")
        .withColumn("claim_image_count", col("claim_image_count").cast("int"))
        .withColumn("geo", geo_placeholder)
        .withColumn("gold_built_at", current_timestamp())
    )


# --- 4. EXECUTIVE KPI MART ---
@dlt.table(
    name=f"{CATALOG}.{GOLD_SCHEMA}.claims_kpi_gold",
    comment="Aggregated claims, payouts, and fraud-rate KPIs by severity and borough",
    table_properties={"quality": "gold"},
)
def claims_kpi_gold():
    df = dlt.read(f"{CATALOG}.{GOLD_SCHEMA}.customer_claim_policy_telematics")
    return (
        df.groupBy("borough", "severity", "type")
        .agg(
            count("claim_no").alias("claim_count"),
            avg("total").alias("avg_claim_total"),
            avg("premium").alias("avg_policy_premium"),
            avg("telematics_avg_speed").alias("avg_vehicle_speed"),
        )
    )
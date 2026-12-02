import argparse
import csv
import gzip
import json
import random
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import duckdb


SEED = 42
MEMORY_LIMIT = "14GB"
THREADS = 8
ROOT = Path(__file__).resolve().parent
MONTHS = (
    ("2019-Oct", date(2019, 10, 1)),
    ("2019-Nov", date(2019, 11, 1)),
    ("2019-Dec", date(2019, 12, 1)),
    ("2020-Jan", date(2020, 1, 1)),
    ("2020-Feb", date(2020, 2, 1)),
    ("2020-Mar", date(2020, 3, 1)),
    ("2020-Apr", date(2020, 4, 1)),
)
CSV_COLUMNS = (
    "event_time", "event_type", "product_id", "category_id", "category_code",
    "brand", "price", "user_id", "user_session",
)


def query_row(db, sql, params=None):
    result = db.execute(sql, params)
    return dict(zip((col[0] for col in result.description), result.fetchone()))


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def relative(path):
    return path.relative_to(ROOT).as_posix()


def process_month(db, source, start, staged, destination):
    started = perf_counter()
    with gzip.open(source, "rt", encoding="utf-8-sig", newline="") as stream:
        header = tuple(next(csv.reader(stream), ()))
    if header != CSV_COLUMNS:
        raise ValueError(f"{source.name}: expected header {CSV_COLUMNS}, got {header}")
    end = date(start.year + (start.month == 12), start.month % 12 + 1, 1)
    print(f"Auditing {source.name} ({source.stat().st_size:,} compressed bytes)", flush=True)

    # Keep CSV fields as text through exact deduplication, including numeric spelling.
    csv_schema = "{" + ", ".join(f"'{col}': 'VARCHAR'" for col in CSV_COLUMNS) + "}"
    db.execute(f"""
        CREATE TEMP TABLE month_events AS
        WITH raw_groups AS (
            SELECT *, count(*) AS copies
            FROM read_csv(?, columns = {csv_schema}, auto_detect = false,
                          header = true, delim = ',', quote = '"', escape = '"',
                          compression = 'gzip', strict_mode = true,
                          allow_quoted_nulls = false)
            GROUP BY ALL
        )
        SELECT strptime(nullif(trim(event_time), ''), '%Y-%m-%d %H:%M:%S UTC')
                   ::TIMESTAMPTZ AS event_time,
               nullif(trim(event_type), '') AS event_type,
               nullif(trim(product_id), '')::BIGINT AS product_id,
               nullif(trim(category_id), '')::BIGINT AS category_id,
               nullif(trim(category_code), '') AS category_code,
               nullif(trim(brand), '') AS brand,
               nullif(trim(price), '')::DOUBLE AS price,
               nullif(trim(user_id), '')::BIGINT AS user_id,
               nullif(trim(user_session), '') AS user_session,
               copies
        FROM raw_groups
    """, [str(source)])

    null_counts = ", ".join(
        f"coalesce(sum(copies) FILTER (WHERE {col} IS NULL), 0) AS {col}"
        for col in CSV_COLUMNS
    )
    audit = query_row(db, f"""
        SELECT coalesce(sum(copies), 0) AS raw_rows,
               count(*) AS distinct_raw_rows,
               coalesce(sum(copies) FILTER (WHERE user_id IS NULL OR user_session IS NULL), 0)
                   AS raw_rows_missing_keys,
               count(*) FILTER (WHERE user_id IS NULL OR user_session IS NULL)
                   AS distinct_rows_missing_keys,
               coalesce(sum(copies) FILTER (WHERE price <= 0), 0) AS raw_nonpositive_price_rows,
               count(*) FILTER (WHERE NOT isfinite(price)) AS distinct_nonfinite_price_rows,
               count(*) FILTER (WHERE event_time < ?::TIMESTAMPTZ OR event_time >= ?::TIMESTAMPTZ)
                   AS distinct_out_of_month_rows,
               min(event_time) AS first_event_utc,
               max(event_time) FILTER (WHERE user_id IS NOT NULL AND user_session IS NOT NULL)
                   AS last_retained_event_utc,
               {null_counts}
        FROM month_events
    """, [start, end])
    missing = {col: audit.pop(col) for col in CSV_COLUMNS}
    if not audit["raw_rows"] or missing["event_time"] or audit["distinct_out_of_month_rows"]:
        raise ValueError(
            f"{source.name}: {audit['raw_rows']:,} raw rows, {missing['event_time']:,} "
            f"missing timestamps, {audit['distinct_out_of_month_rows']:,} distinct rows "
            f"outside [{start}, {end}) UTC"
        )
    if audit["distinct_nonfinite_price_rows"]:
        raise ValueError(f"{source.name}: found {audit['distinct_nonfinite_price_rows']:,} nonfinite prices")

    event_counts = db.execute("""
        SELECT event_type, sum(copies), count(*) FILTER (WHERE user_id IS NOT NULL
                                                         AND user_session IS NOT NULL)
        FROM month_events GROUP BY event_type ORDER BY event_type
    """).fetchall()
    duplicates = audit["raw_rows"] - audit["distinct_raw_rows"]
    retained = audit["distinct_raw_rows"] - audit["distinct_rows_missing_keys"]

    db.execute("""
        COPY (
            SELECT event_time, event_type, product_id, category_id,
                   coalesce(category_code, 'unknown') AS category_code,
                   coalesce(brand, 'unknown') AS brand,
                   CASE WHEN price > 0 THEN price END AS price,
                   user_id, user_session, coalesce(price <= 0, false) AS invalid_price_flag
            FROM month_events WHERE user_id IS NOT NULL AND user_session IS NOT NULL
        ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
    """, [str(staged)])
    db.execute("DROP TABLE month_events")

    # One row per session and relevant timestamp, then one row per session per month.
    db.execute("""
        CREATE TEMP TABLE activity AS
        SELECT user_session, event_time,
               count(*) FILTER (WHERE event_type = 'cart') AS carts,
               count(*) FILTER (WHERE event_type = 'purchase') AS purchases
        FROM read_parquet(?) WHERE event_type IN ('cart', 'purchase')
        GROUP BY user_session, event_time
    """, [str(staged)])
    db.execute("""
        INSERT INTO session_parts
        WITH owners AS (
            SELECT user_session, min(user_id) AS min_user, max(user_id) AS max_user
            FROM read_parquet(?) GROUP BY user_session
        ), actions AS (
            SELECT user_session,
                   min(event_time) FILTER (WHERE carts > 0) AS first_cart,
                   arg_min(carts, event_time) FILTER (WHERE carts > 0) AS first_cart_rows,
                   min(event_time) FILTER (WHERE purchases > 0) AS first_purchase,
                   sum(purchases) AS purchase_rows,
                   count(*) FILTER (WHERE carts > 0 AND purchases > 0) AS tied_timestamps,
                   sum(purchases) FILTER (WHERE carts > 0) AS tied_purchase_rows
            FROM activity GROUP BY user_session
        )
        SELECT user_session, min_user, max_user, first_cart, first_cart_rows,
               first_purchase, coalesce(purchase_rows, 0), coalesce(tied_timestamps, 0),
               coalesce(tied_purchase_rows, 0)
        FROM owners LEFT JOIN actions USING (user_session)
    """, [str(staged)])
    db.execute("INSERT INTO purchase_times SELECT user_session, event_time FROM activity WHERE purchases > 0")
    db.execute("DROP TABLE activity")

    print(f"  {audit['raw_rows']:,} raw rows, {retained:,} retained, "
          f"{staged.stat().st_size:,} Parquet bytes ({perf_counter() - started:.1f}s)", flush=True)
    return {
        **audit,
        "source": relative(source),
        "source_bytes": source.stat().st_size,
        "parquet": relative(destination),
        "parquet_bytes": staged.stat().st_size,
        "output_rows": retained,
        "exact_duplicate_rows": duplicates,
        "exact_duplicate_rate": rate(duplicates, audit["raw_rows"]),
        "raw_null_counts": missing,
        "raw_null_rates": {col: rate(count, audit["raw_rows"]) for col, count in missing.items()},
        "raw_event_type_counts": {kind: raw for kind, raw, _ in event_counts if kind is not None},
        "retained_event_type_counts": {kind: clean for kind, _, clean in event_counts if kind is not None},
        "retained_null_event_type_rows": sum(clean for kind, _, clean in event_counts if kind is None),
        "runtime_seconds": round(perf_counter() - started, 3),
    }


def audit_sessions(db, observed_through):
    print("Auditing session boundaries and 24-hour purchase outcomes", flush=True)
    db.execute("""
        CREATE TABLE sessions AS
        SELECT user_session, min(min_user) AS user_id, min(min_user) <> max(max_user) AS owner_conflict,
               count(*) AS months, min(first_cart) AS first_cart,
               arg_min(first_cart_rows, first_cart) AS first_cart_rows,
               min(first_purchase) AS first_purchase, sum(purchase_rows) AS purchase_rows,
               sum(tied_timestamps) AS tied_timestamps, sum(tied_purchase_rows) AS tied_purchase_rows
        FROM session_parts GROUP BY user_session
    """)
    db.execute("DROP TABLE session_parts")
    db.execute("""
        CREATE TEMP VIEW session_outcomes AS
        SELECT *, first_cart + INTERVAL '24 hours' AS horizon_end,
               first_cart IS NOT NULL AND first_cart_rows = 1 AND
                   (first_purchase IS NULL OR first_purchase >= first_cart) AS eligible,
               coalesce(first_purchase BETWEEN first_cart AND first_cart + INTERVAL '24 hours', false)
                   AS converted
        FROM sessions WHERE NOT owner_conflict
    """)
    counts = query_row(db, """
        SELECT (SELECT count(*) FROM sessions) AS distinct_sessions,
               (SELECT count(*) FROM sessions WHERE months > 1) AS cross_month_sessions,
               (SELECT count(*) FROM sessions WHERE owner_conflict) AS conflicting_owner_sessions,
               (SELECT count(*) FROM sessions WHERE owner_conflict AND first_cart IS NOT NULL)
                   AS conflicting_owner_cart_sessions,
               count(*) FILTER (WHERE first_cart IS NOT NULL) AS cart_sessions,
               coalesce(sum(purchase_rows), 0) AS purchase_rows,
               coalesce(sum(purchase_rows) FILTER (WHERE first_cart IS NULL), 0) AS purchase_rows_without_cart,
               count(*) FILTER (WHERE tied_timestamps > 0) AS same_timestamp_cart_purchase_sessions,
               coalesce(sum(tied_timestamps), 0) AS same_timestamp_cart_purchase_pairs,
               coalesce(sum(tied_purchase_rows), 0) AS same_timestamp_purchase_rows,
               count(*) FILTER (WHERE first_purchase < first_cart) AS pre_cart_purchase_sessions,
               count(*) FILTER (WHERE first_cart_rows > 1) AS ambiguous_first_cart_sessions,
               count(*) FILTER (WHERE first_cart IS NOT NULL AND NOT eligible) AS cart_sessions_excluded,
               count(*) FILTER (WHERE eligible) AS eligible_cart_sessions,
               count(*) FILTER (WHERE eligible AND first_purchase = first_cart) AS eligible_purchase_at_first_cart,
               count(*) FILTER (WHERE eligible AND horizon_end > ?) AS right_censored_eligible_cart_sessions,
               count(*) FILTER (WHERE eligible AND horizon_end <= ?) AS observable_eligible_cart_sessions,
               count(*) FILTER (WHERE eligible AND horizon_end <= ? AND converted) AS same_session_conversions
        FROM session_outcomes
    """, [observed_through] * 3)

    # An observable abandoned session has no same-session purchase in its horizon.
    # Its first strictly later user purchase can therefore qualify only in another session.
    cross = query_row(db, """
        WITH abandoned AS (
            SELECT user_id, first_cart, horizon_end
            FROM session_outcomes WHERE eligible AND horizon_end <= ? AND NOT converted
        ), user_purchases AS (
            SELECT s.user_id, p.event_time
            FROM purchase_times p JOIN sessions s USING (user_session)
            WHERE NOT s.owner_conflict
            GROUP BY s.user_id, p.event_time
        )
        SELECT count(*) AS observable_abandoned_cart_sessions,
               count(*) FILTER (WHERE p.event_time <= a.horizon_end) AS abandoned_with_other_session_purchase
        FROM abandoned a ASOF LEFT JOIN user_purchases p
            ON a.user_id = p.user_id AND a.first_cart < p.event_time
    """, [observed_through])
    assert cross["observable_abandoned_cart_sessions"] == (
        counts["observable_eligible_cart_sessions"] - counts["same_session_conversions"]
    )
    other_rate = rate(cross["abandoned_with_other_session_purchase"], cross["observable_abandoned_cart_sessions"])
    return {
        **counts,
        **cross,
        "same_timestamp_cart_purchase_session_rate": rate(counts["same_timestamp_cart_purchase_sessions"],
                                                           counts["cart_sessions"]),
        "eligible_purchase_at_first_cart_rate": rate(counts["eligible_purchase_at_first_cart"],
                                                      counts["eligible_cart_sessions"]),
        "purchase_rows_without_cart_rate": rate(counts["purchase_rows_without_cart"], counts["purchase_rows"]),
        "other_session_purchase_rate": other_rate,
        "review_user_level_target": other_rate is not None and other_rate > 0.05,
    }


def main(smoke=False):
    started = perf_counter()
    random.seed(SEED)
    data_dir = ROOT / "data"
    output_dir = ROOT / "outputs"
    if smoke:
        data_dir /= "smoke"
        output_dir /= "smoke"
    processed_dir = data_dir / "processed"
    temp_dir = data_dir / "tmp"
    handoff_path = output_dir / "handoffs" / "phase_1.json"
    months = MONTHS[1:2] if smoke else MONTHS
    raw_dir = ROOT / "data" / "raw"
    for month, _ in months:
        source = raw_dir / f"{month}.csv.gz"
        if not source.is_file():
            raise FileNotFoundError(source)
    for directory in (processed_dir, temp_dir, handoff_path.parent):
        directory.mkdir(parents=True, exist_ok=True)

    monthly = {}
    with TemporaryDirectory(prefix="phase1-", dir=temp_dir) as temporary:
        scratch = Path(temporary)
        config = {
            "memory_limit": MEMORY_LIMIT, "threads": THREADS, "temp_directory": str(scratch / "spill"),
            "preserve_insertion_order": False, "TimeZone": "UTC",
        }
        with duckdb.connect(str(scratch / "audit.duckdb"), config=config) as db:
            db.execute("SELECT setseed(?)", [SEED / 100])
            db.execute("""
                CREATE TABLE session_parts (
                    user_session VARCHAR, min_user BIGINT, max_user BIGINT,
                    first_cart TIMESTAMPTZ, first_cart_rows BIGINT, first_purchase TIMESTAMPTZ,
                    purchase_rows BIGINT, tied_timestamps BIGINT, tied_purchase_rows BIGINT
                );
                CREATE TABLE purchase_times (user_session VARCHAR, event_time TIMESTAMPTZ);
            """)
            for month, start in months:
                parquet = f"{month}.parquet"
                monthly[month] = process_month(db, raw_dir / f"{month}.csv.gz", start,
                                               scratch / parquet, processed_dir / parquet)

            observed_through = max((m["last_retained_event_utc"] for m in monthly.values()
                                    if m["last_retained_event_utc"] is not None), default=None)
            if observed_through is None:
                raise ValueError("No events with valid user and session keys were retained")
            sessions = audit_sessions(db, observed_through)
            schemas = [db.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(scratch / f"{month}.parquet")])
                       .fetchall() for month, _ in months]
            schema = {field[0]: field[1] for field in schemas[0]}
            assert all({field[0]: field[1] for field in columns} == schema for columns in schemas)

        for month, _ in months:
            parquet = f"{month}.parquet"
            (scratch / parquet).replace(processed_dir / parquet)

    total_counts = {}
    for field in ("raw_event_type_counts", "retained_event_type_counts", "raw_null_counts"):
        keys = sorted({key for m in monthly.values() for key in m[field]})
        total_counts[field] = {key: sum(m[field].get(key, 0) for m in monthly.values()) for key in keys}
    for field in ("raw_rows", "distinct_raw_rows", "output_rows", "exact_duplicate_rows",
                  "raw_rows_missing_keys", "distinct_rows_missing_keys", "raw_nonpositive_price_rows",
                  "retained_null_event_type_rows", "source_bytes", "parquet_bytes"):
        total_counts[field] = sum(m[field] for m in monthly.values())
    total_counts["exact_duplicate_rate"] = rate(total_counts["exact_duplicate_rows"], total_counts["raw_rows"])
    total_counts["raw_null_rates"] = {col: rate(count, total_counts["raw_rows"])
                                     for col, count in total_counts["raw_null_counts"].items()}

    handoff = {
        "phase": 1,
        "test_one_month": smoke,
        "seed": SEED,
        "duckdb_version": duckdb.__version__,
        "duckdb_settings": {"memory_limit": MEMORY_LIMIT, "threads": THREADS,
                            "temp_directory_root": relative(temp_dir), "timezone": "UTC",
                            "parquet_compression": "ZSTD"},
        "handoff_path": relative(handoff_path),
        "processed_directory": relative(processed_dir),
        "verified_csv_header": CSV_COLUMNS,
        "parquet_schema": schema,
        "totals": total_counts,
        "months": monthly,
        "session_audit": sessions,
        "audit_scope": {
            "duplicate_definition": "Identical parsed CSV fields before trimming, casting or imputation.",
            "null_and_event_type_counts": "Blank fields count as null. Event type counts list non-null values.",
            "session_scope": "Cross-month counts use source months and all retained session IDs. Behavior audits exclude IDs with conflicting owners.",
            "cross_month_audit_complete": not smoke,
            "session_label": "First observed cart with one triggering row and no earlier session purchase. Same-session outcome includes both endpoints of [t0, t0+24h].",
            "outcome_observed_through_utc": observed_through.isoformat(),
            "abandonment_audit": "Requires a complete 24h window in the selected data, with no split buffers. Another-session purchase must be in (t0, t0+24h].",
            "phase_2_target_review": (
                "More than 5% of observed abandoners purchased in another session. Review a same-user 24h target before starting Phase 2."
                if sessions["review_user_level_target"] else "The >5% action rule did not trigger in this run."
            ),
        },
        "runtime_seconds": round(perf_counter() - started, 3),
    }
    payload = json.dumps(handoff, indent=2, default=str)
    pending = handoff_path.with_suffix(".json.tmp")
    pending.write_text(payload + "\n", encoding="utf-8")
    pending.replace(handoff_path)
    print(f"=== HANDOFF SUMMARY ===\n{json.dumps(handoff, separators=(',', ': '), default=str)}", flush=True)
    print(f"Handoff: {relative(handoff_path)} ({handoff_path.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit raw clickstream events.")
    parser.add_argument("--smoke", action="store_true", help="Use only November 2019 data.")
    main(smoke=parser.parse_args().smoke)

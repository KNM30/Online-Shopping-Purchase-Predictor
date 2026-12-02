import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import duckdb


ROOT = Path(__file__).resolve().parent
MONTHS = (
    "2019-Oct", "2019-Nov", "2019-Dec", "2020-Jan", "2020-Feb", "2020-Mar", "2020-Apr",
)
FULL_SPLITS = (
    ("train", "2019-11-01", "2020-03-01"),
    ("val", "2020-03-01", "2020-04-01"),
    ("test", "2020-04-01", "2020-05-01"),
)
SMOKE_SPLITS = (
    ("train", "2019-11-01", "2019-11-15"),
    ("val", "2019-11-15", "2019-11-22"),
    ("test", "2019-11-22", "2019-12-01"),
)
MEMORY_LIMIT = "14GB"
THREADS = 8
SEED = 42


def query_row(db, sql, params=None):
    result = db.execute(sql, params)
    return dict(zip((column[0] for column in result.description), result.fetchone()))


def summarize_events(db, sources):
    print("Summarizing sessions and locating conflicting owners", flush=True)
    db.execute("""
        CREATE TABLE sessions AS
        SELECT user_session, min(user_id) AS user_id,
               min(user_id) <> max(user_id) AS owner_conflict,
               min(event_time) AS session_start, max(event_time) AS session_end,
               min(event_time) FILTER (WHERE event_type = 'cart') AS t_0,
               min(event_time) FILTER (WHERE event_type = 'purchase') AS first_purchase,
               max(event_time) FILTER (WHERE event_type = 'purchase') AS last_purchase,
               count(*) FILTER (WHERE event_type = 'purchase') AS purchase_count
        FROM read_parquet(?)
        GROUP BY user_session
    """, [sources])
    db.execute("""
        CREATE TABLE conflicting_sessions AS
        SELECT user_session, t_0 IS NOT NULL AS has_cart
        FROM sessions WHERE owner_conflict
    """)
    counts = query_row(db, """
        SELECT count(*) AS conflicting_owner_sessions,
               count(*) FILTER (WHERE has_cart) AS conflicting_owner_cart_sessions
        FROM conflicting_sessions
    """)
    db.execute("DELETE FROM sessions WHERE owner_conflict")

    print("Materializing first carts and user purchase timestamps", flush=True)
    db.execute("""
        CREATE TABLE cart_sessions AS
        WITH first_cart_rows AS (
            SELECT e.user_session, count(*) AS cart_rows, first(e.product_id) AS cart_product_id,
                   first(e.price) AS cart_price, first(e.invalid_price_flag) AS invalid_price_flag,
                   first(e.category_code) AS cart_category_code, first(e.brand) AS cart_brand
            FROM read_parquet(?) e
            JOIN (SELECT user_session, t_0 FROM sessions WHERE t_0 IS NOT NULL) s
              ON e.user_session = s.user_session AND e.event_time = s.t_0
            WHERE e.event_type = 'cart'
            GROUP BY e.user_session
        )
        SELECT s.user_session, s.user_id, s.session_start, s.t_0,
               c.cart_product_id, c.cart_price, c.invalid_price_flag,
               coalesce(nullif(split_part(c.cart_category_code, '.', 1), ''), 'unknown')
                   AS cart_main_category,
               coalesce(nullif(split_part(c.cart_category_code, '.', 2), ''), 'unknown')
                   AS cart_sub_category,
               c.cart_brand,
               coalesce(s.first_purchase < s.t_0, false) AS pre_cart_purchase,
               c.cart_rows > 1 AS ambiguous_first_cart,
               c.cart_rows = 1 AND (s.first_purchase IS NULL OR s.first_purchase >= s.t_0)
                   AS eligible,
               coalesce(s.first_purchase >= s.t_0, false) AS purchased_at_or_after_cart
        FROM sessions s JOIN first_cart_rows c USING (user_session)
        WHERE s.t_0 IS NOT NULL
    """, [sources])
    db.execute("""
        CREATE TABLE user_purchases AS
        SELECT e.user_id, e.event_time
        FROM read_parquet(?) e ANTI JOIN conflicting_sessions c USING (user_session)
        WHERE e.event_type = 'purchase'
        GROUP BY e.user_id, e.event_time
    """, [sources])
    counts.update(query_row(db, """
        SELECT count(*) AS single_owner_cart_sessions,
               count(*) FILTER (WHERE pre_cart_purchase) AS pre_cart_purchase_sessions,
               count(*) FILTER (WHERE ambiguous_first_cart) AS ambiguous_first_cart_sessions,
               count(*) FILTER (WHERE pre_cart_purchase AND ambiguous_first_cart)
                   AS excluded_by_both_cart_rules,
               count(*) FILTER (WHERE NOT eligible) AS invalid_single_owner_cart_sessions,
               count(*) FILTER (WHERE eligible) AS eligible_cart_sessions
        FROM cart_sessions
    """))
    return counts


def select_model_rows(db, splits):
    db.execute("""
        CREATE TEMP TABLE split_windows (split VARCHAR, starts TIMESTAMPTZ, ends TIMESTAMPTZ)
    """)
    db.executemany("INSERT INTO split_windows VALUES (?, ?, ?)", splits)
    db.execute("""
        CREATE TABLE carts_with_split AS
        SELECT c.*, s.split, s.ends AS split_end
        FROM cart_sessions c LEFT JOIN split_windows s ON c.t_0 >= s.starts AND c.t_0 < s.ends
        WHERE c.eligible
    """)
    counts = query_row(db, """
        SELECT count(*) FILTER (
                   WHERE split IS NULL AND t_0 >= TIMESTAMPTZ '2019-10-01 00:00:00+00'
                     AND t_0 < TIMESTAMPTZ '2019-11-01 00:00:00+00'
               ) AS warm_up_october_cart_sessions,
               count(*) FILTER (
                   WHERE split IS NULL AND (t_0 < TIMESTAMPTZ '2019-10-01 00:00:00+00'
                     OR t_0 >= TIMESTAMPTZ '2019-11-01 00:00:00+00')
               ) AS other_outside_split_cart_sessions
        FROM carts_with_split
    """)
    buffer_counts = dict(db.execute("""
        SELECT split, count(*) FILTER (WHERE t_0 >= split_end - INTERVAL '24 hours')
        FROM carts_with_split WHERE split IS NOT NULL GROUP BY split
    """).fetchall())
    counts["final_24h_buffer_cart_sessions"] = {
        split: buffer_counts.get(split, 0) for split, _, _ in splits
    }
    db.execute("""
        CREATE TABLE model_carts AS
        SELECT * EXCLUDE (split_end, pre_cart_purchase, ambiguous_first_cart, eligible,
                          purchased_at_or_after_cart)
        FROM carts_with_split
        WHERE t_0 < split_end - INTERVAL '24 hours'
    """)
    db.execute("DROP TABLE carts_with_split")
    return counts


def build_features(db, sources):
    print("Aggregating views strictly before the first cart", flush=True)
    db.execute("""
        CREATE TABLE pre_cart_views AS
        SELECT c.user_session, count(*) AS views_before_cart,
               count(*) FILTER (WHERE e.product_id = c.cart_product_id) AS views_of_carted_product,
               count(DISTINCT e.product_id) AS unique_products_viewed,
               count(DISTINCT e.brand) AS unique_brands_viewed,
               count(DISTINCT e.category_id) AS unique_categories_viewed,
               min(e.price) AS viewed_price_min, max(e.price) AS viewed_price_max,
               avg(e.price) AS viewed_price_mean, stddev_pop(e.price) AS viewed_price_std,
               max(e.event_time) AS max_feature_event_time
        FROM read_parquet(?) e JOIN model_carts c USING (user_session)
        WHERE e.event_type = 'view' AND e.event_time < c.t_0
        GROUP BY c.user_session
    """, [sources])

    print("Building user history from completed sessions", flush=True)
    db.execute("""
        CREATE TABLE user_history AS
        WITH timeline AS (
            SELECT s.user_id, s.session_end AS event_time, NULL::VARCHAR AS model_session,
                   s.purchase_count, s.last_purchase, c.eligible AS eligible_cart,
                   c.eligible AND c.purchased_at_or_after_cart AS converted_cart
            FROM sessions s LEFT JOIN cart_sessions c USING (user_session)
            UNION ALL
            SELECT user_id, session_start, user_session, NULL, NULL, NULL, NULL
            FROM model_carts
        ), history AS (
            SELECT model_session AS user_session,
                   count(*) FILTER (WHERE model_session IS NULL) OVER prior AS prior_completed_sessions,
                   coalesce(sum(purchase_count) OVER prior, 0)::BIGINT AS prior_purchases,
                   count(*) FILTER (WHERE eligible_cart) OVER prior AS prior_cart_sessions,
                   count(*) FILTER (WHERE converted_cart) OVER prior AS prior_converted_cart_sessions,
                   max(event_time) FILTER (WHERE model_session IS NULL) OVER prior AS last_session_end,
                   max(last_purchase) OVER prior AS last_purchase_time
            FROM timeline
            -- Model markers sort ahead of completions at the same timestamp.
            WINDOW prior AS (
                PARTITION BY user_id
                ORDER BY event_time, (model_session IS NULL)
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            )
        )
        SELECT * FROM history WHERE user_session IS NOT NULL
    """)

    print("Matching user purchases and assembling feature rows", flush=True)
    db.execute("""
        CREATE TABLE labeled_carts AS
        SELECT c.user_session,
               coalesce(p.event_time <= c.t_0 + INTERVAL '24 hours', false)::UTINYINT AS target
        FROM model_carts c ASOF LEFT JOIN user_purchases p
          ON c.user_id = p.user_id AND c.t_0 <= p.event_time
    """)
    db.execute("""
        CREATE TABLE feature_rows AS
        SELECT c.split, c.user_session, c.t_0,
               coalesce(v.views_before_cart, 0) AS views_before_cart,
               coalesce(v.views_of_carted_product, 0) AS views_of_carted_product,
               coalesce(v.unique_products_viewed, 0) AS unique_products_viewed,
               coalesce(v.unique_brands_viewed, 0) AS unique_brands_viewed,
               coalesce(v.unique_categories_viewed, 0) AS unique_categories_viewed,
               epoch(c.t_0 - c.session_start) AS elapsed_seconds_to_first_cart,
               c.cart_price, c.invalid_price_flag, c.cart_main_category, c.cart_sub_category, c.cart_brand,
               v.viewed_price_min, v.viewed_price_max, v.viewed_price_mean, v.viewed_price_std,
               c.cart_price / nullif(v.viewed_price_mean, 0) AS cart_to_mean_viewed_price_ratio,
               hour(c.t_0) AS hour_of_day, dayofweek(c.t_0) AS day_of_week,
               dayofweek(c.t_0) IN (0, 6) AS is_weekend,
               h.prior_completed_sessions > 0 AS has_history,
               h.prior_completed_sessions, h.prior_purchases, h.prior_converted_cart_sessions,
               h.prior_converted_cart_sessions::DOUBLE / nullif(h.prior_cart_sessions, 0)
                   AS prior_cart_conversion_rate,
               epoch(c.session_start - h.last_session_end) / 86400 AS days_since_last_session,
               h.last_session_end IS NULL AS days_since_last_session_missing,
               epoch(c.session_start - h.last_purchase_time) / 86400 AS days_since_last_purchase,
               h.last_purchase_time IS NULL AS days_since_last_purchase_missing,
               y.target, v.max_feature_event_time, h.last_session_end, c.session_start
        FROM model_carts c
        LEFT JOIN pre_cart_views v USING (user_session)
        JOIN user_history h USING (user_session)
        JOIN labeled_carts y USING (user_session)
    """)


def outcome_counts(db, group_by):
    return {
        key: {"rows": rows, "positives": positives, "positive_class_rate": positives / rows}
        for key, rows, positives in db.execute(f"""
            SELECT {group_by}, count(*), count(*) FILTER (WHERE target = 1)
            FROM feature_rows GROUP BY 1 ORDER BY 1
        """).fetchall()
    }


def validate_and_export(db, splits, exclusions, scratch, feature_dir):
    print("Validating splits and writing ZSTD Parquet files", flush=True)
    checks = query_row(db, """
        SELECT count(*) AS rows,
               count(*) - count(DISTINCT f.user_session) AS duplicate_sessions,
               count(*) FILTER (
                   WHERE f.views_before_cart > 0
                     AND (f.max_feature_event_time IS NULL OR f.max_feature_event_time >= f.t_0)
               ) AS invalid_feature_event_times,
               count(*) FILTER (WHERE f.last_session_end >= f.session_start) AS invalid_history_times,
               count(c.user_session) AS conflicting_owner_sessions,
               count(*) FILTER (WHERE f.target IS NULL OR f.target NOT IN (0, 1)) AS invalid_targets,
               count(*) FILTER (
                   WHERE w.split IS NULL OR f.t_0 < w.starts OR f.t_0 + INTERVAL '24 hours' >= w.ends
               ) AS invalid_split_times
        FROM feature_rows f
        LEFT JOIN conflicting_sessions c USING (user_session)
        LEFT JOIN split_windows w USING (split)
    """)
    assert checks["rows"] > 0, "No modeling rows"
    for name, count in checks.items():
        if name != "rows":
            assert count == 0, f"{name}: {count}"
    assert checks["rows"] == (
        exclusions["eligible_cart_sessions"] - exclusions["warm_up_october_cart_sessions"]
        - exclusions["other_outside_split_cart_sessions"]
        - sum(exclusions["final_24h_buffer_cart_sessions"].values())
    ), "Modeling rows do not reconcile with eligibility, warm-up and split buffers"

    split_stats = outcome_counts(db, "split")
    for split, _, _ in splits:
        assert split in split_stats, f"{split}: empty split"
        stats = split_stats[split]
        assert 0 < stats["positives"] < stats["rows"], f"{split}: both classes are required"

    db.execute("""
        CREATE TEMP VIEW export_rows AS
        SELECT * EXCLUDE (max_feature_event_time, last_session_end, session_start)
        FROM feature_rows
    """)
    schema = {
        name: dtype for name, dtype, *_ in db.execute(
            "DESCRIBE SELECT * EXCLUDE (split) FROM export_rows"
        ).fetchall()
    }
    null_counts = ", ".join(f'count(*) FILTER (WHERE "{field}" IS NULL)' for field in schema)
    missing_rates = {
        split: {field: count / rows for field, count in zip(schema, counts)}
        for split, rows, *counts in db.execute(
            f"""
            SELECT coalesce(split, 'overall'), count(*), {null_counts}
            FROM export_rows GROUP BY GROUPING SETS ((split), ())
            """
        ).fetchall()
    }
    for split, start, end in splits:
        staged = scratch / f"{split}.parquet"
        db.execute("""
            COPY (SELECT * EXCLUDE (split) FROM export_rows WHERE split = $split)
            TO $destination (FORMAT PARQUET, COMPRESSION ZSTD)
        """, {"split": split, "destination": str(staged)})
        split_stats[split].update({
            "start_utc": start,
            "end_exclusive_utc": end,
            "output_path": (feature_dir / staged.name).relative_to(ROOT).as_posix(),
            "output_bytes": staged.stat().st_size,
        })

    return {
        "splits": {split: split_stats[split] for split, _, _ in splits},
        "monthly_conversion_rates": outcome_counts(db, "strftime(t_0, '%Y-%m')"),
        "schema": schema,
        "missing_rates": missing_rates,
        "sanity_checks": checks,
    }


def main(smoke=False):
    started = perf_counter()
    data_dir = ROOT / ("data/smoke" if smoke else "data")
    output_dir = ROOT / ("outputs/smoke" if smoke else "outputs")
    feature_dir = data_dir / "features"
    temp_dir = ROOT / "data" / "tmp"
    handoff_path = output_dir / "handoffs" / "phase_2.json"
    splits = SMOKE_SPLITS if smoke else FULL_SPLITS
    months = ("2019-Nov",) if smoke else MONTHS
    sources = [data_dir / "processed" / f"{month}.parquet" for month in months]
    for source in sources:
        if not source.is_file():
            raise FileNotFoundError(source)
    for directory in (temp_dir, feature_dir, handoff_path.parent):
        directory.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix="phase2-", dir=temp_dir) as temporary:
        scratch = Path(temporary)
        config = {
            "memory_limit": MEMORY_LIMIT, "threads": THREADS, "temp_directory": str(scratch / "spill"),
            "preserve_insertion_order": False, "TimeZone": "UTC",
        }
        with duckdb.connect(str(scratch / "features.duckdb"), config=config) as db:
            db.execute("SELECT setseed(?)", [SEED / 100])
            source_paths = [str(source) for source in sources]
            exclusions = summarize_events(db, source_paths)
            exclusions.update(select_model_rows(db, splits))
            build_features(db, source_paths)
            report = validate_and_export(db, splits, exclusions, scratch, feature_dir)

        handoff = {
            "phase": 2,
            "test_one_month": smoke,
            "seed": SEED,
            "duckdb_version": duckdb.__version__,
            "duckdb_settings": {
                "memory_limit": MEMORY_LIMIT, "threads": THREADS,
                "temp_directory_root": temp_dir.relative_to(ROOT).as_posix(),
                "timezone": "UTC", "parquet_compression": "ZSTD",
            },
            "input_files": [source.relative_to(ROOT).as_posix() for source in sources],
            "handoff_path": handoff_path.relative_to(ROOT).as_posix(),
            "exclusions": exclusions,
            **report,
            "definitions": {
                "target": "Any same-user purchase from t_0 through t_0 + 24 hours, inclusive.",
                "monthly_rates": "Exported modeling rows grouped by UTC month of t_0.",
                "history": (
                    "Single-owner sessions ending strictly before the current session starts. "
                    "Prior purchases count purchase events from those sessions. The historical "
                    "cart conversion rate is the fraction of eligible prior cart sessions with "
                    "a purchase in the same session at or after their first cart."
                ),
                "features": "Distinct viewed categories use category_id. Price SD is population SD. "
                            "Day of week is 0 for Sunday through 6 for Saturday.",
            },
            "runtime_seconds": round(perf_counter() - started, 3),
        }
        staged_handoff = scratch / handoff_path.name
        staged_handoff.write_text(json.dumps(handoff, indent=2) + "\n", encoding="utf-8")
        for split, _, _ in splits:
            staged = scratch / f"{split}.parquet"
            staged.replace(feature_dir / staged.name)
        staged_handoff.replace(handoff_path)

    print(f"=== HANDOFF SUMMARY ===\n{json.dumps(handoff, separators=(',', ': '))}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build chronological cart-session feature splits.")
    parser.add_argument("--smoke", action="store_true", help="Use only November 2019 data.")
    main(smoke=parser.parse_args().smoke)

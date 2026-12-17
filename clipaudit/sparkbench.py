"""An optional, bounded local Spark benchmark. No source media is decoded here.

Logical inputs: deterministic metadata IDs. Each group of ten rows has
one duplicate content key, row numbers 8 and 9. The key is a reduced
integer content ID, not a production hash. Measure, don't extrapolate.
"""

import argparse
import os
import platform
import threading
import time
from pathlib import Path

from .sources import dump


def scale_plan(pb=1, mb=8, descriptor=512, part_mib=256):
    if not (0 < pb <= 1000 and 0 < mb <= 10000 and descriptor > 0 and part_mib > 0):
        raise ValueError("positive parameters required")
    import math

    count = math.ceil(pb * 1e15 / (mb * 1e6))
    return dict(
        assumed_decimal_pb=pb,
        mean_decimal_mb=mb,
        bytes_per_row=descriptor,
        descriptor_rows=count,
        descriptor_bytes=count * descriptor,
        minimum_descriptor_parts=math.ceil(count * descriptor / (part_mib * 2**20)),
        target_mib=part_mib,
        measured=False,
    )


def sql_query(rows, parts):
    # Exact identity first. Absent or damaged copies do not poison a good source.
    return f"""
    WITH source AS (
      SELECT id, (id DIV 10)*9 + least(pmod(id,10),8) AS cid
        FROM range(0, {int(rows)}, 1, {int(parts)})
    ), facts AS (
      SELECT cid, CASE WHEN pmod(xxhash64(id,42),100)<4 THEN 1 ELSE 0 END AS bad
      FROM source
    ), grouped AS (
      SELECT cid, count(*) copies, min(bad) all_bad, sum(bad) missing_rows
      FROM facts GROUP BY cid
    )
    SELECT CASE WHEN pmod(xxhash64(cid,11),100)<60 THEN 0
                ELSE 1+pmod(xxhash64(cid,24),9) END AS tag,
           sum(copies) AS input_rows, count(*) AS unique_ids,
           sum(copies-1) AS repeats, sum(missing_rows) AS missing_rows,
           sum(1-all_bad) AS usable_sources
    FROM grouped GROUP BY 1 ORDER BY 1
    """


def run(output, sizes, cores=4, shuffle=96):
    import psutil
    from pyspark.sql import SparkSession

    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    t0 = time.monotonic()
    spark = (
        SparkSession.builder.master(f"local[{cores}]")
        .appName("ClipAudit_Metadata")
        .config("spark.driver.memory", "5g")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.sql.adaptive.enabled", "false")
        .config("spark.sql.shuffle.partitions", str(shuffle))
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.warehouse.dir", (Path.cwd() / "warehouse").as_uri())
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    jvm = spark.sparkContext._jvm
    pid = int(jvm.java.lang.management.ManagementFactory.getRuntimeMXBean().getName().split("@")[0])
    worker = psutil.Process(pid)
    meta = {
        "inputs": "generated metadata, no media I/O",
        "startup_seconds": round(time.monotonic() - t0, 3),
        "spark": spark.version,
        "java": jvm.java.lang.System.getProperty("java.version"),
        "os": platform.system(),
        "master": spark.sparkContext.master,
        "shuffle_partitions": shuffle,
        "memory_limit": "5g JVM heap",
        "adaptive": False,
        "capacity_planning": scale_plan(),
        "timing": "SQL construction through collect, after a 100000-row warmup; RSS is JVM working set, sampled every 200ms",
        "runs": [],
    }
    try:
        spark.sql(sql_query(100_000, cores)).collect()
        for n in sizes:
            if n % 10 or n < 1000:
                raise ValueError("use a multiple of 10 >= 1000")
            readings = []
            stop = threading.Event()

            def sample():
                while not stop.is_set():
                    readings.append(worker.memory_info().rss)
                    stop.wait(0.2)

            th = threading.Thread(target=sample, daemon=True)
            th.start()
            t = time.monotonic()
            try:
                df = spark.sql(sql_query(n, cores * 8))
                rows = [r.asDict() for r in df.collect()]
                dt = time.monotonic() - t
            finally:
                stop.set()
                th.join()
            totals = {k: sum(o[k] for o in rows) for k in rows[0] if k != "tag"}
            assert totals["input_rows"] == n and totals["unique_ids"] == n // 10 * 9
            assert totals["repeats"] == n // 10
            assert n // 10 * 9 - totals["missing_rows"] <= totals["usable_sources"] <= n // 10 * 9
            plan = df._jdf.queryExecution().executedPlan().toString()
            assert "Exchange" in plan
            result = {
                **totals,
                "elapsed_seconds": round(dt, 3),
                "rows_per_s": round(n / dt),
                "peak_jvm_rss_mib": round(
                    max(readings, default=worker.memory_info().rss) / 2**20, 1
                ),
                "source_partitions": cores * 8,
                "shuffle_exchanges": plan.count("Exchange"),
                "by_tag": rows,
            }
            meta["runs"].append(result)
            print({k: v for k, v in result.items() if k != "by_tag"}, flush=True)
            dump(output, meta)
            Path(output).with_suffix(".plan.txt").write_text(plan, encoding="utf-8")
    finally:
        spark.stop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results/spark.json"))
    ap.add_argument("--sizes", type=int, nargs="+", default=[1_000_000, 10_000_000])
    ap.add_argument("--cores", type=int, default=4)
    ap.add_argument("--shuffle", type=int, default=96)
    args = ap.parse_args()
    run(args.out, args.sizes, args.cores, args.shuffle)

"""Replay recent PostgreSQL JSONB rows against the local regex rail. No payload logging."""

import argparse
import asyncio
import bisect
import csv
import getpass
import json
import math
import os
import statistics
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path


CUTS = (1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288)
DECISIONS = {"passed", "blocked"}
QUERY = """
SELECT COALESCE(user_msg::text, 'null'), COALESCE(user_opt::text, 'null')
FROM {}
WHERE request_time >= %s
ORDER BY request_time DESC
LIMIT %s
"""
KST = timezone(timedelta(hours=9))


def kst_date(value):
    try:
        day = date.fromisoformat(value)
        if value in (day.isoformat(), day.strftime("%Y%m%d")):
            return day
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Expected a KST date as YYYYMMDD or YYYY-MM-DD")


def lower_bound(day, naive_tz):
    # libpq sends an ISO string. PostgreSQL infers the column type, so an aware
    # timestamp respects the offset and a naive timestamp uses the wall time.
    midnight = datetime.combine(day, datetime.min.time(), tzinfo=KST)
    if naive_tz == "UTC":
        midnight = midnight.astimezone(timezone.utc)
    return midnight.isoformat(sep=" ")


@dataclass(frozen=True)
class Sample:
    number: int
    chars: int
    utf8_bytes: int
    elapsed_ms: float
    http: int
    result: str


def bucket(length):
    i = bisect.bisect_right(CUTS, length)
    lo = CUTS[i - 1] if i else 0
    return f"{lo}-{CUTS[i] - 1}" if i < len(CUTS) else f"{lo}+"


def combine(msg, opt, normalize):
    # Each column is already PostgreSQL's JSON text. Never unpack roles or tools.
    parts = [msg, opt]
    if normalize:
        for raw in (msg, opt):
            normalized = unicodedata.normalize("NFKC", raw).lower()
            compact = "".join(c for c in normalized if c.isalnum())
            if compact and compact != raw:
                parts.append(compact)
    return "\n".join(parts)


def prepare(number, text):
    payload = {
        "model": "",
        "guardrails": {"config_ids": ["security-regex"], "rail_types": ["input"]},
        "messages": [{"role": "user", "content": text}],
    }
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    return number, len(text), len(text.encode()), body


def classify(status, raw):
    if status != 200:
        return "http_error"
    try:
        verdict = json.loads(raw)
    except (ValueError, RecursionError):
        return "invalid_response"
    if not isinstance(verdict, dict):
        return "invalid_response"
    if verdict.get("status") == "passed":
        return "passed"
    if verdict.get("status") != "blocked":
        return "invalid_response"
    reason = verdict.get("reason")
    if reason in ("scan_failed", "scan_saturated", "unsupported_input"):
        return reason
    # Stock LLMRails 0.25 can report the triggering rail without a reason.
    # Never let a rail name override a nonempty failure or unknown reason.
    if reason == "regex check input" or (
        reason in (None, "") and verdict.get("rail") == "regex check input"
    ):
        return "blocked"
    return "unknown_block"


async def check(session, url, item):
    import aiohttp

    number, chars, nbytes, body = item
    status = 0
    start = time.perf_counter_ns()
    try:
        async with session.post(url, data=body, allow_redirects=False) as resp:
            status = resp.status
            raw = await resp.read()
            end = time.perf_counter_ns()
        result = classify(status, raw)
    except asyncio.TimeoutError:
        end = time.perf_counter_ns()
        result = "timeout"
    except aiohttp.ClientError:
        end = time.perf_counter_ns()
        result = "connection_error"
    return Sample(number, chars, nbytes, (end - start) / 1e6, status, result)


@contextmanager
def db_query(args):
    import psycopg2
    from psycopg2 import sql

    host = os.environ.get("PGHOST") or os.environ.get("DBHOST")
    table = os.environ.get("PGLOGTABLE", "").split(".")
    if not host or not os.environ.get("PGDATABASE") or not all(table) or len(table) > 2:
        raise SystemExit("Set PGHOST, PGDATABASE and PGLOGTABLE (table or schema.table).")
    options = {}
    if args.prompt_password:
        if not sys.stdin.isatty():
            raise SystemExit("Use an interactive TTY for --prompt-password or mount PGPASSFILE.")
        options["password"] = getpass.getpass("PostgreSQL password: ")
    # libpq reads PGPORT, PGUSER, PGPASSFILE, PGSSLMODE, etc. No DSN in argv.
    with closing(psycopg2.connect(
        host=host, application_name="nemo_regex_bench", connect_timeout=10,
        options=f"-c default_transaction_read_only=on -c statement_timeout={args.db_timeout_ms}",
        **options,
    )) as conn:
        conn.set_client_encoding("UTF8")
        query = sql.SQL(QUERY).format(sql.Identifier(*table))
        yield conn, query, (lower_bound(args.since_kst, args.naive_tz), args.limit)


def explain(args):
    from psycopg2 import sql

    with db_query(args) as (conn, query, params), conn.cursor() as cur:
        cur.execute(sql.SQL("EXPLAIN ") + query, params)
        for line, in cur:
            print(line)


def db_batches(args):
    with db_query(args) as (conn, query, params):
        with conn.cursor(name="nemo_log_replay") as cur:
            cur.execute(query, params)
            while rows := cur.fetchmany(args.batch_size):
                yield rows


def demo_batches(args):
    # Synthetic fixtures only. Exactly one in ten contains a known positive.
    for start in range(0, args.limit, args.batch_size):
        rows = []
        for i in range(start, min(start + args.batch_size, args.limit)):
            text = "가" * (256, 2048, 6144, 12000, 24000)[i % 5]
            if i % 10 == 0:
                text += " DRM 우회"
            msg = json.dumps([{"role": "user", "content": text}], ensure_ascii=False)
            rows.append((msg, '{"tools":[{"description":"test"}]}'))
        yield rows


async def measure(args):
    import aiohttp

    url = args.base_url.rstrip("/") + "/v1/checks"
    results = []
    timeout = aiohttp.ClientTimeout(total=args.timeout_ms / 1000, ceil_threshold=math.inf)
    async with aiohttp.ClientSession(
        timeout=timeout, trust_env=False, cookie_jar=aiohttp.DummyCookieJar(),
        connector=aiohttp.TCPConnector(limit=args.concurrency),
        headers={"Content-Type": "application/json"},
    ) as session:
        # Warm and check both verdicts before accessing production data.
        for text, expected in (("일반 문서", "passed"), ("DRM 우회", "blocked")):
            sample = await check(session, url, prepare(0, text))
            if sample.result != expected:
                raise SystemExit(
                    f"Preflight expected {expected}, got {sample.result} "
                    f"(HTTP {sample.http}). Check URL, timeout and security-regex policy."
                )
            if args.preflight_only:
                print(f"Preflight OK: {sample.result} (HTTP {sample.http})")
        if args.preflight_only:
            return results
        source = demo_batches if args.demo else db_batches
        with closing(source(args)) as batches:
            for rows in batches:
                # Fetch and encode outside measured requests. Bound memory to one batch.
                jobs = iter([
                    prepare(i, combine(msg, opt, args.normalize))
                    for i, (msg, opt) in enumerate(rows, len(results) + 1)
                ])

                async def worker():
                    for item in jobs:
                        results.append(await check(session, url, item))

                await asyncio.gather(*(worker() for _ in range(args.concurrency)))
                if len(results) % 100 < len(rows):
                    print(f"Completed {len(results)}/{args.limit}", file=sys.stderr, flush=True)
    return sorted(results, key=lambda s: s.number)


def stats(times, prefix):
    values = sorted(times)

    def percentile(q):
        return values[math.ceil(q * len(values)) - 1]

    cols = ("avg", "p50", "p90", "p95", "p99", "max")
    numbers = [statistics.fmean(values), percentile(.5), percentile(.9),
               percentile(.95), percentile(.99), values[-1]] if values else []
    return {f"{prefix}{key}_ms": round(numbers[i], 3) if numbers else ""
            for i, key in enumerate(cols)}


def summarize(samples):
    groups = {}
    for sample in sorted(samples, key=lambda s: s.chars):
        groups.setdefault(bucket(sample.chars), []).append(sample)
    groups["TOTAL"] = samples
    for name, rows in groups.items():
        counts = Counter(s.result for s in rows)
        valid = [s.elapsed_ms for s in rows if s.result in DECISIONS]
        yield {
            "chars": name, "n": len(rows), "passed": counts["passed"],
            "blocked": counts["blocked"], "errors": len(rows) - len(valid),
            **stats(valid, ""),
            **{k: counts[k] for k in (
                "scan_failed", "scan_saturated", "unsupported_input", "unknown_block",
                "timeout", "http_error", "connection_error", "invalid_response",
            )},
            **stats([s.elapsed_ms for s in rows], "all_"),
        }


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(args, samples):
    if not samples:
        raise SystemExit("No rows returned. Check the table and --since-kst date.")
    dest = Path(tempfile.mkdtemp(prefix="nemo-bench-", dir=args.output_dir))
    summary = list(summarize(samples))
    write_csv(dest / "summary.csv", summary)
    write_csv(dest / "samples.csv", [
        {"row": s.number, "chars": s.chars, "bucket": bucket(s.chars),
         "utf8_bytes": s.utf8_bytes, "http": s.http, "result": s.result,
         "elapsed_ms": round(s.elapsed_ms, 3)} for s in samples
    ])
    settings = {"source": "demo" if args.demo else "postgres", "normalize": args.normalize,
                "limit": args.limit, "rows": len(samples), "concurrency": args.concurrency,
                "batch_size": args.batch_size, "timeout_ms": args.timeout_ms,
                "config_id": "security-regex", "cuts": CUTS}
    if not args.demo:
        settings.update(since_kst=args.since_kst.isoformat(), naive_tz=args.naive_tz,
                        db_timeout_ms=args.db_timeout_ms)
    (dest / "run.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(json.dumps(settings))
    print("Latency in ms for passed + policy blocked (nearest rank)")
    cols = list(summary[0])[:11]
    for row in [dict(zip(cols, cols)), *summary]:
        print(" ".join(f"{row[k] if row[k] != '' else '-':>{15 if k=='chars' else 10}}" for k in cols))
    errors = Counter(s.result for s in samples if s.result not in DECISIONS)
    if errors:
        print("Errors:", dict(errors))
    print(f"Reports: {dest}")
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--since-kst", type=kst_date, default="2027-01-01",
                        help="Inclusive KST start date (default: 20270101)")
    parser.add_argument("--naive-tz", choices=("KST", "UTC"), default="KST",
                        help="Storage timezone for timestamp without time zone (default: KST)")
    parser.add_argument("--db-timeout-ms", type=int, default=60000,
                        help="PostgreSQL statement timeout, separate from HTTP timeout")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--timeout-ms", type=int, default=10000)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output-dir", default="/tmp", help="Existing parent of a new report directory")
    parser.add_argument("--normalize", action="store_true", help="Append compact NFKC/lowercase versions")
    parser.add_argument("--prompt-password", action="store_true", help="Prompt for PostgreSQL password")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight-only", action="store_true",
                      help="Only verify pass/block via two synthetic requests, without DB or reports")
    mode.add_argument("--demo", action="store_true", help="Send synthetic cases without a DB connection")
    mode.add_argument("--explain", action="store_true", help="Only show the DB plan, no ANALYZE or API calls")
    args = parser.parse_args()
    if not (args.explain or args.preflight_only) and (
        not Path(args.output_dir).is_dir() or not os.access(args.output_dir, os.W_OK)
    ):
        parser.error("Choose a writable parent directory with --output-dir")
    if not 1 <= args.db_timeout_ms <= 2147483647:
        parser.error("--db-timeout-ms must be between 1 and 2147483647")
    if not (1 <= args.concurrency <= args.batch_size and args.limit > 0 and args.timeout_ms > 0):
        parser.error("Require 1 <= concurrency <= batch-size, positive limit and timeout")
    try:
        if args.explain:
            explain(args)
            return 0
        samples = asyncio.run(measure(args))
        return 0 if args.preflight_only else report(args, samples)
    except ModuleNotFoundError as exc:
        print(f"Missing dependency: {exc.name}. Use the benchmark image and /opt/venv/bin/python.",
              file=sys.stderr)
        return 2
    except Exception as exc:
        # DB and HTTP exceptions can include credentials, URLs and raw request data.
        print(f"Benchmark failed: {type(exc).__name__} SQLSTATE={getattr(exc, 'pgcode', None)}",
              file=sys.stderr)
        if getattr(exc, "pgcode", None) == "57014":
            print(f"PostgreSQL canceled the query (statement_timeout={args.db_timeout_ms} ms). "
                  "Check --explain, --since-kst and DB logs before raising --db-timeout-ms.",
                  file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

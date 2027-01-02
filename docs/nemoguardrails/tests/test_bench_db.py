"""No database credentials, production data or network required."""

import argparse
import csv
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bench_db as b


class ReplayTests(unittest.TestCase):
    def test_json_and_length(self):
        raw = '[{"role":"user","content":"한글🙂"}]'
        opt = '{"tools":[{"description":"D.R.M 우 회"}]}'
        text = b.combine(raw, opt, False)
        self.assertEqual(text, raw + "\n" + opt)
        _, n, size, encoded = b.prepare(3, text)
        self.assertEqual(n, len(text))
        self.assertEqual(size, len(text.encode()))
        payload = json.loads(encoded)
        self.assertEqual(payload["messages"], [{"role": "user", "content": text}])
        self.assertEqual(payload["guardrails"], {"config_ids": ["security-regex"], "rail_types": ["input"]})
        self.assertIn("drm우회", b.combine(raw, opt, True))
        self.assertEqual(b.combine("null", "[1]", False), "null\n[1]")
        self.assertEqual(b.bucket(1023), "0-1023")
        self.assertEqual(b.bucket(1024), "1024-4095")
        self.assertEqual(b.bucket(524288), "524288+")

    def test_status(self):
        for name in ["scan_failed", "scan_saturated", "unsupported_input"]:
            self.assertEqual(b.classify(200, json.dumps({"status": "blocked", "reason": name})), name)
        self.assertEqual(b.classify(502, b"bad gateway"), "http_error")
        self.assertEqual(b.classify(200, b"[]"), "invalid_response")
        self.assertEqual(b.classify(200, b'{"status":"blocked"}'), "unknown_block")
        self.assertEqual(b.classify(200, b'{"status":"blocked","reason":"regex check input"}'), "blocked")

    def test_stock_and_custom_regex_verdicts(self):
        verdict = {"status": "blocked", "rail": "regex check input"}
        self.assertEqual(b.classify(200, json.dumps(verdict)), "blocked")
        for reason in (None, "", "regex check input"):
            self.assertEqual(b.classify(200, json.dumps(dict(verdict, reason=reason))), "blocked")
        for reason in ("scan_failed", "scan_saturated", "unsupported_input"):
            self.assertEqual(b.classify(200, json.dumps(dict(verdict, reason=reason))), reason)
        for data in (dict(verdict, reason="other_error"), dict(verdict, rail="other rail")):
            self.assertEqual(b.classify(200, json.dumps(data)), "unknown_block")

    def test_percentiles_and_private_reports(self):
        rows = [b.Sample(i, 5, 6, i, 200, "passed") for i in range(1, 101)]
        rows.append(b.Sample(101, 65536, 100000, 3000, 0, "timeout"))
        small, errors, total = b.summarize(rows)
        self.assertEqual((small["avg_ms"], total["p95_ms"], total["p99_ms"]), (50.5, 95, 99))
        self.assertEqual((errors["avg_ms"], total["all_max_ms"], total["errors"]), ("", 3000, 1))
        with tempfile.TemporaryDirectory() as parent:
            args = argparse.Namespace(output_dir=parent, demo=True, normalize=False, limit=101,
                                      concurrency=1, batch_size=16, timeout_ms=3000)
            with redirect_stdout(StringIO()):
                self.assertEqual(b.report(args, rows), 1)
            path = next(Path(parent).iterdir())
            with (path / "samples.csv").open(encoding="utf-8-sig") as fh:
                reader = csv.DictReader(fh)
                self.assertEqual(reader.fieldnames, [
                    "row", "chars", "bucket", "utf8_bytes", "http", "result", "elapsed_ms"])
                self.assertEqual(len(list(reader)), 101)

    def test_kst_boundary(self):
        day = b.kst_date("20270101")
        self.assertEqual(day, b.kst_date("2027-01-01"))
        self.assertEqual(b.lower_bound(day, "KST"), "2027-01-01 00:00:00+09:00")
        self.assertEqual(b.lower_bound(day, "UTC"), "2026-12-31 15:00:00+00:00")
        with self.assertRaises(argparse.ArgumentTypeError):
            b.kst_date("20270230")

    def test_explain_only(self):
        import psycopg2
        env = {"PGHOST": "localhost", "PGDATABASE": "example", "PGLOGTABLE": "public.logs"}
        conn = MagicMock()
        cur = conn.cursor.return_value.__enter__.return_value
        with patch.dict(os.environ, env), patch.object(psycopg2, "connect", return_value=conn) as connect, \
                patch.object(sys, "argv", ["bench_db.py", "--explain", "--db-timeout-ms", "120000"]), \
                patch.object(b, "measure") as measure:
            self.assertEqual(b.main(), 0)
        measure.assert_not_called()
        self.assertIn("statement_timeout=120000", connect.call_args.kwargs["options"])
        query, params = cur.execute.call_args.args
        self.assertIn("EXPLAIN ", repr(query))
        self.assertNotIn("ANALYZE", repr(query))
        self.assertEqual(params, ("2027-01-01 00:00:00+09:00", 1000))

    def test_cursor(self):
        import psycopg2
        args = argparse.Namespace(prompt_password=False, batch_size=2, limit=1000,
                                  since_kst=b.kst_date("20270101"), naive_tz="KST", db_timeout_ms=60000)
        env = {"PGHOST": "localhost", "PGDATABASE": "example", "PGLOGTABLE": "public.logs"}
        conn = MagicMock()
        cur = conn.cursor.return_value.__enter__.return_value
        cur.fetchmany.side_effect = [[("[]", "{}"), ("null", "[]")], [("{}", "null")], []]
        with patch.dict(os.environ, env), patch.object(psycopg2, "connect", return_value=conn) as connect:
            self.assertEqual([len(rows) for rows in b.db_batches(args)], [2, 1])
        self.assertIn("default_transaction_read_only=on", connect.call_args.kwargs["options"])
        conn.cursor.assert_called_once_with(name="nemo_log_replay")
        query, params = cur.execute.call_args.args
        self.assertEqual(params, ("2027-01-01 00:00:00+09:00", 1000))
        self.assertIn("WHERE request_time >= %s", repr(query))
        self.assertIn("ORDER BY request_time DESC", repr(query))
        self.assertNotIn("NULLS LAST", repr(query))
        self.assertIn("Identifier('public', 'logs')", repr(query))
        self.assertIn("user_msg::text", repr(query))
        self.assertIn("user_opt::text", repr(query))
        cur.fetchmany.assert_called_with(2)
        conn.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()

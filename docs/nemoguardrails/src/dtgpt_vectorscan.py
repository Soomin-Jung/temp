"""NeMo 0.25.0 input-only Vectorscan adapter. Keep the built-in YAML schema."""

import asyncio
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import hyperscan as hs
from nemoguardrails.actions import action
from nemoguardrails.actions.rail_outcome import RailOutcome

logger = logging.getLogger("dtgpt.scan")
WORKERS = int(os.getenv("VS_WORKERS", "2"))
QUEUE = int(os.getenv("VS_QUEUE", "8"))
TIMEOUT_MS = int(os.getenv("VS_TIMEOUT_MS", "200"))
if WORKERS < 1 or QUEUE < 0 or TIMEOUT_MS < 1:
    raise ValueError("Invalid Vectorscan worker settings")
pool = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="vs")
slots = threading.BoundedSemaphore(WORKERS + QUEUE)
scans = 0


class Scanner:
    def __init__(self, patterns, caseless):
        if not patterns or any(not p or "\x00" in p for p in patterns):
            raise ValueError("Missing rule, empty rule or embedded NUL")
        flags = hs.HS_FLAG_UTF8 | hs.HS_FLAG_UCP | hs.HS_FLAG_SINGLEMATCH
        if caseless:
            flags |= hs.HS_FLAG_CASELESS
        self.db = hs.Database(mode=hs.HS_MODE_BLOCK)
        self.db.compile(
            expressions=[p.encode("utf-8") for p in patterns],
            ids=list(range(1, len(patterns) + 1)),
            flags=[flags] * len(patterns),
        )
        self.local = threading.local()
        logger.info("Compiled %d rules, %s", len(patterns), self.db.info())

    def scan(self, text):
        if not hasattr(self.local, "scratch"):
            self.local.scratch = hs.Scratch(self.db)
        hits = []
        self.db.scan(
            text.encode("utf-8"),
            match_event_handler=lambda i, *_: hits.append(i),
            scratch=self.local.scratch,
        )
        return sorted(hits)


@lru_cache(maxsize=4)
def compiled(patterns, caseless):
    return Scanner(patterns, caseless)


# Retain all mounted policies even if they exceed the small on-demand LRU.
_warmed = {}


def _key(config):
    options = config.rails.config.regex_detection.input
    return tuple(options.patterns), options.case_insensitive


def scanner_for(config):
    key = _key(config)
    return _warmed.get(key) or compiled(*key)


def warm_up(config):
    scanner = scanner_for(config)
    scanner.scan("warm up")
    _warmed[_key(config)] = scanner


@action(is_system_action=True)
async def detect_regex_pattern(source: str, text: str, config, **kwargs) -> RailOutcome:
    global scans
    if source != "input":
        from nemoguardrails.library.regex.actions import (
            detect_regex_pattern as original,
        )

        return await original(source=source, text=text, config=config, **kwargs)
    if not isinstance(text, str):
        return RailOutcome.block(reason="unsupported_input")
    if not slots.acquire(blocking=False):
        logger.error("vs_saturated")
        return RailOutcome.block(reason="scan_saturated")
    try:
        try:
            job = pool.submit(scanner_for(config).scan, text)
        except BaseException:
            slots.release()
            raise
        job.add_done_callback(lambda _: slots.release())
        hits = await asyncio.wait_for(
            asyncio.wrap_future(job), timeout=TIMEOUT_MS / 1000
        )
        scans += 1
    except Exception as exc:  # noqa: BLE001 - fail closed on a scanner error
        logger.error("vs_error type=%s", type(exc).__name__)
        return RailOutcome.block(reason="scan_failed")
    if hits:
        logger.info("vs_hits=%s", hits)
        return RailOutcome.block(
            reason="regex check input", metadata={"source": "input", "rule_ids": hits}
        )
    return RailOutcome.allow()

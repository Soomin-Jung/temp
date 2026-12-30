"""DTGPT proof of concept. NeMo 0.25.0 LLMRails + Colang 1.0."""

import asyncio
import logging
import threading
from concurrent.futures import ThreadPoolExecutor

import hyperscan as hs
from nemoguardrails.actions import action

log = logging.getLogger("dtgpt.vectorscan")


class Scanner:
    def __init__(self, cfg):
        rules = cfg["rules"]
        ids = [r["id"] for r in rules]
        if (
            not ids
            or any(type(i) is not int or not 0 < i < 2**32 for i in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("Expected unique positive uint32 rule IDs")
        pats = [r["pattern"] for r in rules]
        if any(not isinstance(p, str) or not p or "\x00" in p for p in pats):
            raise ValueError("Invalid pattern or embedded NUL")
        flags = hs.HS_FLAG_SINGLEMATCH | hs.HS_FLAG_UTF8 | hs.HS_FLAG_UCP
        if type(cfg["case_insensitive"]) is not bool:
            raise ValueError("case_insensitive must be boolean")
        if cfg["case_insensitive"]:
            flags |= hs.HS_FLAG_CASELESS
        self.db = hs.Database(mode=hs.HS_MODE_BLOCK)
        self.db.compile(
            expressions=[p.encode("utf-8") for p in pats],
            ids=ids,
            flags=[flags] * len(ids),
        )
        self.local = threading.local()
        workers, queue, ms = cfg["workers"], cfg["queue"], cfg["timeout_ms"]
        if (
            any(type(n) is not int for n in (workers, queue, ms))
            or workers < 1
            or queue < 0
            or ms < 1
        ):
            raise ValueError("Invalid workers, queue or timeout_ms")
        self.timeout = ms / 1000
        self.slots = threading.BoundedSemaphore(workers + queue)
        self.pool = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="vectorscan"
        )
        log.info("Compiled %d rules, %s", len(ids), self.db.info())

    def scan(self, text):
        if not isinstance(text, str):
            raise TypeError("Expected plain-text content")
        if not hasattr(self.local, "scratch"):
            self.local.scratch = hs.Scratch(self.db)
        hits = []
        self.db.scan(
            text.encode("utf-8"),
            match_event_handler=lambda i, *_: hits.append(i),
            scratch=self.local.scratch,
        )
        return sorted(hits)

    async def blocked(self, text):
        if not self.slots.acquire(blocking=False):
            log.error("Vectorscan saturated, blocking")
            return True
        try:
            try:
                job = self.pool.submit(self.scan, text)
            except BaseException:
                self.slots.release()
                raise
            job.add_done_callback(lambda _: self.slots.release())
            hits = await asyncio.wait_for(
                asyncio.wrap_future(job), timeout=self.timeout
            )
        except Exception as exc:  # noqa: BLE001 - fail closed on any scanner error
            log.error("Scan error %s, blocking", type(exc).__name__)
            return True
        if hits:
            log.info("Matched rule IDs %s", hits)
        return bool(hits)


def init(rails):
    scanner = Scanner(rails.config.custom_data["vectorscan"])

    @action(is_system_action=True)
    async def check_vectorscan(text: str):
        return await scanner.blocked(text)

    rails.register_action(check_vectorscan, name="check_vectorscan")

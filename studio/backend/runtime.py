"""Single-process runtime state: thread-safe lazy models and bounded TTL/LRU results."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
import secrets
import threading
import time
from typing import Callable

import numpy as np

from change_detection.constants import (
    CHECKPOINT_NAME,
    EPOCH,
    MODEL_SOURCE_HASHES,
    THRESHOLD,
    UPSTREAM_COMMIT,
)
from change_detection.paths import SIAMESE_CHECKPOINT_PATH, TINYCD_ARTIFACTS_ROOT
from studio.backend.scenes import ManifestCache, SceneCatalogConfig


DEFAULT_MAX_RESULTS = 2
DEFAULT_RESULT_TTL_SECONDS = 900.0
DEFAULT_TOMBSTONE_LIMIT = 64


@dataclass
class StoredResult:
    result_id: str
    created_monotonic: float
    expires_monotonic: float
    source_kind: str  # "preset" | "upload"
    scene_id: str | None
    scene_public: dict | None
    before: np.ndarray
    after: np.ndarray
    raw_result: dict
    direction: str = "forward"
    comparison_methods: list[dict] | None = None
    layer_cache: dict[tuple[str, str], bytes] = field(default_factory=dict)
    comparison_png_cache: bytes | None = None


class ResultNotFoundError(KeyError):
    """Raised when a result_id has never existed or is malformed."""


class ResultExpiredError(KeyError):
    """Raised when a previously valid result_id was expired or evicted."""


class BoundedResultStore:
    """In-memory bounded LRU + TTL result store for a single-user local Studio process.

    Retains at most ``max_entries`` recent results (default 2) for up to ``ttl_seconds``
    (default 15 minutes). Evicted or expired entries release NumPy arrays immediately
    and record short tombstones so clients receive 410 Gone instead of stale redirection.
    """

    def __init__(
        self,
        *,
        max_entries: int = DEFAULT_MAX_RESULTS,
        ttl_seconds: float = DEFAULT_RESULT_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ):
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be > 0")
        self.max_entries = int(max_entries)
        self.ttl_seconds = float(ttl_seconds)
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, StoredResult] = OrderedDict()
        self._evicted: OrderedDict[str, float] = OrderedDict()

    def _record_tombstone(self, result_id: str, now: float) -> None:
        self._evicted[result_id] = now
        self._evicted.move_to_end(result_id)
        while len(self._evicted) > DEFAULT_TOMBSTONE_LIMIT:
            self._evicted.popitem(last=False)

    def _purge_expired_locked(self, now: float) -> None:
        expired_ids = [
            rid for rid, item in self._entries.items() if now >= item.expires_monotonic
        ]
        for rid in expired_ids:
            self._entries.pop(rid, None)
            self._record_tombstone(rid, now)

    def put(
        self,
        *,
        source_kind: str,
        scene_id: str | None,
        scene_public: dict | None,
        before: np.ndarray,
        after: np.ndarray,
        raw_result: dict,
        direction: str = "forward",
    ) -> StoredResult:
        now = self._clock()
        result_id = secrets.token_urlsafe(18)
        record = StoredResult(
            result_id=result_id,
            created_monotonic=now,
            expires_monotonic=now + self.ttl_seconds,
            source_kind=source_kind,
            scene_id=scene_id,
            scene_public=scene_public,
            before=before,
            after=after,
            raw_result=raw_result,
            direction=direction,
        )
        with self._lock:
            self._purge_expired_locked(now)
            self._entries[result_id] = record
            self._entries.move_to_end(result_id)
            while len(self._entries) > self.max_entries:
                evicted_id, _ = self._entries.popitem(last=False)
                self._record_tombstone(evicted_id, now)
        return record

    def get(self, result_id: str) -> StoredResult:
        if not result_id or len(result_id) > 64:
            raise ResultNotFoundError(result_id)
        now = self._clock()
        with self._lock:
            self._purge_expired_locked(now)
            item = self._entries.get(result_id)
            if item is not None:
                self._entries.move_to_end(result_id)
                return item
            if result_id in self._evicted:
                raise ResultExpiredError(result_id)
            raise ResultNotFoundError(result_id)

    def count(self) -> int:
        with self._lock:
            self._purge_expired_locked(self._clock())
            return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            now = self._clock()
            for rid in list(self._entries.keys()):
                self._entries.pop(rid, None)
                self._record_tombstone(rid, now)


class StudioRuntime:
    """Thread-safe model holder, inference gate, and bounded result store."""

    def __init__(
        self,
        *,
        catalog_config: SceneCatalogConfig | None = None,
        checkpoint_path: Path | None = None,
        siamese_checkpoint_path: Path | None = None,
        results_root: Path | None = None,
        tinycd_loader: Callable[[], tuple[object, dict]] | None = None,
        siamese_loader: Callable[[Path], object] | None = None,
        health_probe: Callable[[], dict] | None = None,
        max_results: int = DEFAULT_MAX_RESULTS,
        result_ttl_seconds: float = DEFAULT_RESULT_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.catalog_config = catalog_config or SceneCatalogConfig()
        self.manifest_cache = ManifestCache()
        self.checkpoint_path = (
            Path(checkpoint_path) if checkpoint_path is not None else (TINYCD_ARTIFACTS_ROOT / CHECKPOINT_NAME)
        )
        self.siamese_checkpoint_path = (
            Path(siamese_checkpoint_path) if siamese_checkpoint_path is not None else SIAMESE_CHECKPOINT_PATH
        )
        self.results_root = Path(results_root) if results_root is not None else None
        self._tinycd_loader = tinycd_loader
        self._siamese_loader = siamese_loader
        self._health_probe = health_probe

        self._tinycd_lock = threading.Lock()
        self._tinycd_model = None
        self._tinycd_meta: dict | None = None

        self._siamese_lock = threading.Lock()
        self._siamese_model = None

        self._inference_lock = threading.Lock()
        self.store = BoundedResultStore(
            max_entries=max_results,
            ttl_seconds=result_ttl_seconds,
            clock=clock,
        )

    def check_health(self) -> dict:
        """Check model readiness without running inference or leaking local paths."""
        if self._health_probe is not None:
            return self._health_probe()

        if self._tinycd_model is not None:
            ready = True
            reason = None
        else:
            src_root = TINYCD_ARTIFACTS_ROOT / f"tinycd-{UPSTREAM_COMMIT}"
            sources_ok = all((src_root / rel).is_file() for rel in MODEL_SOURCE_HASHES)
            ckpt_ok = self.checkpoint_path.is_file()
            ready = sources_ok and ckpt_ok
            if not ckpt_ok:
                reason = "Varsayılan TinyCD ağırlık dosyası bulunamadı."
            elif not sources_ok:
                reason = "Sabitlenmiş TinyCD model kaynak dosyaları eksik."
            else:
                reason = None

        return {
            "status": "ok" if ready else "unavailable",
            "ready": ready,
            "reason_tr": reason,
            "model": {
                "name": "TinyCD",
                "role": "default_temporal_swap",
                "checkpoint_file": CHECKPOINT_NAME,
                "epoch": EPOCH,
                "threshold": THRESHOLD,
                "decision": "p > 0.5",
                "direction": "T1 -> T2",
                "loaded": self._tinycd_model is not None,
            },
            "siamese_available": self.siamese_checkpoint_path.is_file(),
            "retention": {
                "max_results": self.store.max_entries,
                "ttl_seconds": int(self.store.ttl_seconds),
                "active_results": self.store.count(),
            },
        }

    def get_tinycd(self) -> tuple[object, dict]:
        """Thread-safe lazy singleton loader for the verified default TinyCD model."""
        if self._tinycd_model is not None:
            return self._tinycd_model, self._tinycd_meta or {}
        with self._tinycd_lock:
            if self._tinycd_model is None:
                if self._tinycd_loader is not None:
                    model, meta = self._tinycd_loader()
                else:
                    from change_detection.inference import tinycd as td

                    model, meta = td.load_model(self.checkpoint_path)
                self._tinycd_model = model
                self._tinycd_meta = meta
            return self._tinycd_model, self._tinycd_meta or {}

    def get_siamese(self, checkpoint_path: Path) -> object:
        """Thread-safe lazy singleton loader for Siamese U-Net (only called on first compare)."""
        if self._siamese_model is not None:
            return self._siamese_model
        with self._siamese_lock:
            if self._siamese_model is None:
                if self._siamese_loader is not None:
                    self._siamese_model = self._siamese_loader(checkpoint_path)
                else:
                    from change_detection.inference import tinycd as td

                    model, _ = td.load_siamese_model(checkpoint_path)
                    self._siamese_model = model
            return self._siamese_model

    def run_serialized(self, fn, *args, **kwargs):
        """Serialize CPU inference calls to keep memory bounded on 8 GB M2 MacBook Air."""
        with self._inference_lock:
            return fn(*args, **kwargs)

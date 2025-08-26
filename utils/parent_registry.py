"""
Local parent record registry for fast lookup without Qdrant payload index.

- Lazily loads a parents.jsonl file where each line is a JSON object
  with top-level keys: {"id": <str|int>, "payload": {...}}
"""

from __future__ import annotations

import json
import logging
from typing import Dict, Any, List, Optional
from pathlib import Path

logger = logging.getLogger(__name__)


class ParentRegistry:
    _instance: Optional["ParentRegistry"] = None

    def __init__(self, path: str):
        self.path = path
        self._loaded = False
        self._by_id: Dict[str, Dict[str, Any]] = {}

    @classmethod
    def get_instance(cls, path: str) -> "ParentRegistry":
        if cls._instance is None or cls._instance.path != path:
            cls._instance = ParentRegistry(path)
        return cls._instance

    def _load(self) -> None:
        if self._loaded:
            return
        p = Path(self.path)
        if not p.exists():
            logger.warning(f"ParentRegistry: file not found: {self.path}")
            self._loaded = True
            return
        try:
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        rid = obj.get("id")
                        if rid is None:
                            continue
                        rid_str = str(rid)
                        payload = obj.get("payload") or {}
                        self._by_id[rid_str] = {"id": rid_str, "payload": payload}
                    except Exception:
                        continue
            logger.info(f"ParentRegistry: loaded {len(self._by_id)} parents from {self.path}")
        except Exception as e:
            logger.warning(f"ParentRegistry: failed to load {self.path}: {e}")
        finally:
            self._loaded = True

    def get_by_ids(self, ids: List[str]) -> List[Dict[str, Any]]:
        self._load()
        results: List[Dict[str, Any]] = []
        if not self._by_id:
            return results
        for pid in ids:
            rec = self._by_id.get(str(pid))
            if rec:
                results.append(rec)
        return results


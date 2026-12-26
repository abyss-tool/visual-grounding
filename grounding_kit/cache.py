# -*- coding: utf-8 -*-
"""ref 快照与布局缓存。

* ref 绑定 snapshot_id，UI 变化后旧 ref 一律判 STALE_REF（对齐 agent-desktop 语义）；
* 布局缓存只缓存「候选集」，不缓存坐标点；滚动 / 动画期间强制 fresh 快照；
* 布局键 = screen_id + 窗口标题 + 树结构哈希 + 分辨率 + 查询摘要。
"""
from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .types import Candidate, ElementNode
from .utils import layout_hash, nodes_hash, short_hash


@dataclass
class SnapshotRecord:
    snapshot_id: str
    nodes: List[ElementNode] = field(default_factory=list)
    screen_id: str = ""
    app_id: str = ""
    window_title: str = ""
    tree_hash: str = ""
    layout_hash: str = ""
    created_at: float = field(default_factory=time.time)
    refs: Dict[str, Candidate] = field(default_factory=dict)


class SnapshotStore:
    """把无障碍树快照固化成可引用的 ref，并在 UI 变化后判定失效。"""
    def __init__(self, ttl_seconds: float = 30.0, max_snapshots: int = 32):
        self.ttl = ttl_seconds
        self.max_snapshots = max_snapshots
        self._store: "OrderedDict[str, SnapshotRecord]" = OrderedDict()
        self._counter = 0

    def put(self, nodes: List[ElementNode], *, screen_id: str = "", app_id: str = "",
            window_title: str = "", candidates: Optional[List[Candidate]] = None) -> SnapshotRecord:
        self._counter += 1
        sid = "s" + short_hash("%s-%s-%d" % (screen_id, app_id, self._counter))[:8]
        rec = SnapshotRecord(
            snapshot_id=sid, nodes=list(nodes), screen_id=screen_id, app_id=app_id,
            window_title=window_title, tree_hash=nodes_hash(nodes),
            layout_hash=layout_hash(screen_id, window_title, app_id),
        )
        for i, c in enumerate(candidates or []):
            ref = "@%s:e%d" % (sid, i)
            c.ref = ref
            c.snapshot_id = sid
            rec.refs[ref] = c
        self._store[sid] = rec
        self._store.move_to_end(sid)
        while len(self._store) > self.max_snapshots:
            self._store.popitem(last=False)
        return rec

    def get(self, snapshot_id: str) -> Optional[SnapshotRecord]:
        rec = self._store.get(snapshot_id)
        if rec and time.time() - rec.created_at > self.ttl:
            return None
        return rec

    def resolve(self, ref: str) -> Tuple[Optional[Candidate], bool]:
        """返回 (候选, 是否 stale)。"""
        sid = ref.split(":")[0].lstrip("@") if ":" in ref else ref.lstrip("@")
        rec = self.get(sid)
        if rec is None:
            return None, True
        cand = rec.refs.get(ref)
        return cand, cand is None

    def is_stale(self, ref: str, current_nodes: List[ElementNode]) -> bool:
        sid = ref.split(":")[0].lstrip("@") if ":" in ref else ref.lstrip("@")
        rec = self.get(sid)
        if rec is None:
            return True
        return rec.tree_hash != nodes_hash(current_nodes)

    def invalidate(self, screen_id: str = "") -> None:
        if not screen_id:
            self._store.clear()
            return
        for sid in [k for k, v in self._store.items() if v.screen_id == screen_id]:
            self._store.pop(sid, None)


class LayoutCache:
    """候选集缓存：以布局哈希为键，UI 一变即失效。"""
    def __init__(self, ttl_seconds: float = 5.0, max_entries: int = 128):
        self.ttl = ttl_seconds
        self._data: "OrderedDict[str, Tuple[float, List[Candidate]]]" = OrderedDict()
        self._max = max_entries
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(query: Any, nodes: List[ElementNode], shot: Any) -> str:
        return layout_hash(
            query.screen_id, shot.layout_hash if shot else "", nodes_hash(nodes),
            tuple(query.screen_size), query.instruction, query.text_hint,
            query.role_hint, query.action_type.value,
            query.region.as_tuple() if query.region else None,
        )

    def get(self, key: str) -> Optional[List[Candidate]]:
        item = self._data.get(key)
        if item and time.time() - item[0] <= self.ttl:
            self.hits += 1
            self._data.move_to_end(key)
            return item[1]
        self.misses += 1
        return None

    def put(self, key: str, candidates: List[Candidate]) -> None:
        self._data[key] = (time.time(), list(candidates))
        self._data.move_to_end(key)
        while len(self._data) > self._max:
            self._data.popitem(last=False)

    def invalidate(self) -> None:
        self._data.clear()

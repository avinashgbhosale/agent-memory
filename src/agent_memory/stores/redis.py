"""Redis storage with RediSearch or a built-in inverted index."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Collection, Sequence
from datetime import datetime
from importlib import import_module
from threading import Lock
from typing import Any

from ..text import searchable, tokenize
from ..types import Decision, MemoryKind, MemoryRecord, Scope, ScoredRecord, Trust
from ._server import decision_fields, record_fields, scope_parts, to_decision, to_record, to_ts

_UNINDEX = """
local function unindex(key)
    local indexes = redis.call('HGET', key, 'indexes')
    if not indexes then return 0 end
    for _, index in ipairs(cjson.decode(indexes)) do
        redis.call('SREM', index, key)
    end
    return 1
end
"""

_PUT = (
    _UNINDEX
    + """
unindex(KEYS[1])
redis.call('HSET', KEYS[1], 'payload', ARGV[1], 'scope', ARGV[2], 'words', ARGV[3],
           'last_used_at', ARGV[4], 'use_count', ARGV[5], 'indexes', ARGV[6])
for _, index in ipairs(cjson.decode(ARGV[6])) do
    redis.call('SADD', index, KEYS[1])
end
"""
)

_DELETE = (
    _UNINDEX
    + """
local removed = {}
local keys = KEYS
if ARGV[1] == 'scope' then keys = redis.call('SMEMBERS', KEYS[1]) end
for _, key in ipairs(keys) do
    if unindex(key) == 1 then
        redis.call('DEL', key)
        table.insert(removed, key)
    end
end
return removed
"""
)

_TOUCH = """
for _, key in ipairs(KEYS) do
    if redis.call('EXISTS', key) == 1 then
        redis.call('HSET', key, 'last_used_at', ARGV[1])
        redis.call('HINCRBY', key, 'use_count', 1)
    end
end
"""

_READ = """
local records, seen = {}, {}
local function read(key)
    if seen[key] then return end
    seen[key] = true
    local fields = redis.call('HMGET', key, 'payload', 'last_used_at', 'use_count')
    if fields[1] then table.insert(records, fields) end
end

local scopes = tonumber(ARGV[2])
if ARGV[1] == 'words' then
    for i = 1, scopes do
        for j = scopes + 1, #KEYS do
            for _, key in ipairs(redis.call('SINTER', KEYS[i], KEYS[j])) do read(key) end
        end
    end
elseif ARGV[1] == 'records' then
    for j = scopes + 1, #KEYS do
        for i = 1, scopes do
            if redis.call('SISMEMBER', KEYS[i], KEYS[j]) == 1 then
                read(KEYS[j])
                break
            end
        end
    end
else
    for _, index in ipairs(KEYS) do
        for _, key in ipairs(redis.call('SMEMBERS', index)) do read(key) end
    end
end
return records
"""

_APPEND = """
redis.call('INCR', KEYS[1])
local seq = redis.call('GET', KEYS[1])
redis.call('ZADD', KEYS[2], 0, string.rep('0', 19 - #seq) .. seq .. ARGV[1])
"""


class RedisStore:
    """Thread-safe store for a standalone Redis server (Redis 6.2 or newer).

    Uses redis-py's connection pool. Each mutation updates the record and its
    indexes atomically. RediSearch is detected on first use unless explicitly
    enabled or disabled with `use_redisearch`.
    """

    def __init__(
        self, url: str, *, prefix: str = "agent_memory", use_redisearch: bool | None = None
    ) -> None:
        if not prefix:
            raise ValueError("prefix must not be empty")
        try:
            redis = import_module("redis")
        except ImportError as exc:
            raise ImportError('RedisStore requires pip install "agent-memory[redis]"') from exc
        self._client = redis.Redis.from_url(url, decode_responses=True, protocol=2)
        self._response_error: type[Exception] = redis.exceptions.ResponseError
        self._prefix = f"{prefix}:"
        self._document_prefix = f"{self._prefix}record:"
        self._index = f"{self._prefix}search"
        self._use_redisearch = use_redisearch
        self._index_ready = False
        self._ready = False
        self._lock = Lock()

    def _initialize(self) -> None:
        with self._lock:
            if self._ready:
                return
            version_key = f"{self._prefix}schema_version"
            self._client.set(version_key, "1", nx=True)
            version = self._client.get(version_key)
            if version != "1":
                raise RuntimeError(f"Unsupported RedisStore schema version: {version}")
            if self._use_redisearch is not False:
                try:
                    self._client.execute_command(
                        "FT.CREATE",
                        self._index,
                        "ON",
                        "HASH",
                        "PREFIX",
                        1,
                        self._document_prefix,
                        "SCHEMA",
                        "scope",
                        "TAG",
                        "words",
                        "TAG",
                    )
                except self._response_error as exc:
                    message = str(exc).lower()
                    if "unknown command" in message and self._use_redisearch is None:
                        self._use_redisearch = False
                    elif message != "index already exists":
                        raise
                if self._use_redisearch is not False:
                    self._use_redisearch = True
            self._ready = True

    def _run(self, script: str, keys: Sequence[str], *args: str) -> Any:
        self._initialize()
        return self._client.eval(script, len(keys), *keys, *args)

    def _document(self, record_id: str) -> str:
        return self._document_prefix + _tag(record_id)

    def _scope_index(self, tag: str) -> str:
        return f"{self._prefix}scope:{tag}"

    def _word_index(self, tag: str) -> str:
        return f"{self._prefix}word:{tag}"

    def _read(
        self, indexes: Sequence[str], *, mode: str = "scope", matches: Sequence[str] = ()
    ) -> list[MemoryRecord]:
        rows = self._run(_READ, [*indexes, *matches], mode, str(len(indexes)))
        return [_record(*row) for row in rows]

    def put(self, record: MemoryRecord) -> None:
        scope = _scope_tag(scope_parts(record.scope))
        words = sorted({_tag(word) for word in tokenize(searchable(record.text, record.key))})
        indexes = [
            self._scope_index(scope),
            *(f"{self._prefix}contains:{tag}" for tag in _visible_tags(record.scope)),
            *(self._word_index(tag) for tag in words),
        ]
        if record.supersedes is not None:
            indexes.append(f"{self._prefix}successor:{_tag(record.supersedes)}")
        fields = record_fields(record)
        at = fields.pop("last_used_at")
        count = fields.pop("use_count")
        self._run(
            _PUT,
            [self._document(record.id)],
            json.dumps(fields),
            scope,
            ",".join(words),
            "" if at is None else str(at),
            str(count),
            json.dumps(indexes),
        )

    def get(self, record_id: str) -> MemoryRecord | None:
        self._initialize()
        row = self._client.hmget(self._document(record_id), "payload", "last_used_at", "use_count")
        return _record(*row) if row[0] is not None else None

    def query(
        self,
        scope: Scope,
        *,
        exact_scope: bool = False,
        kinds: Collection[MemoryKind] | None = None,
        trusts: Collection[Trust] | None = None,
        key: str | None = None,
        fingerprint: str | None = None,
        as_of: datetime | None = None,
        include_invalid: bool = False,
        limit: int | None = None,
    ) -> list[MemoryRecord]:
        tags = [_scope_tag(scope_parts(scope))] if exact_scope else _visible_tags(scope)
        records = [
            record
            for record in self._read([self._scope_index(tag) for tag in tags])
            if _matches(record, kinds, trusts, as_of, include_invalid)
            and (key is None or key == record.key)
            and (fingerprint is None or fingerprint == record.fingerprint)
        ]
        records.sort(key=lambda record: record.created_at, reverse=True)
        return records[:limit]

    def search(
        self,
        scope: Scope,
        text: str,
        *,
        kinds: Collection[MemoryKind] | None = None,
        trusts: Collection[Trust] | None = None,
        as_of: datetime | None = None,
        limit: int = 20,
    ) -> list[ScoredRecord]:
        terms = set(tokenize(text))
        if not terms or limit == 0:
            return []
        self._initialize()
        tags = _visible_tags(scope)
        words = sorted({_tag(word) for word in terms})
        indexes = [self._scope_index(tag) for tag in tags]
        if self._use_redisearch and self._index_available():
            records = self._search_index(tags, words, indexes)
        else:
            records = self._read(
                indexes, mode="words", matches=[self._word_index(word) for word in words]
            )
        hits = []
        for record in records:
            if not _matches(record, kinds, trusts, as_of, False):
                continue
            counts = Counter(tokenize(searchable(record.text, record.key)))
            score = sum(counts[term] for term in terms)
            if score:
                hits.append(ScoredRecord(record, float(score)))
        hits.sort(key=lambda hit: (hit.score, hit.record.created_at), reverse=True)
        return hits[:limit]

    def _index_available(self) -> bool:
        if not self._index_ready:
            info = self._client.execute_command("FT.INFO", self._index)
            self._index_ready = not bool(
                int(dict(zip(info[::2], info[1::2], strict=True))["indexing"])
            )
        return self._index_ready

    def _search_index(
        self, scopes: list[str], words: list[str], indexes: list[str]
    ) -> list[MemoryRecord]:
        query = f"@scope:{{{'|'.join(scopes)}}} @words:{{{'|'.join(words)}}}"
        page, cursor = self._client.execute_command(
            "FT.AGGREGATE",
            self._index,
            query,
            "LOAD",
            1,
            "@__key",
            "WITHCURSOR",
            "COUNT",
            512,
            "DIALECT",
            2,
        )
        records: dict[str, MemoryRecord] = {}
        try:
            while True:
                keys = [row[1] for row in page[1:] if row and row[1] is not None]
                for record in self._read(indexes, mode="records", matches=keys):
                    records[record.id] = record
                if not cursor:
                    break
                page, cursor = self._client.execute_command(
                    "FT.CURSOR", "READ", self._index, cursor
                )
        finally:
            if cursor:
                self._client.execute_command("FT.CURSOR", "DEL", self._index, cursor)
        return list(records.values())

    def successors(self, record_id: str) -> list[MemoryRecord]:
        return self._read([f"{self._prefix}successor:{_tag(record_id)}"])

    def touch(self, record_ids: Sequence[str], at: datetime) -> None:
        if record_ids:
            self._run(
                _TOUCH, [self._document(record_id) for record_id in record_ids], str(to_ts(at))
            )

    def delete(self, record_ids: Sequence[str]) -> int:
        if not record_ids:
            return 0
        return len(
            self._run(_DELETE, [self._document(record_id) for record_id in record_ids], "ids")
        )

    def delete_scope(self, scope: Scope) -> list[str]:
        index = f"{self._prefix}contains:{_scope_tag(scope_parts(scope))}"
        return [
            bytes.fromhex(key[len(self._document_prefix) + 1 :]).decode()
            for key in self._run(_DELETE, [index], "scope")
        ]

    def append_decision(self, decision: Decision) -> None:
        tag = _scope_tag(scope_parts(decision.scope))
        self._run(
            _APPEND,
            [f"{self._prefix}decision_seq", f"{self._prefix}decisions:{tag}"],
            json.dumps(decision_fields(decision)),
        )

    def decisions(
        self, scope: Scope, *, record_id: str | None = None, limit: int | None = None
    ) -> list[Decision]:
        self._initialize()
        indexes = [f"{self._prefix}decisions:{tag}" for tag in _visible_tags(scope)]
        entries = self._client.execute_command("ZUNION", len(indexes), *indexes)
        decisions = [to_decision(json.loads(entry[19:])) for entry in entries]
        return [
            decision
            for decision in decisions
            if record_id is None or record_id in (decision.record_id, decision.related_id)
        ][:limit]

    def close(self) -> None:
        self._client.close()


def _tag(text: str) -> str:
    return "x" + text.encode().hex()


def _scope_tag(parts: tuple[str | None, ...]) -> str:
    return _tag(json.dumps(parts))


def _visible_tags(scope: Scope) -> list[str]:
    agents = (None,) if scope.agent is None else (None, scope.agent)
    sessions = (None,) if scope.session is None else (None, scope.session)
    return [
        _scope_tag((scope.tenant, scope.user, agent, session))
        for agent in agents
        for session in sessions
    ]


def _record(payload: str, at: str, count: str) -> MemoryRecord:
    fields = json.loads(payload)
    fields["last_used_at"] = int(at) if at else None
    fields["use_count"] = int(count)
    return to_record(fields)


def _matches(
    record: MemoryRecord,
    kinds: Collection[MemoryKind] | None,
    trusts: Collection[Trust] | None,
    as_of: datetime | None,
    include_invalid: bool,
) -> bool:
    return (
        (kinds is None or record.kind in kinds)
        and (trusts is None or record.trust in trusts)
        and (record.valid_at(as_of) if as_of is not None else include_invalid or record.is_current)
    )

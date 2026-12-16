"""SQLite persistence layer for documents, chunks, sessions, traces, and Vision cache."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from studybuddy.core.models import (
    ChatMessage,
    ChunkMetadata,
    DocumentChunk,
    DocumentRecord,
    QueryTrace,
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class AppDatabase:
    """Zero-infra SQLite store backing StudyBuddy v2."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a foreign-key-enabled SQLite connection and close it cleanly."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        """Create all core tables and indexes if they do not exist yet."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    source_title TEXT NOT NULL,
                    collection TEXT NOT NULL,
                    source_scope TEXT NOT NULL,
                    session_id TEXT,
                    file_sha256 TEXT NOT NULL DEFAULT '',
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    vision_pages_used INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    collection TEXT NOT NULL,
                    source_scope TEXT NOT NULL,
                    session_id TEXT,
                    page_number INTEGER,
                    text TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_scope_collection
                    ON chunks(source_scope, collection, session_id);

                CREATE TABLE IF NOT EXISTS vision_cache (
                    file_sha256 TEXT NOT NULL,
                    page_num INTEGER NOT NULL,
                    markdown_text TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (file_sha256, page_num)
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_session
                    ON messages(session_id, id);

                CREATE TABLE IF NOT EXISTS query_traces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trace_id TEXT UNIQUE NOT NULL,
                    session_id TEXT NOT NULL,
                    trace_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_traces_session
                    ON query_traces(session_id, id DESC);
                """
            )

    def upsert_document(self, doc: DocumentRecord, chunks: list[DocumentChunk]) -> None:
        """Insert or replace a document record along with its chunks."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, source_title, collection, source_scope, session_id,
                    file_sha256, chunk_count, vision_pages_used, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    source_title = excluded.source_title,
                    collection = excluded.collection,
                    source_scope = excluded.source_scope,
                    session_id = excluded.session_id,
                    file_sha256 = excluded.file_sha256,
                    chunk_count = excluded.chunk_count,
                    vision_pages_used = excluded.vision_pages_used,
                    created_at = excluded.created_at
                """,
                (
                    doc.doc_id,
                    doc.source_title,
                    doc.collection,
                    doc.source_scope,
                    doc.session_id,
                    doc.file_sha256,
                    doc.chunk_count,
                    doc.vision_pages_used,
                    doc.created_at,
                ),
            )
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc.doc_id,))
            conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, doc_id, collection, source_scope, session_id,
                    page_number, text, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk.metadata.chunk_id,
                        chunk.metadata.doc_id,
                        chunk.metadata.collection,
                        chunk.metadata.source_scope,
                        chunk.metadata.session_id,
                        chunk.metadata.page_number,
                        chunk.text,
                        chunk.metadata.model_dump_json(),
                    )
                    for chunk in chunks
                ],
            )

    def get_chunks(
        self,
        scope: str | None = None,
        collections: list[str] | None = None,
        session_id: str | None = None,
        doc_id: str | None = None,
    ) -> list[DocumentChunk]:
        """Return chunks filtered by scope, collection list, session_id, or doc_id."""
        clauses: list[str] = []
        params: list[Any] = []

        if doc_id is not None:
            clauses.append("doc_id = ?")
            params.append(doc_id)

        if scope == "persistent":
            p_sql, p_params = _persistent_clause(collections)
            clauses.append(p_sql)
            params.extend(p_params)
        elif scope == "session":
            if not session_id:
                return []
            clauses.append("(source_scope = 'session' AND session_id = ?)")
            params.append(session_id)
        elif scope == "combined":
            p_sql, p_params = _persistent_clause(collections)
            if session_id:
                clauses.append(f"({p_sql} OR (source_scope = 'session' AND session_id = ?))")
                params.extend(p_params)
                params.append(session_id)
            else:
                clauses.append(p_sql)
                params.extend(p_params)
        elif scope is not None:
            raise ValueError(f"Unsupported scope: {scope!r}")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"SELECT text, metadata_json FROM chunks {where_sql} ORDER BY rowid ASC"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        return [
            DocumentChunk(
                text=row["text"],
                metadata=ChunkMetadata.model_validate_json(row["metadata_json"]),
            )
            for row in rows
        ]

    def list_documents(
        self,
        scope: str | None = None,
        collection: str | None = None,
        session_id: str | None = None,
    ) -> list[DocumentRecord]:
        """List stored documents with optional scope, collection, or session filters."""
        clauses: list[str] = []
        params: list[Any] = []

        if scope is not None:
            clauses.append("source_scope = ?")
            params.append(scope)
        if collection is not None:
            clauses.append("collection = ?")
            params.append(collection)
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"SELECT * FROM documents {where_sql} ORDER BY created_at DESC"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        return [
            DocumentRecord(
                doc_id=row["doc_id"],
                source_title=row["source_title"],
                collection=row["collection"],
                source_scope=row["source_scope"],
                session_id=row["session_id"],
                file_sha256=row["file_sha256"],
                chunk_count=row["chunk_count"],
                vision_pages_used=row["vision_pages_used"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def list_collections(self) -> list[dict[str, Any]]:
        """Group persistent documents by collection with counts and document summaries."""
        docs = self.list_documents(scope="persistent")
        grouped: dict[str, list[DocumentRecord]] = {}
        for doc in docs:
            grouped.setdefault(doc.collection, []).append(doc)

        return [
            {
                "collection": name,
                "doc_count": len(col_docs),
                "chunk_count": sum(d.chunk_count for d in col_docs),
                "documents": col_docs,
            }
            for name, col_docs in sorted(grouped.items())
        ]

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document and its cascaded chunks; return True if a row was removed."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return cursor.rowcount > 0

    def delete_session(self, session_id: str) -> None:
        """Delete a session's messages, uploaded session documents, and session record."""
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM documents WHERE source_scope = 'session' AND session_id = ?",
                (session_id,),
            )
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))

    def get_vision_cache(self, file_sha256: str, page_num: int) -> str | None:
        """Return cached Vision Markdown for `(file_sha256, page_num)` if available."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT markdown_text FROM vision_cache WHERE file_sha256 = ? AND page_num = ?",
                (file_sha256, page_num),
            ).fetchone()
        return str(row["markdown_text"]) if row is not None else None

    def set_vision_cache(self, file_sha256: str, page_num: int, markdown_text: str) -> None:
        """Store or overwrite cached Vision Markdown for `(file_sha256, page_num)`."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO vision_cache (file_sha256, page_num, markdown_text, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(file_sha256, page_num) DO UPDATE SET
                    markdown_text = excluded.markdown_text,
                    created_at = excluded.created_at
                """,
                (file_sha256, page_num, markdown_text, _utc_now_iso()),
            )

    def add_message(self, message: ChatMessage) -> None:
        """Append a chat message to a session, creating the session row if needed."""
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO sessions (session_id, created_at) VALUES (?, ?)",
                (message.session_id, message.created_at),
            )
            conn.execute(
                """
                INSERT INTO messages (session_id, role, content, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (message.session_id, message.role, message.content, message.created_at),
            )

    def get_messages(self, session_id: str, limit: int | None = None) -> list[ChatMessage]:
        """Return session messages in chronological order, optionally keeping the last N."""
        with self._connect() as conn:
            if limit is None:
                rows = conn.execute(
                    """
                    SELECT session_id, role, content, created_at
                    FROM messages
                    WHERE session_id = ?
                    ORDER BY id ASC
                    """,
                    (session_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT session_id, role, content, created_at
                    FROM (
                        SELECT id, session_id, role, content, created_at
                        FROM messages
                        WHERE session_id = ?
                        ORDER BY id DESC
                        LIMIT ?
                    )
                    ORDER BY id ASC
                    """,
                    (session_id, limit),
                ).fetchall()

        return [
            ChatMessage(
                session_id=row["session_id"],
                role=row["role"],
                content=row["content"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def save_trace(self, trace: QueryTrace) -> None:
        """Persist a QueryTrace JSON snapshot."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO query_traces (trace_id, session_id, trace_json, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(trace_id) DO UPDATE SET
                    trace_json = excluded.trace_json
                """,
                (trace.trace_id, trace.session_id, trace.model_dump_json(), _utc_now_iso()),
            )

    def list_traces(self, session_id: str | None = None, limit: int = 50) -> list[QueryTrace]:
        """Return most recent QueryTraces, optionally filtered by session_id."""
        with self._connect() as conn:
            if session_id is not None:
                rows = conn.execute(
                    """
                    SELECT trace_json
                    FROM query_traces
                    WHERE session_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (session_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT trace_json
                    FROM query_traces
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()

        return [QueryTrace.model_validate_json(row["trace_json"]) for row in rows]


def _persistent_clause(collections: list[str] | None) -> tuple[str, list[Any]]:
    """Build a parameterized SQL condition for persistent-scope chunks."""
    if collections is None:
        return "(source_scope = 'persistent')", []
    if len(collections) == 0:
        return "(0 = 1)", []
    placeholders = ", ".join("?" for _ in collections)
    return f"(source_scope = 'persistent' AND collection IN ({placeholders}))", list(collections)

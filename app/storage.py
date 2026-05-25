"""Persistence layer for parsed document outputs."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import Settings, get_settings
from app.schemas import ParsedDocument

logger = logging.getLogger(__name__)


class DocumentStorage:
    """Store and retrieve parsed documents using JSON or PostgreSQL."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        """
        Initialize storage backend.

        Args:
            settings: Optional settings override; uses global settings if None.
        """
        self.settings = settings or get_settings()
        self._postgres_conn = None

    def save(self, document: ParsedDocument, document_id: Optional[str] = None) -> str:
        """
        Persist a parsed document.

        Args:
            document: Structured parse result.
            document_id: Optional identifier; auto-generated if omitted.

        Returns:
            str: Storage record identifier.
        """
        record_id = document_id or datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%S%f"
        )
        if self.settings.storage_backend == "postgres":
            return self._save_postgres(record_id, document)
        return self._save_json(record_id, document)

    def _save_json(self, record_id: str, document: ParsedDocument) -> str:
        """
        Append document to JSONL output file.

        Args:
            record_id: Unique record identifier.
            document: Parsed document payload.

        Returns:
            str: Record identifier.
        """
        path = self.settings.outputs_json_path
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "id": record_id,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "document": document.model_dump(mode="json"),
        }
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        logger.info("Saved document to JSONL: id=%s path=%s", record_id, path)
        return record_id

    def _save_postgres(self, record_id: str, document: ParsedDocument) -> str:
        """
        Save document to PostgreSQL (optional backend).

        Args:
            record_id: Unique record identifier.
            document: Parsed document payload.

        Returns:
            str: Record identifier.

        Raises:
            RuntimeError: If PostgreSQL DSN is not configured.
        """
        if not self.settings.postgres_dsn:
            raise RuntimeError(
                "POSTGRES_DSN is required when storage_backend=postgres"
            )
        try:
            import psycopg2
            from psycopg2.extras import Json
        except ImportError as exc:
            raise RuntimeError(
                "psycopg2 is required for PostgreSQL storage"
            ) from exc

        conn = psycopg2.connect(self.settings.postgres_dsn)
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS parsed_documents (
                        id TEXT PRIMARY KEY,
                        saved_at TIMESTAMPTZ NOT NULL,
                        payload JSONB NOT NULL
                    )
                    """
                )
                cursor.execute(
                    """
                    INSERT INTO parsed_documents (id, saved_at, payload)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (id) DO UPDATE SET payload = EXCLUDED.payload
                    """,
                    (
                        record_id,
                        datetime.now(timezone.utc),
                        Json(document.model_dump(mode="json")),
                    ),
                )
            conn.commit()
        finally:
            conn.close()
        return record_id

    def list_recent(self, limit: int = 10) -> List[Dict[str, Any]]:
        """
        List recent parsed documents from JSON storage.

        Args:
            limit: Maximum number of records to return.

        Returns:
            List[Dict[str, Any]]: Recent document records.
        """
        path = self.settings.outputs_json_path
        if not path.exists():
            return []
        records: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records[-limit:]

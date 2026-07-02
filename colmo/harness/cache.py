from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

from colmo.harness.adapters.base import LLMResponse


class ResponseCache:
  """SQLite cache keyed by (model, prompt_hash, temperature)."""

  def __init__(self, path: str | Path):
    self.path = Path(path)
    self.path.parent.mkdir(parents=True, exist_ok=True)
    self._init_db()

  def _init_db(self) -> None:
    with sqlite3.connect(self.path) as conn:
      conn.execute(
        """
        CREATE TABLE IF NOT EXISTS responses (
          model TEXT NOT NULL,
          prompt_hash TEXT NOT NULL,
          temperature REAL NOT NULL,
          response_json TEXT NOT NULL,
          created_at REAL DEFAULT (strftime('%s','now')),
          PRIMARY KEY (model, prompt_hash, temperature)
        )
        """
      )

  def _hash(self, prompt_key: str) -> str:
    return hashlib.sha256(prompt_key.encode()).hexdigest()

  def get(self, model: str, prompt_key: str, temperature: float) -> LLMResponse | None:
    prompt_hash = self._hash(prompt_key)
    with sqlite3.connect(self.path) as conn:
      row = conn.execute(
        "SELECT response_json FROM responses WHERE model=? AND prompt_hash=? AND temperature=?",
        (model, prompt_hash, temperature),
      ).fetchone()
    if not row:
      return None
    data = json.loads(row[0])
    return LLMResponse(**data)

  def put(self, model: str, prompt_key: str, temperature: float, response: LLMResponse) -> None:
    prompt_hash = self._hash(prompt_key)
    with sqlite3.connect(self.path) as conn:
      conn.execute(
        """
        INSERT OR REPLACE INTO responses (model, prompt_hash, temperature, response_json)
        VALUES (?, ?, ?, ?)
        """,
        (model, prompt_hash, temperature, json.dumps(asdict(response))),
      )

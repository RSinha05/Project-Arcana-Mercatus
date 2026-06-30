"""
prince_engine.journal
========================
Decision journal: every validated (accepted OR rejected) signal gets a
row, so "why didn't the engine trade X" is answerable from a query, not
from re-running the pipeline and hoping it's reproducible.

This implementation is SQLite, not Supabase. This project's memory
describes a 6-table Supabase schema from prior sessions, but Supabase
needs a project URL and an API key to connect to, neither of which
exist in this session (and Supabase's REST endpoint isn't reachable from
the bash sandbox in any case -- same network constraint as everything
else in this project that needs an external API). SQLite gives a real,
runnable, inspectable journal today; `to_supabase_insert_payload()`
below produces exactly the row shape a Supabase REST insert would want,
so swapping the storage backend later is a one-function change, not a
schema redesign.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime

from prince_engine.pas import PASResult
from prince_engine.portfolio import PositionSize
from prince_engine.signals import TradeHypothesis
from prince_engine.validator import ValidationResult

SCHEMA = """
CREATE TABLE IF NOT EXISTS decision_journal (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity_id TEXT NOT NULL,
    evaluation_date TEXT NOT NULL,
    module TEXT,
    direction TEXT,
    conviction_0_1 REAL,
    regime_at_signal TEXT,
    rationale TEXT,
    pas_score_0_1 REAL,
    pas_effective_confidence REAL,
    kelly_fraction_applied REAL,
    raw_kelly_pct_of_capital REAL,
    capped_pct_of_capital REAL,
    accepted INTEGER NOT NULL,
    rejection_reason TEXT,
    validation_detail TEXT,
    recorded_at TEXT NOT NULL
);
"""


class DecisionJournal:
    def __init__(self, db_path: str = ":memory:"):
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path)
        self._conn.execute(SCHEMA)
        self._conn.commit()

    def record(
        self,
        hypothesis: TradeHypothesis,
        pas_result: PASResult,
        position: PositionSize,
        validation: ValidationResult,
        evaluation_date: date,
    ) -> int:
        row = (
            hypothesis.entity_id, evaluation_date.isoformat(), hypothesis.module,
            hypothesis.direction.value, hypothesis.conviction_0_1, hypothesis.regime_at_signal.value,
            hypothesis.rationale, pas_result.pas_score_0_1, pas_result.effective_confidence,
            position.kelly_fraction_applied, position.raw_kelly_pct_of_capital, position.capped_pct_of_capital,
            int(validation.accepted), validation.rejection_reason.value if validation.rejection_reason else None,
            validation.detail, datetime.now().isoformat(),
        )
        cur = self._conn.execute(
            "INSERT INTO decision_journal (entity_id, evaluation_date, module, direction, conviction_0_1, "
            "regime_at_signal, rationale, pas_score_0_1, pas_effective_confidence, kelly_fraction_applied, "
            "raw_kelly_pct_of_capital, capped_pct_of_capital, accepted, rejection_reason, validation_detail, "
            "recorded_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            row,
        )
        self._conn.commit()
        return cur.lastrowid

    def fetch_all(self) -> list[dict]:
        cur = self._conn.execute("SELECT * FROM decision_journal ORDER BY id")
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def fetch_accepted(self) -> list[dict]:
        return [r for r in self.fetch_all() if r["accepted"]]

    @staticmethod
    def to_supabase_insert_payload(row: dict) -> str:
        """The exact JSON body a Supabase REST `POST /decision_journal` insert
        would take. Not called anywhere in this session (no project URL/key
        to send it to) -- here so the migration is copy-paste, not a redesign."""
        payload = {k: v for k, v in row.items() if k != "id"}
        return json.dumps(payload)

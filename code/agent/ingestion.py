"""P1.1 Deterministic Read-Only Dataset Ingestion for UOCA-v3.2.

Enforces the 8-SQLite-database allowlist (strictly ignoring untracked
`deliveries.sqlite`), read-only URI connection (`?mode=ro`), schema and
referential-integrity validation, and canonical shuffle-invariant ordering.
"""

from __future__ import annotations

import csv
import hashlib
import re
import sqlite3
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Any

from agent.models import MarketingRequest

ALLOWED_SQLITE_DBS: tuple[str, ...] = (
    "ab_tests.sqlite",
    "ad_limits.sqlite",
    "ads.sqlite",
    "case_scopes.sqlite",
    "delivery_report.sqlite",
    "outcome_reports.sqlite",
    "secondary_reports.sqlite",
    "video_segment_metrics.sqlite",
)

_EXPECTED_TABLE_SCHEMAS: Mapping[str, tuple[str, tuple[str, ...]]] = {
    "ab_tests.sqlite": (
        "ab_tests",
        (
            "comparison_id",
            "arm_id",
            "delivery_id",
            "assignment_method",
            "changed_element",
            "held_fixed",
            "reported_on",
        ),
    ),
    "ad_limits.sqlite": (
        "ad_limits",
        (
            "limit_id",
            "scope_id",
            "ad_id",
            "max_spend_usd",
            "remaining_capacity",
            "effective_on",
            "reported_on",
            "reason",
        ),
    ),
    "ads.sqlite": (
        "ads",
        ("ad_id", "campaign_id", "ad_copy", "cta", "media_path", "ad_source", "brand"),
    ),
    "case_scopes.sqlite": (
        "case_scopes",
        (
            "scope_id",
            "case_id",
            "country",
            "region",
            "audience",
            "platform",
            "channel",
            "device",
            "os",
            "language",
            "age_band",
            "eligible",
            "max_spend_usd",
        ),
    ),
    "delivery_report.sqlite": (
        "delivery_report",
        (
            "delivery_id",
            "scope_id",
            "delivery_date",
            "impressions",
            "clicks",
            "interactions",
            "video_starts",
            "spend_usd",
            "ad_id",
        ),
    ),
    "outcome_reports.sqlite": (
        "outcome_reports",
        (
            "report_id",
            "delivery_id",
            "event",
            "stage",
            "count",
            "reported_on",
            "settles_on",
            "measurement_definition",
        ),
    ),
    "secondary_reports.sqlite": (
        "secondary_reports",
        (
            "report_id",
            "delivery_id",
            "metric",
            "numerator",
            "denominator",
            "window_days",
            "reported_on",
            "settles_on",
        ),
    ),
    "video_segment_metrics.sqlite": (
        "video_segment_metrics",
        (
            "segment_report_id",
            "delivery_id",
            "segment_start_ms",
            "segment_end_ms",
            "playbacks_at_start",
            "playbacks_at_end",
            "cta_clicks",
            "reported_on",
        ),
    ),
}

_REQUEST_CSV_COLUMNS: tuple[str, ...] = (
    "case_id",
    "campaign_id",
    "question",
    "as_of",
    "decision_deadline",
    "budget_usd",
    "objective",
    "success_event",
    "outcome_value_usd",
    "incentive_cost_usd",
    "secondary_metric",
    "secondary_operator",
    "secondary_limit_pct",
)

_ID_NUM_RE = re.compile(r"^(.*?)_(\d+)$")
_CAMPAIGN_ID_LINE_RE = re.compile(r"^- \*\*Campaign ID\*\*\s+`([^`]+)`\s*$", re.MULTILINE)


@dataclass(frozen=True)
class RawDatasetSnapshot:
    """Immutable canonically sorted snapshot of the entire UOCA-v3.2 dataset."""

    ab_tests: tuple[MappingProxyType[str, Any], ...]
    ad_limits: tuple[MappingProxyType[str, Any], ...]
    ads: tuple[MappingProxyType[str, Any], ...]
    case_scopes: tuple[MappingProxyType[str, Any], ...]
    delivery_report: tuple[MappingProxyType[str, Any], ...]
    outcome_reports: tuple[MappingProxyType[str, Any], ...]
    secondary_reports: tuple[MappingProxyType[str, Any], ...]
    video_segment_metrics: tuple[MappingProxyType[str, Any], ...]
    scored_requests: tuple[MarketingRequest, ...]
    sample_requests: tuple[MarketingRequest, ...]
    raw_briefs: MappingProxyType[str, tuple[str, str, str]]
    media_inventory: MappingProxyType[str, str]


def _natural_id_key(value: str) -> tuple[str, int, str]:
    match = _ID_NUM_RE.match(value)
    if match:
        return (match.group(1), int(match.group(2)), value)
    return (value, -1, value)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parse_pct_value(raw_value: str) -> Decimal | int:
    stripped = raw_value.strip()
    if not stripped:
        raise ValueError("secondary_limit_pct must not be empty")
    dec = Decimal(stripped)
    if dec == dec.to_integral_value():
        return int(dec)
    return dec


def _open_readonly_sqlite(db_path: Path) -> sqlite3.Connection:
    resolved = db_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Required allowlisted SQLite database not found: {resolved}")
    uri = f"file:{resolved.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _load_sqlite_table(
    db_path: Path, expected_table: str, expected_cols: tuple[str, ...]
) -> list[dict[str, Any]]:
    conn = _open_readonly_sqlite(db_path)
    try:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if expected_table not in tables:
            raise ValueError(f"Schema mismatch in {db_path.name}: missing table {expected_table!r}")
        actual_cols = tuple(
            row[1] for row in conn.execute(f"PRAGMA table_info({expected_table})").fetchall()
        )
        missing_cols = set(expected_cols) - set(actual_cols)
        if missing_cols:
            raise ValueError(
                f"Schema mismatch in {db_path.name}.{expected_table}: "
                f"missing columns {sorted(missing_cols)}"
            )
        col_list = ", ".join(expected_cols)
        rows = conn.execute(f"SELECT {col_list} FROM {expected_table}").fetchall()
        return [{col: row[col] for col in expected_cols} for row in rows]
    finally:
        conn.close()


def _freeze_sorted_rows(
    rows: list[dict[str, Any]], key_fn: Any
) -> tuple[MappingProxyType[str, Any], ...]:
    ordered = sorted(rows, key=key_fn)
    return tuple(MappingProxyType(row) for row in ordered)


def load_requests_csv(csv_path: Path) -> tuple[MarketingRequest, ...]:
    """Load and canonically sort `MarketingRequest` rows from a CSV file."""
    resolved = csv_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Requests CSV not found: {resolved}")
    requests: list[MarketingRequest] = []
    seen_case_ids: set[str] = set()
    with resolved.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != _REQUEST_CSV_COLUMNS:
            raise ValueError(
                f"CSV header mismatch in {resolved.name}: {reader.fieldnames!r} != "
                f"{_REQUEST_CSV_COLUMNS!r}"
            )
        for row in reader:
            cid = row["case_id"]
            if cid in seen_case_ids:
                raise ValueError(f"Duplicate case_id {cid!r} in {resolved.name}")
            seen_case_ids.add(cid)
            req = MarketingRequest(
                case_id=cid,
                campaign_id=row["campaign_id"],
                question=row["question"],
                as_of=row["as_of"],
                decision_deadline=row["decision_deadline"],
                budget_usd=row["budget_usd"],
                objective=row["objective"],
                success_event=row["success_event"],
                outcome_value_usd=row["outcome_value_usd"] or None,
                incentive_cost_usd=row["incentive_cost_usd"] or None,
                secondary_metric=row["secondary_metric"],
                secondary_operator=row["secondary_operator"],
                secondary_limit_pct=_parse_pct_value(row["secondary_limit_pct"]),
            )
            requests.append(req)
    requests.sort(key=lambda req: _natural_id_key(req.case_id))
    return tuple(requests)


def load_media_inventory(dataset_dir: Path) -> MappingProxyType[str, str]:
    """Scan `dataset_dir/media` and return sorted `rel_path -> sha256` mapping."""
    resolved_dir = dataset_dir.resolve()
    media_dir = resolved_dir / "media"
    if not media_dir.is_dir():
        raise FileNotFoundError(f"Media directory not found: {media_dir}")
    inventory: dict[str, str] = {}
    for file_path in sorted(p for p in media_dir.rglob("*") if p.is_file()):
        rel_path = file_path.relative_to(resolved_dir).as_posix()
        inventory[rel_path] = _sha256_bytes(file_path.read_bytes())
    return MappingProxyType(dict(sorted(inventory.items())))


def _load_raw_briefs(dataset_dir: Path) -> MappingProxyType[str, tuple[str, str, str]]:
    resolved_dir = dataset_dir.resolve()
    briefs_dir = resolved_dir / "campaign_briefs"
    if not briefs_dir.is_dir():
        raise FileNotFoundError(f"Campaign briefs directory not found: {briefs_dir}")
    briefs: dict[str, tuple[str, str, str]] = {}
    for md_path in sorted(briefs_dir.glob("*.md")):
        raw_bytes = md_path.read_bytes()
        digest = _sha256_bytes(raw_bytes)
        raw_lf_text = raw_bytes.decode("utf-8").replace("\r\n", "\n")
        match = _CAMPAIGN_ID_LINE_RE.search(raw_lf_text)
        if not match:
            raise ValueError(f"Missing Campaign ID marker in brief {md_path.name}")
        campaign_id = match.group(1)
        if campaign_id in briefs:
            raise ValueError(f"Duplicate Campaign ID {campaign_id!r} in {md_path.name}")
        rel_path = md_path.relative_to(resolved_dir).as_posix()
        briefs[campaign_id] = (rel_path, digest, raw_lf_text)
    ordered = dict(sorted(briefs.items(), key=lambda kv: _natural_id_key(kv[0])))
    return MappingProxyType(ordered)


def _check_unique_keys(rows: Iterable[Mapping[str, Any]], key_fn: Any, table_name: str) -> set[Any]:
    seen: set[Any] = set()
    for row in rows:
        key = key_fn(row)
        if key in seen:
            raise ValueError(f"Duplicate primary key {key!r} in table {table_name}")
        seen.add(key)
    return seen


def _check_foreign_keys(
    rows: Iterable[Mapping[str, Any]],
    fk_col: str,
    valid_ids: set[str],
    source_table: str,
    target_table: str,
) -> None:
    for row in rows:
        fk_val = row[fk_col]
        if fk_val not in valid_ids:
            raise ValueError(
                f"Orphaned FK {source_table}.{fk_col}={fk_val!r} not in {target_table}"
            )


def _validate_snapshot_references(snapshot: RawDatasetSnapshot) -> None:
    _check_unique_keys(
        snapshot.ab_tests,
        lambda r: (r["comparison_id"], r["arm_id"], r["delivery_id"]),
        "ab_tests",
    )
    _check_unique_keys(snapshot.ad_limits, lambda r: r["limit_id"], "ad_limits")
    ad_ids = _check_unique_keys(snapshot.ads, lambda r: r["ad_id"], "ads")
    scope_ids = _check_unique_keys(snapshot.case_scopes, lambda r: r["scope_id"], "case_scopes")
    delivery_ids = _check_unique_keys(
        snapshot.delivery_report, lambda r: r["delivery_id"], "delivery_report"
    )
    _check_unique_keys(snapshot.outcome_reports, lambda r: r["report_id"], "outcome_reports")
    _check_unique_keys(snapshot.secondary_reports, lambda r: r["report_id"], "secondary_reports")
    _check_unique_keys(
        snapshot.video_segment_metrics,
        lambda r: r["segment_report_id"],
        "video_segment_metrics",
    )

    fk_checks: tuple[tuple[Iterable[Mapping[str, Any]], str, set[str], str, str], ...] = (
        (snapshot.delivery_report, "scope_id", scope_ids, "delivery_report", "case_scopes"),
        (snapshot.delivery_report, "ad_id", ad_ids, "delivery_report", "ads"),
        (
            snapshot.outcome_reports,
            "delivery_id",
            delivery_ids,
            "outcome_reports",
            "delivery_report",
        ),
        (
            snapshot.secondary_reports,
            "delivery_id",
            delivery_ids,
            "secondary_reports",
            "delivery_report",
        ),
        (
            snapshot.video_segment_metrics,
            "delivery_id",
            delivery_ids,
            "video_segment_metrics",
            "delivery_report",
        ),
        (snapshot.ad_limits, "scope_id", scope_ids, "ad_limits", "case_scopes"),
        (snapshot.ad_limits, "ad_id", ad_ids, "ad_limits", "ads"),
        (snapshot.ab_tests, "delivery_id", delivery_ids, "ab_tests", "delivery_report"),
    )
    for rows, fk_col, target_set, src_tbl, tgt_tbl in fk_checks:
        _check_foreign_keys(rows, fk_col, target_set, src_tbl, tgt_tbl)

    for row in snapshot.ads:
        raw_media = row["media_path"] or ""
        for part in raw_media.splitlines():
            media_rel = part.strip()
            if media_rel and media_rel not in snapshot.media_inventory:
                raise ValueError(
                    f"Missing media asset {media_rel!r} referenced by ads.ad_id={row['ad_id']!r}"
                )

    for req in (*snapshot.scored_requests, *snapshot.sample_requests):
        if req.campaign_id not in snapshot.raw_briefs:
            raise ValueError(
                f"Missing campaign brief {req.campaign_id!r} for request {req.case_id!r}"
            )


def load_dataset(dataset_dir: Path, validate_references: bool = True) -> RawDatasetSnapshot:
    """Load the allowlisted 8 SQLite DBs, CSVs, briefs, and media inventory read-only."""
    resolved_dir = Path(dataset_dir).resolve()
    if not resolved_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {resolved_dir}")

    loaded_tables: dict[str, list[dict[str, Any]]] = {}
    for db_name in ALLOWED_SQLITE_DBS:
        table_name, expected_cols = _EXPECTED_TABLE_SCHEMAS[db_name]
        loaded_tables[table_name] = _load_sqlite_table(
            resolved_dir / db_name, table_name, expected_cols
        )

    snapshot = RawDatasetSnapshot(
        ab_tests=_freeze_sorted_rows(
            loaded_tables["ab_tests"],
            lambda r: (r["comparison_id"], r["arm_id"], _natural_id_key(r["delivery_id"])),
        ),
        ad_limits=_freeze_sorted_rows(
            loaded_tables["ad_limits"], lambda r: _natural_id_key(r["limit_id"])
        ),
        ads=_freeze_sorted_rows(loaded_tables["ads"], lambda r: _natural_id_key(r["ad_id"])),
        case_scopes=_freeze_sorted_rows(
            loaded_tables["case_scopes"], lambda r: _natural_id_key(r["scope_id"])
        ),
        delivery_report=_freeze_sorted_rows(
            loaded_tables["delivery_report"], lambda r: _natural_id_key(r["delivery_id"])
        ),
        outcome_reports=_freeze_sorted_rows(
            loaded_tables["outcome_reports"], lambda r: _natural_id_key(r["report_id"])
        ),
        secondary_reports=_freeze_sorted_rows(
            loaded_tables["secondary_reports"], lambda r: _natural_id_key(r["report_id"])
        ),
        video_segment_metrics=_freeze_sorted_rows(
            loaded_tables["video_segment_metrics"],
            lambda r: _natural_id_key(r["segment_report_id"]),
        ),
        scored_requests=load_requests_csv(resolved_dir / "marketing_requests.csv"),
        sample_requests=load_requests_csv(resolved_dir / "sample_marketing_requests.csv"),
        raw_briefs=_load_raw_briefs(resolved_dir),
        media_inventory=load_media_inventory(resolved_dir),
    )

    if validate_references:
        _validate_snapshot_references(snapshot)

    return snapshot

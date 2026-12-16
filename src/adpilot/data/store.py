"""Read-only DuckDB analytical data store with strict CSV validation & sanitization."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Iterable, Optional, Union
import duckdb
import pandas as pd

from adpilot.schemas.metrics import (
    OPTIONAL_DIAGNOSTIC_COLUMNS,
    REQUIRED_COLUMNS,
    DataQualitySummary,
)

NUMERIC_REQUIRED_COLS = ["impressions", "clicks", "conversions", "spend", "revenue"]
NUMERIC_OPTIONAL_COLS = [
    "avg_bid",
    "target_cpa",
    "frequency",
    "landing_page_views",
    "auction_win_rate",
]
CATEGORICAL_COLS = [
    "campaign_id",
    "campaign_name",
    "ad_group_id",
    "creative_id",
    "country",
    "device",
]


class AdDataStore:
    """Thread-safe, read-only analytical store backed by in-memory DuckDB."""

    def __init__(
        self,
        df: pd.DataFrame,
        source_name: str = "uploaded_csv",
        is_synthetic: bool = True,
    ) -> None:
        self.source_name = source_name
        self.is_synthetic = is_synthetic
        self._clean_df, self.quality_summary = self._validate_and_clean(
            df, source_name=source_name, is_synthetic=is_synthetic
        )
        # Keep immutable master DataFrame copy; create per-query DuckDB relations/connections safely.
        self._conn = duckdb.connect(":memory:")
        self._conn.register("ad_performance_view", self._clean_df)
        self._conn.execute(
            "CREATE TABLE ad_performance AS SELECT * FROM ad_performance_view"
        )
        self._conn.unregister("ad_performance_view")

    @classmethod
    def from_csv_path(
        cls, path: Union[str, Path], is_synthetic: bool = True
    ) -> "AdDataStore":
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"CSV file not found: {p}")
        df = pd.read_csv(p, comment="#")
        return cls(df=df, source_name=p.name, is_synthetic=is_synthetic)

    @classmethod
    def from_csv_bytes(
        cls, content: bytes, source_name: str = "uploaded.csv", is_synthetic: bool = False
    ) -> "AdDataStore":
        df = pd.read_csv(io.BytesIO(content), comment="#")
        return cls(df=df, source_name=source_name, is_synthetic=is_synthetic)

    @staticmethod
    def _validate_and_clean(
        raw_df: pd.DataFrame, source_name: str, is_synthetic: bool
    ) -> tuple[pd.DataFrame, DataQualitySummary]:
        if raw_df is None or len(raw_df.columns) == 0:
            raise ValueError("Uploaded CSV is empty or has no columns.")

        df = raw_df.copy()
        df.columns = [str(c).strip() for c in df.columns]

        missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing_cols:
            raise ValueError(
                f"CSV missing required columns: {', '.join(missing_cols)}"
            )

        total_rows = len(df)
        warnings: list[str] = []

        available_optional = [
            c for c in OPTIONAL_DIAGNOSTIC_COLUMNS if c in df.columns
        ]

        # Parse and validate date column
        parsed_dates = pd.to_datetime(df["date"], errors="coerce")
        invalid_date_mask = parsed_dates.isna()
        if invalid_date_mask.any():
            cnt = int(invalid_date_mask.sum())
            warnings.append(f"Dropped {cnt} row(s) due to invalid or missing date.")
        df["date"] = parsed_dates.dt.strftime("%Y-%m-%d")

        # Coerce required numeric columns
        nan_numeric_count = 0
        negative_mask = pd.Series(False, index=df.index)
        for col in NUMERIC_REQUIRED_COLS:
            before_na = int(df[col].isna().sum())
            coerced = pd.to_numeric(df[col], errors="coerce")
            after_na = int(coerced.isna().sum())
            if after_na > before_na:
                warnings.append(
                    f"Coerced {after_na - before_na} non-numeric value(s) in '{col}' to NaN (filled as 0)."
                )
            nan_numeric_count += after_na
            negative_mask = negative_mask | (coerced < 0).fillna(False)
            df[col] = coerced.fillna(0.0)

        if nan_numeric_count > 0:
            warnings.append(
                f"Filled {nan_numeric_count} missing numeric cell(s) across core metrics with 0."
            )

        if negative_mask.any():
            cnt = int(negative_mask.sum())
            warnings.append(
                f"Quarantined {cnt} row(s) containing negative core metric values."
            )

        valid_mask = (~invalid_date_mask) & (~negative_mask)
        dropped_rows = int((~valid_mask).sum())
        df = df.loc[valid_mask].copy()

        # Integer casts for count columns
        for col in ["impressions", "clicks", "conversions"]:
            df[col] = df[col].round().astype("int64")
        for col in ["spend", "revenue"]:
            df[col] = df[col].astype("float64")

        # Check clicks > impressions anomaly
        clicks_gt_imp = df["clicks"] > df["impressions"]
        if clicks_gt_imp.any():
            warnings.append(
                f"Detected {int(clicks_gt_imp.sum())} row(s) where clicks > impressions (kept for transparency, verify tracking)."
            )

        # Normalize categorical dimensions
        missing_cat_count = 0
        for col in CATEGORICAL_COLS:
            is_missing = df[col].isna() | (df[col].astype(str).str.strip() == "")
            if is_missing.any():
                missing_cat_count += int(is_missing.sum())
                df.loc[is_missing, col] = "UNKNOWN"
            df[col] = df[col].astype(str).str.strip()
        if missing_cat_count > 0:
            warnings.append(
                f"Normalized {missing_cat_count} missing dimension value(s) to 'UNKNOWN'."
            )

        # Clean optional diagnostic columns if present
        if "bid_strategy" in available_optional:
            is_missing_bs = df["bid_strategy"].isna() | (
                df["bid_strategy"].astype(str).str.strip() == ""
            )
            df.loc[is_missing_bs, "bid_strategy"] = "UNKNOWN"
            df["bid_strategy"] = df["bid_strategy"].astype(str).str.strip()

        for col in NUMERIC_OPTIONAL_COLS:
            if col in available_optional:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        keep_cols = REQUIRED_COLUMNS + available_optional
        df = df[keep_cols].sort_values(["date", "campaign_id"]).reset_index(drop=True)

        date_min = str(df["date"].min()) if len(df) > 0 else None
        date_max = str(df["date"].max()) if len(df) > 0 else None
        campaigns = sorted(df["campaign_id"].unique().tolist()) if len(df) > 0 else []

        summary = DataQualitySummary(
            source_name=source_name,
            is_synthetic=is_synthetic,
            total_rows=total_rows,
            valid_rows=len(df),
            dropped_rows=dropped_rows,
            warnings=warnings,
            available_optional_columns=available_optional,
            has_optional_diagnostics=len(available_optional) > 0,
            date_min=date_min,
            date_max=date_max,
            campaigns=campaigns,
        )
        return df, summary

    def query_filtered(
        self,
        campaign_id: Optional[str] = None,
        ad_group_id: Optional[str] = None,
        creative_id: Optional[str] = None,
        country: Optional[str] = None,
        device: Optional[str] = None,
        date_start: Optional[str] = None,
        date_end: Optional[str] = None,
    ) -> pd.DataFrame:
        """Execute parameterized read-only SQL query via DuckDB and return a DataFrame copy."""
        clauses: list[str] = []
        params: list[object] = []

        if campaign_id:
            clauses.append("campaign_id = ?")
            params.append(campaign_id)
        if ad_group_id:
            clauses.append("ad_group_id = ?")
            params.append(ad_group_id)
        if creative_id:
            clauses.append("creative_id = ?")
            params.append(creative_id)
        if country:
            clauses.append("country = ?")
            params.append(country)
        if device:
            clauses.append("device = ?")
            params.append(device)
        if date_start:
            clauses.append("date >= ?")
            params.append(date_start)
        if date_end:
            clauses.append("date <= ?")
            params.append(date_end)

        sql = "SELECT * FROM ad_performance"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY date ASC, campaign_id ASC"

        cur = self._conn.cursor()
        try:
            return cur.execute(sql, params).df()
        finally:
            cur.close()

    def list_campaigns(self) -> list[dict[str, str]]:
        """Return distinct campaigns with id and name."""
        cur = self._conn.cursor()
        try:
            df = cur.execute(
                "SELECT campaign_id, MIN(campaign_name) AS campaign_name, "
                "MIN(date) AS date_min, MAX(date) AS date_max, COUNT(*) AS rows "
                "FROM ad_performance GROUP BY campaign_id ORDER BY campaign_id"
            ).df()
        finally:
            cur.close()
        return df.to_dict(orient="records")

    def date_bounds(self, campaign_id: Optional[str] = None) -> tuple[Optional[str], Optional[str]]:
        """Return (min_date, max_date) for entire store or one campaign."""
        cur = self._conn.cursor()
        try:
            if campaign_id:
                row = cur.execute(
                    "SELECT MIN(date), MAX(date) FROM ad_performance WHERE campaign_id = ?",
                    [campaign_id],
                ).fetchone()
            else:
                row = cur.execute(
                    "SELECT MIN(date), MAX(date) FROM ad_performance"
                ).fetchone()
        finally:
            cur.close()
        if not row:
            return None, None
        return row[0], row[1]

    def get_dataframe(self) -> pd.DataFrame:
        """Return a defensive copy of the clean dataset."""
        return self._clean_df.copy()

    def available_filter_values(self, column: str) -> list[str]:
        if column not in {"campaign_id", "country", "device", "ad_group_id", "creative_id"}:
            raise ValueError(f"Unsupported filter column: {column}")
        cur = self._conn.cursor()
        try:
            rows = cur.execute(
                f"SELECT DISTINCT {column} FROM ad_performance ORDER BY {column}"
            ).fetchall()
        finally:
            cur.close()
        return [str(r[0]) for r in rows]

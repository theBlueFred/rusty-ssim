"""Load large SSIM files from Cloud Storage into BigQuery.

Needs the Google Cloud clients, which Vertex AI Workbench already has:
``pip install "rustyssim[gcp]"``.
"""

from __future__ import annotations

import datetime as dt
import tempfile
import time
import uuid
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Optional, Union

from .rustyssim import _bigquery_parquet

if TYPE_CHECKING:
    from google.cloud import bigquery, storage

__all__ = [
    "ParseResult",
    "LoadResult",
    "parse_ssim_to_bigquery_parquet",
    "load_ssim_to_bigquery",
    "daily_flights_sql",
]

_CLUSTERING = ["airline_designator", "departure_station", "arrival_station"]
_FETCH_SIZE = 16 * 1024 * 1024


@dataclass(frozen=True)
class ParseResult:
    """What was read from an SSIM file, including what could not be kept."""

    bytes: int
    carrier_sections: int
    flight_legs: int
    segments: int
    #: Segments left out because their flight leg is not in the file.
    orphan_segments: int
    #: Flight or segment records left out because they are cut short or have no carrier.
    skipped_records: int
    #: Dates, times and numbers stored as NULL because they could not be read.
    invalid_values: int
    files: list[Path] = field(repr=False)


@dataclass(frozen=True)
class LoadResult:
    table: str
    snapshot_date: dt.date
    parsed: ParseResult
    parse_seconds: float
    upload_seconds: float
    load_seconds: float


def _as_date(value: Union[dt.date, str]) -> dt.date:
    if isinstance(value, dt.datetime):
        return value.date()
    return value if isinstance(value, dt.date) else dt.date.fromisoformat(value)


def _split_gs_uri(uri: str) -> tuple[str, str]:
    bucket, _, name = uri.removeprefix("gs://").partition("/")
    if not uri.startswith("gs://") or not bucket:
        raise ValueError(f"Expected a gs://bucket/path address, got {uri!r}")
    return bucket, name


def parse_ssim_to_bigquery_parquet(
    source: Union[str, Path, BinaryIO],
    output_dir: Union[str, Path],
    snapshot_date: Union[dt.date, str],
    *,
    source_name: Optional[str] = None,
    block_size: int = 64 * 1024 * 1024,
    threads: Optional[int] = None,
) -> ParseResult:
    """Convert an SSIM file to typed Parquet files that BigQuery can load.

    Each row is a flight leg with its segments nested in a list.

    Args:
        source: A local path or a seekable binary file object. Plain text, .gz and .zip are
            detected from the content.
        output_dir: Directory for the ``part-*.parquet`` files. It must not already contain
            Parquet files.
        snapshot_date: Stored in every row, as a date or ``"YYYY-MM-DD"``.
        source_name: Stored in every row as ``source_file``. Defaults to the source's name.
        block_size: Bytes of SSIM text per Parquet file. Memory use grows with this and with
            the number of threads.
        threads: Parser threads. Defaults to one per core.

    Warns if anything in the file could not be kept; the counts are in the result.
    """
    if source_name is None:
        source_name = str(getattr(source, "name", None) or source)
    if isinstance(source, str):
        source = Path(source)
    days = (_as_date(snapshot_date) - dt.date(1970, 1, 1)).days
    stats = _bigquery_parquet(
        source, Path(output_dir), days, source_name, block_size, threads
    )
    result = ParseResult(**stats)
    if result.orphan_segments or result.skipped_records or result.invalid_values:
        warnings.warn(
            f"{source_name}: left out {result.orphan_segments:,} segments without a flight leg "
            f"and {result.skipped_records:,} unusable records, and stored "
            f"{result.invalid_values:,} unreadable values as NULL",
            stacklevel=2,
        )
    return result


def daily_flights_sql(table: str) -> str:
    """The query behind the daily view: one row per flight leg per operating date.

    ``operating_date`` is the date the schedule refers to. The actual departure and arrival
    dates can differ from it, and are part of the ``*_local`` and ``*_utc`` columns.
    """

    def moment(event: str, side: str, zone: str) -> str:
        # Times in the file are UTC or local depending on the carrier's time mode.
        minutes = f"{event}_{side}_minutes + {side}_day_offset * 1440"
        offset = f"{side}_utc_offset_minutes"
        shift = (
            f"IF(time_mode = 'U', {offset}, 0)"
            if zone == "local"
            else f"IF(time_mode = 'U', 0, -{offset})"
        )
        value = (
            f"DATETIME_ADD(DATETIME(operating_date), INTERVAL {minutes} + {shift} MINUTE)"
        )
        if zone == "utc":
            value = f"TIMESTAMP({value})"
        return f"  {value} AS {event}_{side}_{zone}"

    times = ",\n".join(
        moment(event, side, zone)
        for event in ("passenger", "aircraft")
        for side in ("departure", "arrival")
        for zone in ("local", "utc")
    )
    return f"""SELECT
  operating_date,
{times},
  flights.*
FROM `{table}` AS flights,
UNNEST(GENERATE_DATE_ARRAY(
  period_of_operation_from,
  COALESCE(period_of_operation_to, period_of_schedule_validity_to)
)) AS operating_date
WHERE
  -- days_of_operation holds 1 (Monday) to 7 (Sunday); DAYOFWEEK starts at 1 for Sunday.
  STRPOS(
    days_of_operation,
    CAST(MOD(EXTRACT(DAYOFWEEK FROM operating_date) + 5, 7) + 1 AS STRING)
  ) > 0
  -- A frequency rate of 2 means every second week, counted from the start of the period.
  AND (
    COALESCE(frequency_rate, 1) != 2
    OR MOD(DIV(DATE_DIFF(operating_date, period_of_operation_from, DAY), 7), 2) = 0
  )"""


def load_ssim_to_bigquery(
    source: str,
    table: str,
    snapshot_date: Union[dt.date, str],
    *,
    staging_uri: Optional[str] = None,
    daily_view: bool = True,
    block_size: int = 64 * 1024 * 1024,
    threads: Optional[int] = None,
    bigquery_client: Optional["bigquery.Client"] = None,
    storage_client: Optional["storage.Client"] = None,
) -> LoadResult:
    """Load an SSIM file from Cloud Storage into one snapshot of a BigQuery table.

    The table is partitioned by ``snapshot_date`` and created if needed; its dataset must
    exist. Loading the same snapshot date again replaces that snapshot and leaves the others
    alone. The new data appears all at once, and only if the whole load succeeds.

    Args:
        source: ``gs://bucket/path`` of a plain, .gz or .zip SSIM file.
        table: ``project.dataset.table``, or ``dataset.table`` in the client's project.
        snapshot_date: The date of this schedule, as a date or ``"YYYY-MM-DD"``.
        staging_uri: ``gs://bucket/prefix`` for temporary Parquet files, which are deleted
            afterwards. Defaults to ``rustyssim-staging/`` in the source's bucket. The bucket
            must be in a location that can load into the dataset.
        daily_view: Also create the view ``<table>_daily`` if it does not exist, with one row
            per flight leg per operating date.
        block_size: See :func:`parse_ssim_to_bigquery_parquet`.
        threads: See :func:`parse_ssim_to_bigquery_parquet`.

    Example:
        >>> from rustyssim.gcp import load_ssim_to_bigquery
        >>> load_ssim_to_bigquery(
        ...     "gs://my-bucket/global.zip", "my-project.schedules.flights", "2026-12-23"
        ... )
    """
    try:
        from google.cloud import bigquery, storage
        from google.cloud.storage import transfer_manager
    except ImportError as e:
        raise ImportError(
            'Loading into BigQuery needs: pip install "rustyssim[gcp]"'
        ) from e

    snapshot_date = _as_date(snapshot_date)
    source_bucket, source_path = _split_gs_uri(source)
    bq = bigquery_client or bigquery.Client()
    gcs = storage_client or storage.Client(project=bq.project)
    target = bigquery.TableReference.from_string(table, default_project=bq.project)
    # Also fails early, before the long parse, if the dataset is missing or not accessible.
    location = bq.get_dataset(
        bigquery.DatasetReference(target.project, target.dataset_id)
    ).location

    if staging_uri is None:
        staging_uri = f"gs://{source_bucket}/rustyssim-staging"
    staging_bucket, staging_path = _split_gs_uri(staging_uri.rstrip("/") + "/")
    bucket = gcs.bucket(staging_bucket)
    prefix = f"{staging_path}{uuid.uuid4().hex}/"
    blob = gcs.bucket(source_bucket).blob(source_path)

    with tempfile.TemporaryDirectory(prefix="rustyssim-") as directory:
        started = time.perf_counter()
        # raw_download: a .gz stored with "Content-Encoding: gzip" must arrive as it is.
        with blob.open("rb", chunk_size=_FETCH_SIZE, raw_download=True) as file:
            parsed = parse_ssim_to_bigquery_parquet(
                file,
                directory,
                snapshot_date,
                source_name=source,
                block_size=block_size,
                threads=threads,
            )
        if not parsed.files:
            raise ValueError(f"No flight records found in {source}")
        parsed_at = time.perf_counter()

        names = [path.name for path in parsed.files]
        try:
            transfer_manager.upload_many_from_filenames(
                bucket,
                names,
                source_directory=directory,
                blob_name_prefix=prefix,
                worker_type=transfer_manager.THREAD,
                raise_exception=True,
            )
            uploaded_at = time.perf_counter()

            options = bigquery.ParquetOptions()
            options.enable_list_inference = True
            bq.load_table_from_uri(
                f"gs://{bucket.name}/{prefix}part-*.parquet",
                f"{target.project}.{target.dataset_id}.{target.table_id}${snapshot_date:%Y%m%d}",
                location=location,
                job_config=bigquery.LoadJobConfig(
                    source_format=bigquery.SourceFormat.PARQUET,
                    parquet_options=options,
                    time_partitioning=bigquery.TimePartitioning(field="snapshot_date"),
                    clustering_fields=_CLUSTERING,
                    write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
                ),
            ).result()
            loaded_at = time.perf_counter()
        finally:
            bucket.delete_blobs(
                [bucket.blob(prefix + name) for name in names],
                on_error=lambda _: None,
            )

    if daily_view:
        bq.query(
            f"CREATE VIEW IF NOT EXISTS `{target}_daily` AS\n{daily_flights_sql(str(target))}",
            location=location,
        ).result()

    return LoadResult(
        table=str(target),
        snapshot_date=snapshot_date,
        parsed=parsed,
        parse_seconds=parsed_at - started,
        upload_seconds=uploaded_at - parsed_at,
        load_seconds=loaded_at - uploaded_at,
    )

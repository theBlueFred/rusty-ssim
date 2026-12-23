# Loading SSIM files into BigQuery

`rustyssim.gcp` loads large SSIM files, such as a global schedule with hundreds of airlines, from Cloud Storage into BigQuery. It is meant to be run from a Vertex AI Workbench notebook, but works anywhere with Google Cloud credentials.

```python
from rustyssim.gcp import load_ssim_to_bigquery

result = load_ssim_to_bigquery(
    "gs://my-bucket/global-schedule.zip",
    "my-project.schedules.flights",
    snapshot_date="2026-12-23",
)
result
```

The source can be plain text, `.gz` or `.zip`. The dataset (`schedules` above) must exist; the table is created on the first load.

## Installation

```bash
pip install "rustyssim[gcp]"
```

The notebook's service account needs:

- read access to the source file, and permission to create and delete objects under the staging location (Storage Object User on the bucket)
- BigQuery Data Editor on the dataset and BigQuery Job User on the project

## What you get

### `flights`: the schedule

One row per flight leg and period of operation, with the leg's segments nested in a `segments` list. The table is partitioned by `snapshot_date` and clustered by airline, departure station and arrival station.

- Each load is one snapshot. Loading the same `snapshot_date` again replaces only that snapshot.
- The new data appears all at once, and only if the load succeeds.
- Always filter on `snapshot_date`, so that a query reads only the snapshots it needs.

Differences from the DataFrame and CSV output:

| Data | Stored as |
|------|-----------|
| Dates | `DATE`. An open date (`00XXX00`) is NULL. |
| Times | Minutes after midnight, in `*_minutes` columns. SSIM allows `2400`, which `TIME` does not. |
| UTC variations | Minutes, in `*_utc_offset_minutes` |
| Date variation | Days from the operating date, in `*_day_offset`. `A` is read as -1. The original is in `date_variation`. |
| Flight, leg and serial numbers | `INT64` |
| Blank text | NULL |

```sql
-- Traffic restriction and codeshare elements for one flight
SELECT departure_station, arrival_station, segment.data_element_identifier, segment.data
FROM `my-project.schedules.flights`, UNNEST(segments) AS segment
WHERE snapshot_date = '2026-12-23' AND airline_designator = 'XX' AND flight_number = 123;
```

### `flights_daily`: one row per operating day

A view that expands each period of operation into its actual dates, and adds local and UTC departure and arrival times. It stores nothing, so it costs only the queries that use it.

```sql
SELECT airline_designator, flight_number, arrival_station, passenger_departure_local
FROM `my-project.schedules.flights_daily`
WHERE snapshot_date = '2026-12-23'
  AND departure_station = 'LHR'
  AND operating_date = '2026-07-15'
ORDER BY passenger_departure_local;
```

- `operating_date` is the date the schedule refers to. When a leg departs on another day, `passenger_departure_local` has the actual date.
- A frequency rate of 2 is read as every second week, counted from the start of the period.
- Codeshares are separate rows if the file lists them as separate flights.

The view is only created if it does not exist, so your own changes to it are kept. `daily_flights_sql(table)` returns its query.

## Checking a load

`result.parsed` has the number of flight legs and segments read. Anything that could not be kept is counted there as well, and raises a Python warning:

- `orphan_segments`: segments whose flight leg is not in the file
- `skipped_records`: records that are cut short or not under a carrier record
- `invalid_values`: dates, times and numbers stored as NULL because they could not be read

A damaged or truncated archive is an error, and nothing is loaded.

## Performance

Only unpacking is sequential; parsing and Parquet writing use every core. On 4 cores, a synthetic 6 GB file (7.5 million flight legs, 22.6 million segments, 900 MB as `.gz`) converts from local disk in about 13 seconds with 1 GB of memory. Network transfer and the BigQuery load job come on top.

Memory use grows with the number of cores. If it is too high, pass a smaller `block_size` or fewer `threads`.

## Only the Parquet files

`parse_ssim_to_bigquery_parquet(source, output_dir, snapshot_date)` does the conversion without Google Cloud, for example to read the result with Polars:

```python
import polars as pl
from rustyssim.gcp import parse_ssim_to_bigquery_parquet

parsed = parse_ssim_to_bigquery_parquet("schedule.ssim", "./parquet", "2026-12-23")
flights = pl.scan_parquet(parsed.files)
```

When loading these files yourself, turn on list inference (`--parquet_enable_list_inference` in the `bq` tool), or the segments get extra `list.element` levels.

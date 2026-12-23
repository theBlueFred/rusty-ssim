import datetime as dt
import gzip
import io
import json
import re
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

import polars as pl
import pytest

from rustyssim.gcp import (
    daily_flights_sql,
    load_ssim_to_bigquery,
    parse_ssim_to_bigquery_parquet,
)


def record(*fields):
    line = " " * 200
    for start, value in fields:
        line = line[:start] + value + line[start + len(value) :]
    return line


def carrier(airline="AA", mode="U", season="S26"):
    return record(
        (0, f"2{mode}{airline}"),
        (10, season),
        (14, "29MAR2624OCT2601JAN26"),
        (71, "P"),
        (190, "1200000002"),
    )


def leg(key, period="29MAR2611APR26", days="1 3 5  ", rate=" ", variation="01"):
    return record(
        (0, f"3 AA {key}J{period}{days}{rate}"),
        (36, "LHR23502355+0100"),
        (54, "JFK02000205-0400"),
        (72, "77W"),
        (192, f"{variation}000003"),
    )


def segment(key, data="KL 2562"):
    return record((0, f"4 AA {key}J"), (28, "AB050LHRJFK" + data), (194, "000004"))


SSIM = "\n".join(
    [
        record((0, "1AIRLINE STANDARD SCHEDULE DATA SET")),
        carrier(),
        leg("00010101"),
        segment("00010101"),
        segment("00010101", "DL 9876/" * 15),
        leg("00020101", rate="2"),
        leg("00030101", period="29MAR2600XXX00", days="      7"),
        record((0, "5 AA")),
        carrier(mode="L", season="W26"),
        leg("00010101", variation="A0"),
        record((0, "5 AA")),
        "",
    ]
)


def zipped(method):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", method) as archive:
        archive.writestr("global.ssim", SSIM)
    return buffer.getvalue()


@pytest.mark.parametrize(
    "content",
    [
        SSIM.encode(),
        gzip.compress(SSIM.encode()),
        zipped(zipfile.ZIP_DEFLATED),
        zipped(zipfile.ZIP_STORED),
    ],
    ids=["plain", "gzip", "deflated zip", "stored zip"],
)
@pytest.mark.parametrize("as_file", [True, False])
def test_reads_every_format(tmp_path, content, as_file):
    path = tmp_path / "input"
    path.write_bytes(content)
    source = io.BytesIO(content) if as_file else str(path)
    result = parse_ssim_to_bigquery_parquet(
        source, tmp_path / "out", "2026-12-23", source_name="gs://b/x"
    )
    assert (result.carrier_sections, result.flight_legs, result.segments) == (2, 4, 2)

    df = pl.read_parquet(result.files)
    assert df["snapshot_date"].unique().to_list() == [dt.date(2026, 12, 23)]
    assert df["source_file"].unique().to_list() == ["gs://b/x"]
    assert df["segments"].list.len().to_list() == [2, 0, 0, 0]
    assert df["segments"][0][1]["data"] == ("DL 9876/" * 15)
    assert df["season"].to_list() == ["S26", "S26", "S26", "W26"]


def test_warns_about_lost_data(tmp_path):
    content = "\n".join([carrier(), leg("00010101"), segment("00090101")]).encode()
    with pytest.warns(UserWarning, match="1 segments without a flight leg"):
        result = parse_ssim_to_bigquery_parquet(
            io.BytesIO(content), tmp_path / "out", "2026-12-23"
        )
    assert result.orphan_segments == 1


def test_errors_from_the_source_are_reported(tmp_path):
    class Broken(io.BytesIO):
        def read(self, size=-1):
            raise OSError("connection lost")

    with pytest.raises(RuntimeError, match="connection lost"):
        parse_ssim_to_bigquery_parquet(Broken(b"x"), tmp_path / "out", "2026-12-23")


def test_daily_view_expands_operating_dates(tmp_path):
    duckdb = pytest.importorskip("duckdb")
    sqlglot = pytest.importorskip("sqlglot")

    parse_ssim_to_bigquery_parquet(
        io.BytesIO(SSIM.encode()), tmp_path / "out", "2026-12-23"
    )
    connection = duckdb.connect()
    connection.execute("SET TimeZone = 'UTC'")
    connection.execute(
        f"CREATE TABLE t AS SELECT * FROM read_parquet('{tmp_path}/out/*.parquet')"
    )
    sql = sqlglot.transpile(daily_flights_sql("t"), read="bigquery", write="duckdb")[0]
    rows = connection.execute(
        f"""SELECT flight_number, season, operating_date,
                   passenger_departure_local, passenger_departure_utc::TIMESTAMP,
                   passenger_arrival_local, passenger_arrival_utc::TIMESTAMP
            FROM ({sql}) ORDER BY 1, 2, 3"""
    ).fetchall()

    def dates(flight, season):
        return [r[2] for r in rows if r[:2] == (flight, season)]

    # Monday, Wednesday, Friday for two weeks from Sunday 29 March 2026.
    weekly = [dt.date(2026, 3, 30), dt.date(2026, 4, 1), dt.date(2026, 4, 3)]
    assert dates(1, "S26") == weekly + [d + dt.timedelta(7) for d in weekly]
    assert dates(2, "S26") == weekly
    # Open-ended: every Sunday until the schedule's own end on 24 October.
    assert len(dates(3, "S26")) == 30

    first = {r[1]: r[3:] for r in reversed(rows) if r[0] == 1}
    # Times in the file are UTC, so local departure is past midnight.
    assert first["S26"] == (
        dt.datetime(2026, 3, 31, 0, 50),
        dt.datetime(2026, 3, 30, 23, 50),
        dt.datetime(2026, 3, 30, 22, 5),
        dt.datetime(2026, 3, 31, 2, 5),
    )
    # Times in the file are local, and the departure is the day before the operating date.
    assert first["W26"] == (
        dt.datetime(2026, 3, 29, 23, 50),
        dt.datetime(2026, 3, 29, 22, 50),
        dt.datetime(2026, 3, 30, 2, 5),
        dt.datetime(2026, 3, 30, 6, 5),
    )


class FakeBigQuery:
    """Records what the loader asks BigQuery to do."""

    project = "p"

    def __init__(self, fail=False):
        self.fail = fail
        self.loads = []
        self.queries = []

    def get_dataset(self, reference):
        self.location = "EU"
        return self

    def load_table_from_uri(self, uri, destination, location, job_config):
        self.loads.append((uri, destination, location, job_config))
        return self

    def query(self, sql, location):
        self.queries.append(sql)
        return self

    def result(self):
        if self.fail:
            raise RuntimeError("load failed")


class FakeStorage(BaseHTTPRequestHandler):
    """The few Cloud Storage calls the loader makes, on a dict of objects."""

    objects: dict
    uploaded: list

    def log_message(self, *args):
        pass

    def reply(self, status, body=b"", **headers):
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlsplit(self.path)
        name = unquote(url.path.split("/o/")[1])
        content = self.objects[name]
        if "alt=media" not in url.query:
            body = json.dumps({"name": name, "size": str(len(content))}).encode()
            return self.reply(200, body, Content_Type="application/json")
        start, end = re.match(r"bytes=(\d+)-(\d*)", self.headers["Range"]).groups()
        part = content[int(start) : int(end) + 1 if end else None]
        if not part:
            return self.reply(416)
        last = int(start) + len(part) - 1
        self.reply(206, part, Content_Range=f"bytes {start}-{last}/{len(content)}")

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        boundary = re.search(r'boundary="?([^";]+)', self.headers["Content-Type"])[1]
        _, metadata, media, _ = body.split(b"--" + boundary.encode())
        name = json.loads(metadata.split(b"\r\n\r\n", 1)[1])["name"]
        self.objects[name] = media.split(b"\r\n\r\n", 1)[1][:-2]
        self.uploaded.append(name)
        self.reply(200, json.dumps({"name": name}).encode())

    def do_DELETE(self):
        del self.objects[unquote(urlsplit(self.path).path.split("/o/")[1])]
        self.reply(204)


@pytest.fixture
def gcs():
    """The real storage client, talking to a local fake server."""
    storage = pytest.importorskip("google.cloud.storage")
    pytest.importorskip("google.cloud.bigquery")
    from google.auth.credentials import AnonymousCredentials

    FakeStorage.objects = {"in/global.gz": gzip.compress(SSIM.encode())}
    FakeStorage.uploaded = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeStorage)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client = storage.Client(
        project="p",
        credentials=AnonymousCredentials(),
        client_options={"api_endpoint": f"http://127.0.0.1:{server.server_port}"},
    )
    client.objects, client.uploaded = FakeStorage.objects, FakeStorage.uploaded
    yield client
    server.shutdown()


def test_load_replaces_one_partition(gcs):
    bq = FakeBigQuery()
    result = load_ssim_to_bigquery(
        "gs://b/in/global.gz",
        "d.flights",
        "2026-12-23",
        bigquery_client=bq,
        storage_client=gcs,
    )
    assert result.table == "p.d.flights"
    assert result.parsed.flight_legs == 4

    ((uri, destination, location, config),) = bq.loads
    assert destination == "p.d.flights$20261223"
    assert location == "EU"
    assert config.write_disposition == "WRITE_TRUNCATE"
    assert config.time_partitioning.field == "snapshot_date"
    assert config.parquet_options.enable_list_inference is True
    assert uri.startswith("gs://b/rustyssim-staging/")
    assert gcs.uploaded
    assert all(f"gs://b/{name}".startswith(uri.split("*")[0]) for name in gcs.uploaded)
    assert bq.queries[0].startswith("CREATE VIEW IF NOT EXISTS `p.d.flights_daily`")
    assert list(gcs.objects) == ["in/global.gz"], "staged files are deleted"


def test_failed_load_cleans_up(gcs):
    with pytest.raises(RuntimeError, match="load failed"):
        load_ssim_to_bigquery(
            "gs://b/in/global.gz",
            "d.flights",
            "2026-12-23",
            bigquery_client=FakeBigQuery(fail=True),
            storage_client=gcs,
        )
    assert list(gcs.objects) == ["in/global.gz"]

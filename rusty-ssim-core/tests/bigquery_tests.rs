use polars::prelude::*;
use rusty_ssim_core::{
    BigQueryOptions, BigQueryStats, ssim_to_bigquery_parquet, ssim_to_dataframe, ssim_to_parquets,
};
use std::fs::File;
use std::io::{Cursor, Write};
use std::path::Path;
use tempfile::TempDir;

/// A 200-byte record with the given fields at the given 0-based positions.
fn record(fields: &[(usize, &str)]) -> String {
    let mut line = vec![b' '; 200];
    for (start, value) in fields {
        line[*start..start + value.len()].copy_from_slice(value.as_bytes());
    }
    String::from_utf8(line).unwrap()
}

fn carrier(airline: &str, season: &str) -> String {
    record(&[
        (0, "2U"),
        (2, airline),
        (10, season),
        (14, "29MAR2624OCT2601JAN26"),
        (71, "P"),
        (190, "1200000002"),
    ])
}

fn leg(airline: &str, key: &str, from: &str, to: &str) -> String {
    record(&[
        (0, "3 "),
        (2, airline),
        (5, key),
        (13, "J29MAR2600XXX001 3 5  "),
        (36, from),
        (39, "23502355-0330"),
        (54, to),
        (57, "24002400+0545"),
        (72, "73H"),
        (172, "Y189"),
        (192, "A1000003"),
    ])
}

fn segment(airline: &str, key: &str, element: &str, data: &str) -> String {
    record(&[
        (0, "4 "),
        (2, airline),
        (5, key),
        (13, "J"),
        (28, "AB"),
        (30, element),
        (33, "LHRJFK"),
        (39, data),
        (194, "000004"),
    ])
}

fn sample(flights: usize) -> String {
    let mut lines = vec![record(&[(0, "1AIRLINE STANDARD SCHEDULE DATA SET")])];
    for (airline, season) in [("AA", "W25"), ("AA", "S26"), ("BB", "S26")] {
        lines.push(carrier(airline, season));
        for i in 0..flights {
            for sequence in ["01", "02"] {
                let key = format!("{:04}01{}", i + 1, sequence);
                lines.push(leg(airline, &key, "LHR", "JFK"));
                lines.push(segment(airline, &key, "050", "KL 2562"));
                // Long enough to put text at byte 128, where flight records hold the overflow.
                lines.push(segment(airline, &key, "010", &"DL 9876/".repeat(15)));
            }
        }
        lines.push(record(&[(0, "5 "), (2, airline)]));
    }
    lines.join("\r\n") + "\r\n"
}

fn convert(input: Vec<u8>, dir: &Path, block_size: usize) -> PolarsResult<BigQueryStats> {
    let options = BigQueryOptions {
        snapshot_date: 20_541,
        source_name: "test.ssim".into(),
        block_size,
        threads: Some(3),
    };
    ssim_to_bigquery_parquet(Cursor::new(input), dir, &options)
}

fn read(stats: &BigQueryStats) -> DataFrame {
    let mut result: Option<DataFrame> = None;
    for path in &stats.files {
        let part = ParquetReader::new(File::open(path).unwrap())
            .finish()
            .unwrap();
        match &mut result {
            Some(df) => {
                df.vstack_mut(&part).unwrap();
            }
            None => result = Some(part),
        }
    }
    result.unwrap()
}

fn zip(name: &str, content: &[u8]) -> Vec<u8> {
    // Written by hand so that the tests need no zip compressor: a stored entry.
    let crc = crc32(content).to_le_bytes();
    let size = (content.len() as u32).to_le_bytes();
    let name_length = (name.len() as u16).to_le_bytes();
    let mut out = Vec::new();
    out.extend(b"PK\x03\x04\x0a\0\0\0\0\0\0\0\0\0");
    out.extend(crc);
    out.extend(size);
    out.extend(size);
    out.extend(name_length);
    out.extend([0, 0]);
    out.extend(name.as_bytes());
    out.extend(content);
    let directory = (out.len() as u32).to_le_bytes();
    out.extend(b"PK\x01\x02\x0a\0\x0a\0\0\0\0\0\0\0\0\0");
    out.extend(crc);
    out.extend(size);
    out.extend(size);
    out.extend(name_length);
    out.extend([0; 16]);
    out.extend(name.as_bytes());
    out.extend(b"PK\x05\x06\0\0\0\0\x01\0\x01\0");
    out.extend((46 + name.len() as u32).to_le_bytes());
    out.extend(directory);
    out.extend([0, 0]);
    out
}

fn crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(!0u32, |mut crc, byte| {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
        }
        crc
    })
}

fn gzip(content: &[u8]) -> Vec<u8> {
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    encoder.write_all(content).unwrap();
    encoder.finish().unwrap()
}

#[test]
fn values_are_typed_and_segments_nested() {
    let dir = TempDir::new().unwrap();
    let stats = convert(sample(1).into_bytes(), dir.path(), 1 << 20).unwrap();
    assert_eq!(
        (stats.carrier_sections, stats.flight_legs, stats.segments),
        (3, 6, 12)
    );
    assert_eq!(
        (
            stats.orphan_segments,
            stats.skipped_records,
            stats.invalid_values
        ),
        (0, 0, 0)
    );

    let df = read(&stats);
    let first = |name: &str| df.column(name).unwrap().get(0).unwrap().into_static();
    assert_eq!(df.column("snapshot_date").unwrap().dtype(), &DataType::Date);
    assert_eq!(first("period_of_operation_from"), AnyValue::Date(20_541));
    assert_eq!(first("period_of_operation_to"), AnyValue::Null);
    assert_eq!(first("flight_number"), AnyValue::Int32(1));
    assert_eq!(first("passenger_departure_minutes"), AnyValue::Int32(1430));
    assert_eq!(first("aircraft_arrival_minutes"), AnyValue::Int32(1440));
    assert_eq!(first("departure_utc_offset_minutes"), AnyValue::Int32(-210));
    assert_eq!(first("arrival_utc_offset_minutes"), AnyValue::Int32(345));
    assert_eq!(first("departure_day_offset"), AnyValue::Int32(-1));
    assert_eq!(first("arrival_day_offset"), AnyValue::Int32(1));
    assert_eq!(first("frequency_rate"), AnyValue::Null);
    assert_eq!(
        df.column("days_of_operation")
            .unwrap()
            .str()
            .unwrap()
            .get(0),
        Some("1 3 5")
    );

    let segments = df.column("segments").unwrap().list().unwrap();
    for row in 0..df.height() {
        let items = segments.get_as_series(row).unwrap();
        let items = items.struct_().unwrap();
        let elements = items.field_by_name("data_element_identifier").unwrap();
        assert_eq!(elements.get(0).unwrap(), AnyValue::Int32(50));
        assert_eq!(elements.get(1).unwrap(), AnyValue::Int32(10));
    }
}

#[test]
fn block_size_and_compression_do_not_change_the_result() {
    let text = sample(300);
    let expected_dir = TempDir::new().unwrap();
    let expected = convert(text.clone().into_bytes(), expected_dir.path(), 1 << 30).unwrap();
    assert_eq!(expected.files.len(), 1);
    let expected_df = read(&expected);
    assert_eq!(expected_df.height(), 1800);

    for input in [
        text.clone().into_bytes(),
        gzip(text.as_bytes()),
        zip("schedule.ssim", text.as_bytes()),
    ] {
        let dir = TempDir::new().unwrap();
        let stats = convert(input, dir.path(), 50_000).unwrap();
        assert_eq!(stats.bytes, text.len() as u64);
        assert_eq!(stats.carrier_sections, 3);
        assert!(read(&stats).equals_missing(&expected_df));
    }
}

#[test]
fn damaged_input_is_an_error() {
    let text = sample(300);
    let mut truncated = gzip(text.as_bytes());
    truncated.truncate(truncated.len() / 2);
    assert!(convert(truncated, TempDir::new().unwrap().path(), 50_000).is_err());

    let mut corrupt = zip("schedule.ssim", text.as_bytes());
    corrupt[5_000] ^= 1;
    let error = convert(corrupt, TempDir::new().unwrap().path(), 50_000).unwrap_err();
    assert!(error.to_string().contains("checksum"), "{error}");
}

#[test]
fn unusable_records_are_counted() {
    let lines = [
        leg("AA", "00010101", "LHR", "JFK"), // before any carrier record
        carrier("AA", "S26"),
        leg("AA", "00010101", "LHR", "JFK").replace("2350", "9950"),
        segment("AA", "00020101", "050", "KL 2562"), // no such leg
        "3 AA".to_string(),
    ];
    let dir = TempDir::new().unwrap();
    let stats = convert(lines.join("\n").into_bytes(), dir.path(), 1 << 20).unwrap();
    assert_eq!(stats.flight_legs, 1);
    assert_eq!(stats.orphan_segments, 1);
    assert_eq!(stats.skipped_records, 2);
    assert_eq!(stats.invalid_values, 1);
}

#[test]
fn refuses_a_directory_with_parquet_files() {
    let dir = TempDir::new().unwrap();
    convert(sample(1).into_bytes(), dir.path(), 1 << 20).unwrap();
    assert!(convert(sample(1).into_bytes(), dir.path(), 1 << 20).is_err());
}

#[test]
fn existing_exports_keep_long_segments_and_every_season() {
    let dir = TempDir::new().unwrap();
    let input = dir.path().join("input.ssim");
    std::fs::write(&input, sample(2)).unwrap();
    let input = input.to_str().unwrap();

    // 3 sections x 2 flights x 2 legs x 2 segments
    let df = ssim_to_dataframe(input, None, None, None, None).unwrap();
    assert_eq!(df.height(), 24);
    assert_eq!(df.column("data").unwrap().null_count(), 0);

    let output = dir.path().join("out");
    ssim_to_parquets(input, output.to_str(), None, None, None, None, None).unwrap();
    let mut rows = Vec::new();
    for name in ["ssim_AA_.parquet", "ssim_AA__2.parquet", "ssim_BB_.parquet"] {
        let file = File::open(output.join(name)).unwrap();
        rows.push(ParquetReader::new(file).finish().unwrap().height());
    }
    assert_eq!(rows, [8, 8, 8]);
}

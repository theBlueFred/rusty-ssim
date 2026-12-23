//! Parsing a block of SSIM lines straight into typed columns.

use super::BigQueryStats;
use super::split::Block;
use polars::prelude::*;
use polars_arrow::array::ListArray;
use polars_arrow::offset::OffsetsBuffer;
use std::ops::Range;

/// Flight and segment records are 200 bytes; everything read here ends before this.
const MIN_RECORD: usize = 194;

/// A text column at a fixed position. Blank values become NULL.
struct TextColumn {
    range: Range<usize>,
    values: StringChunkedBuilder,
}

impl TextColumn {
    fn new(name: &'static str, range: Range<usize>, rows: usize) -> Self {
        Self {
            range,
            values: StringChunkedBuilder::new(PlSmallStr::from_static(name), rows),
        }
    }

    fn push(&mut self, line: &[u8]) {
        let bytes = line.get(self.range.clone()).unwrap_or_default();
        let bytes = bytes.trim_ascii();
        if bytes.is_empty() {
            self.values.append_null();
        } else {
            match std::str::from_utf8(bytes) {
                Ok(text) => self.values.append_value(text),
                // Some providers use Latin-1 in free text.
                Err(_) => self.values.append_value(String::from_utf8_lossy(bytes)),
            }
        }
    }

    fn finish(self) -> Column {
        self.values.finish().into_column()
    }
}

/// How to read an integer column. `Err(())` marks a value that is present but unreadable.
type ReadInt = fn(&[u8]) -> Result<Option<i32>, ()>;

struct IntColumn {
    name: &'static str,
    range: Range<usize>,
    read: ReadInt,
    dtype: DataType,
    values: Vec<Option<i32>>,
}

impl IntColumn {
    fn new(
        name: &'static str,
        range: Range<usize>,
        read: ReadInt,
        dtype: DataType,
        rows: usize,
    ) -> Self {
        Self {
            name,
            range,
            read,
            dtype,
            values: Vec::with_capacity(rows),
        }
    }

    /// Returns false if the value was unreadable and stored as NULL.
    fn push(&mut self, line: &[u8]) -> bool {
        let value = (self.read)(line.get(self.range.clone()).unwrap_or_default());
        self.values.push(value.unwrap_or(None));
        value.is_ok()
    }

    fn finish(self) -> PolarsResult<Column> {
        Series::new(PlSmallStr::from_static(self.name), self.values)
            .cast(&self.dtype)
            .map(Into::into)
    }
}

fn number(bytes: &[u8]) -> Result<Option<i32>, ()> {
    let bytes = bytes.trim_ascii();
    if bytes.is_empty() {
        return Ok(None);
    }
    bytes
        .iter()
        .try_fold(0i32, |total, b| {
            b.is_ascii_digit().then(|| total * 10 + i32::from(b - b'0'))
        })
        .map(Some)
        .ok_or(())
}

/// `HHMM` as minutes after midnight. `2400` is valid SSIM and gives 1440.
fn minutes(bytes: &[u8]) -> Result<Option<i32>, ()> {
    if bytes.trim_ascii().is_empty() {
        return Ok(None);
    }
    if bytes.len() != 4 || !bytes.iter().all(u8::is_ascii_digit) {
        return Err(());
    }
    let hours = number(&bytes[..2])?.ok_or(())?;
    let minutes = number(&bytes[2..])?.ok_or(())?;
    let total = hours * 60 + minutes;
    if minutes < 60 && total <= 24 * 60 {
        Ok(Some(total))
    } else {
        Err(())
    }
}

/// `+HHMM` or `-HHMM` as minutes.
fn utc_offset(bytes: &[u8]) -> Result<Option<i32>, ()> {
    if bytes.trim_ascii().is_empty() {
        return Ok(None);
    }
    let value = minutes(&bytes[1..])?.ok_or(())?;
    match bytes[0] {
        b'+' => Ok(Some(value)),
        b'-' => Ok(Some(-value)),
        _ => Err(()),
    }
}

/// A date variation digit: days after the operating date, or `A` for the day before.
fn day_offset(bytes: &[u8]) -> Result<Option<i32>, ()> {
    match bytes {
        [] | [b' '] => Ok(Some(0)),
        [b'A'] => Ok(Some(-1)),
        [digit @ b'0'..=b'7'] => Ok(Some(i32::from(digit - b'0'))),
        _ => Err(()),
    }
}

/// `DDMMMYY` as days since 1970-01-01. `00XXX00` means "no fixed date" and gives NULL.
fn date(bytes: &[u8]) -> Result<Option<i32>, ()> {
    if bytes.trim_ascii().is_empty() || bytes == b"00XXX00" {
        return Ok(None);
    }
    if bytes.len() != 7 {
        return Err(());
    }
    const MONTHS: [&[u8; 3]; 12] = [
        b"JAN", b"FEB", b"MAR", b"APR", b"MAY", b"JUN", b"JUL", b"AUG", b"SEP", b"OCT", b"NOV",
        b"DEC",
    ];
    let day = number(&bytes[..2])?.ok_or(())?;
    let month = MONTHS
        .iter()
        .position(|m| m.eq_ignore_ascii_case(&bytes[2..5]))
        .ok_or(())? as i32
        + 1;
    let year = 2000 + number(&bytes[5..])?.ok_or(())?;
    let leap = year % 4 == 0; // Correct for 2000 to 2099.
    let length = match month {
        2 => 28 + i32::from(leap),
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    };
    if day < 1 || day > length {
        return Err(());
    }
    // Days from civil, with the year starting in March.
    let y = if month <= 2 { year - 1 } else { year };
    let day_of_year = (153 * ((month + 9) % 12) + 2) / 5 + day - 1;
    let days = y * 365 + y / 4 - y / 100 + y / 400 + day_of_year;
    Ok(Some(days - 719_468))
}

/// Identifies a leg within a flight number: variation, leg sequence and variation overflow.
fn leg_key(line: &[u8]) -> ([u8; 4], u8) {
    let overflow = if line[0] == b'3' { line[127] } else { line[27] };
    ([line[9], line[10], line[11], line[12]], overflow)
}

fn without_line_end(line: &[u8]) -> &[u8] {
    line.strip_suffix(b"\r").unwrap_or(line)
}

pub(super) struct BlockParser {
    flight_text: Vec<TextColumn>,
    flight_ints: Vec<IntColumn>,
    carrier_text: Vec<TextColumn>,
    carrier_ints: Vec<IntColumn>,
    segment_text: Vec<TextColumn>,
    segment_ints: Vec<IntColumn>,
    /// For each segment, the row of the flight leg it belongs to.
    segment_rows: Vec<IdxSize>,
    rows: usize,
    stats: BigQueryStats,
}

impl BlockParser {
    pub fn new(text_bytes: usize) -> Self {
        let rows = text_bytes / 800;
        let segments = text_bytes / 250;
        let text = |name, range| TextColumn::new(name, range, rows);
        let int =
            |name, range, read: ReadInt| IntColumn::new(name, range, read, DataType::Int32, rows);
        let day = |name, range| IntColumn::new(name, range, date, DataType::Date, rows);
        Self {
            flight_text: vec![
                text("airline_designator", 2..5),
                text("operational_suffix", 1..2),
                text("itinerary_variation_identifier", 9..11),
                text("itinerary_variation_identifier_overflow", 127..128),
                text("service_type", 13..14),
                text("days_of_operation", 28..35),
                text("departure_station", 36..39),
                text("passenger_terminal_departure", 52..54),
                text("arrival_station", 54..57),
                text("passenger_terminal_arrival", 70..72),
                text("date_variation", 192..194),
                text("aircraft_type", 72..75),
                text("aircraft_configuration", 172..192),
                text("passenger_reservations_booking_designator", 75..95),
                text("passenger_reservations_booking_modifier", 95..100),
                text("meal_service_note", 100..110),
                text("joint_operation_airline_designators", 110..119),
                text("min_connecting_time_status_departure", 119..120),
                text("min_connecting_time_status_arrival", 120..121),
                text("secure_flight_indicator", 121..122),
                text("aircraft_owner", 128..131),
                text("cockpit_crew_employer", 131..134),
                text("cabin_crew_employer", 134..137),
                text("onward_airline_designator", 137..140),
                text("onward_operational_suffix", 145..146),
                text("flight_transit_layover", 147..148),
                text("operating_airline_disclosure", 148..149),
                text("traffic_restriction_code", 149..160),
                text("traffic_restriction_code_leg_overflow_indicator", 160..161),
            ],
            flight_ints: vec![
                int("flight_number", 5..9, number),
                int("leg_sequence_number", 11..13, number),
                day("period_of_operation_from", 14..21),
                day("period_of_operation_to", 21..28),
                int("frequency_rate", 35..36, number),
                int("passenger_departure_minutes", 39..43, minutes),
                int("aircraft_departure_minutes", 43..47, minutes),
                int("departure_utc_offset_minutes", 47..52, utc_offset),
                int("departure_day_offset", 192..193, day_offset),
                int("aircraft_arrival_minutes", 57..61, minutes),
                int("passenger_arrival_minutes", 61..65, minutes),
                int("arrival_utc_offset_minutes", 65..70, utc_offset),
                int("arrival_day_offset", 193..194, day_offset),
                int("onward_flight_number", 140..144, number),
                int("aircraft_rotation_layover", 144..145, number),
                int("record_serial_number", 194..200, number),
            ],
            carrier_text: vec![
                text("control_duplicate_indicator", 107..108),
                text("time_mode", 1..2),
                text("season", 10..13),
                text("title_of_data", 35..64),
                text("schedule_status", 71..72),
                text("general_information", 108..169),
                text("in_flight_service_information", 169..188),
                text("electronic_ticketing_information", 188..190),
            ],
            carrier_ints: vec![
                day("period_of_schedule_validity_from", 14..21),
                day("period_of_schedule_validity_to", 21..28),
                day("creation_date", 28..35),
                int("creation_time_minutes", 190..194, minutes),
                day("release_date", 64..71),
            ],
            segment_text: vec![
                TextColumn::new("board_point_indicator", 28..29, segments),
                TextColumn::new("off_point_indicator", 29..30, segments),
                TextColumn::new("board_point", 33..36, segments),
                TextColumn::new("off_point", 36..39, segments),
                TextColumn::new("data", 39..194, segments),
            ],
            segment_ints: vec![IntColumn::new(
                "data_element_identifier",
                30..33,
                number,
                DataType::Int32,
                segments,
            )],
            segment_rows: Vec::with_capacity(segments),
            rows: 0,
            stats: BigQueryStats::default(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    pub fn take_stats(&mut self) -> BigQueryStats {
        std::mem::take(&mut self.stats)
    }

    pub fn parse(&mut self, block: &Block) {
        let mut carrier = block.carrier.as_deref().map(without_line_end);
        // Legs of the flight number being read, with their rows.
        let mut flight: &[u8] = &[];
        let mut legs: Vec<(([u8; 4], u8), usize)> = Vec::new();

        let mut rest: &[u8] = &block.text;
        while !rest.is_empty() {
            let end = memchr::memchr(b'\n', rest).unwrap_or(rest.len());
            let line = without_line_end(&rest[..end]);
            rest = rest.get(end + 1..).unwrap_or_default();

            match line.first() {
                Some(b'2') => {
                    self.stats.carrier_sections += 1;
                    carrier = Some(line);
                    flight = &[];
                }
                Some(b'5') => carrier = None,
                Some(b'3' | b'4') if line.len() < MIN_RECORD || carrier.is_none() => {
                    self.stats.skipped_records += 1;
                }
                Some(b'3') => {
                    if line[1..9] != *flight {
                        flight = &line[1..9];
                        legs.clear();
                    }
                    legs.push((leg_key(line), self.rows));
                    self.push_flight(line, carrier.unwrap_or_default());
                }
                Some(b'4') => {
                    let key = leg_key(line);
                    let leg = legs
                        .iter()
                        .rev()
                        .find(|(k, _)| *k == key && line[1..9] == *flight);
                    match leg {
                        Some((_, row)) => self.push_segment(line, *row),
                        None => self.stats.orphan_segments += 1,
                    }
                }
                _ => {}
            }
        }
    }

    fn push_flight(&mut self, line: &[u8], carrier: &[u8]) {
        for (texts, ints, record) in [
            (&mut self.flight_text, &mut self.flight_ints, line),
            (&mut self.carrier_text, &mut self.carrier_ints, carrier),
        ] {
            texts.iter_mut().for_each(|c| c.push(record));
            for column in ints {
                self.stats.invalid_values += u64::from(!column.push(record));
            }
        }
        self.rows += 1;
        self.stats.flight_legs += 1;
    }

    fn push_segment(&mut self, line: &[u8], row: usize) {
        self.segment_text.iter_mut().for_each(|c| c.push(line));
        for column in &mut self.segment_ints {
            self.stats.invalid_values += u64::from(!column.push(line));
        }
        self.segment_rows.push(row as IdxSize);
        self.stats.segments += 1;
    }

    pub fn finish(self, snapshot_date: i32, source_name: &str) -> PolarsResult<DataFrame> {
        let rows = self.rows;
        let mut columns = vec![
            Column::new_scalar(
                "snapshot_date".into(),
                Scalar::new(DataType::Date, AnyValue::Date(snapshot_date)),
                rows,
            ),
            Column::new_scalar(
                "source_file".into(),
                Scalar::new(DataType::String, AnyValue::StringOwned(source_name.into())),
                rows,
            ),
        ];
        columns.extend(self.flight_text.into_iter().map(TextColumn::finish));
        columns.extend(self.carrier_text.into_iter().map(TextColumn::finish));
        for column in self.flight_ints.into_iter().chain(self.carrier_ints) {
            columns.push(column.finish()?);
        }

        let mut segments: Vec<Column> = self
            .segment_text
            .into_iter()
            .map(TextColumn::finish)
            .collect();
        for column in self.segment_ints {
            segments.push(column.finish()?);
        }
        columns.push(nest(
            "segments",
            DataFrame::new_infer_height(segments)?,
            self.segment_rows,
            rows,
        )?);
        DataFrame::new(rows, columns)
    }
}

/// Collect the rows of `items` into one list of structs per parent row.
fn nest(
    name: &'static str,
    mut items: DataFrame,
    mut parents: Vec<IdxSize>,
    rows: usize,
) -> PolarsResult<Column> {
    // Segments normally follow their own leg. If not, bring them into leg order.
    if !parents.is_sorted() {
        let mut order: Vec<IdxSize> = (0..parents.len() as IdxSize).collect();
        order.sort_by_key(|i| parents[*i as usize]);
        items = items.take(&IdxCa::from_vec("".into(), order))?;
        parents.sort();
    }
    let mut offsets = vec![0i64; rows + 1];
    for parent in &parents {
        offsets[*parent as usize + 1] += 1;
    }
    for i in 0..rows {
        offsets[i + 1] += offsets[i];
    }

    let values = items.into_struct(name.into()).into_series().rechunk();
    let values = values.to_arrow(0, CompatLevel::newest());
    let list = ListArray::<i64>::try_new(
        ListArray::<i64>::default_datatype(values.dtype().clone()),
        OffsetsBuffer::try_from(offsets)?,
        values,
        None,
    )?;
    Ok(Series::from_arrow(name.into(), Box::new(list))?.into_column())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_dates() {
        assert_eq!(date(b"01JAN70"), Ok(Some(36525)));
        assert_eq!(date(b"01JAN00"), Ok(Some(10957)));
        assert_eq!(date(b"29FEB28"), Ok(Some(21243)));
        assert_eq!(date(b"29MAR26"), Ok(Some(20541)));
        assert_eq!(date(b"00XXX00"), Ok(None));
        assert_eq!(date(b"       "), Ok(None));
        assert_eq!(date(b"29FEB26"), Err(()));
        assert_eq!(date(b"31APR26"), Err(()));
    }

    #[test]
    fn reads_times_and_offsets() {
        assert_eq!(minutes(b"0510"), Ok(Some(310)));
        assert_eq!(minutes(b"2400"), Ok(Some(1440)));
        assert_eq!(minutes(b"2401"), Err(()));
        assert_eq!(minutes(b"1260"), Err(()));
        assert_eq!(minutes(b"    "), Ok(None));
        assert_eq!(utc_offset(b"-0330"), Ok(Some(-210)));
        assert_eq!(utc_offset(b"+0545"), Ok(Some(345)));
        assert_eq!(utc_offset(b" 0100"), Err(()));
    }

    #[test]
    fn reads_day_offsets_and_numbers() {
        assert_eq!(day_offset(b" "), Ok(Some(0)));
        assert_eq!(day_offset(b"1"), Ok(Some(1)));
        assert_eq!(day_offset(b"A"), Ok(Some(-1)));
        assert_eq!(day_offset(b"?"), Err(()));
        assert_eq!(number(b"  12"), Ok(Some(12)));
        assert_eq!(number(b"1A"), Err(()));
    }
}

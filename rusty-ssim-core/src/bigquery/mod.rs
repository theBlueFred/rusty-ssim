//! Parallel conversion of large (optionally compressed) SSIM files to typed Parquet files
//! that BigQuery can load directly.
//!
//! The work is a pipeline, because gzip/deflate can only be unpacked sequentially:
//!
//! 1. a *fetch* thread reads compressed bytes from the source (e.g. Cloud Storage),
//! 2. an *unpack* thread decompresses them,
//! 3. a *split* thread cuts the text into blocks that never separate a flight's records,
//! 4. one worker per core parses a block and writes it as its own Parquet file.
//!
//! All queues are bounded, so memory use depends on the block size and core count and not
//! on the size of the file.

mod columns;
mod source;
mod split;

use columns::BlockParser;
use crossbeam_channel::{Receiver, bounded};
use polars::prelude::*;
use split::Block;
use std::fs::{File, create_dir_all};
use std::io::{Read, Seek};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub use source::ReadSeek;

pub struct BigQueryOptions {
    /// Days since 1970-01-01, written to every row as `snapshot_date`.
    pub snapshot_date: i32,
    /// Written to every row as `source_file`.
    pub source_name: String,
    /// Uncompressed bytes of SSIM text per Parquet file.
    pub block_size: usize,
    /// Parser threads. `None` uses every available core.
    pub threads: Option<usize>,
}

impl Default for BigQueryOptions {
    fn default() -> Self {
        Self {
            snapshot_date: 0,
            source_name: String::new(),
            block_size: 64 * 1024 * 1024,
            threads: None,
        }
    }
}

/// What was read and written, including everything that could not be represented.
#[derive(Debug, Default, Clone)]
pub struct BigQueryStats {
    /// Uncompressed bytes read.
    pub bytes: u64,
    pub carrier_sections: u64,
    pub flight_legs: u64,
    pub segments: u64,
    /// Segments whose flight leg was not found. They are not in the output.
    pub orphan_segments: u64,
    /// Flight or segment records that are too short or not under a carrier record. They are
    /// not in the output.
    pub skipped_records: u64,
    /// Non-blank dates, times and numbers that could not be read. They are NULL in the output.
    pub invalid_values: u64,
    pub files: Vec<PathBuf>,
}

impl BigQueryStats {
    fn merge(&mut self, other: BigQueryStats) {
        self.bytes += other.bytes;
        self.carrier_sections += other.carrier_sections;
        self.flight_legs += other.flight_legs;
        self.segments += other.segments;
        self.orphan_segments += other.orphan_segments;
        self.skipped_records += other.skipped_records;
        self.invalid_values += other.invalid_values;
        self.files.extend(other.files);
    }
}

fn io_error(error: std::io::Error) -> PolarsError {
    PolarsError::IO {
        error: Arc::new(error),
        msg: None,
    }
}

/// Convert an SSIM file to `part-NNNNN.parquet` files in `output_dir`.
///
/// `source` may be plain text, gzip, or a zip archive (stored, deflate or deflate64); the
/// format is detected from its first bytes. All files inside a zip archive are read.
/// Each output row is a flight leg with its segments nested in a list.
///
/// `output_dir` must not already contain Parquet files, so that a wildcard load can never
/// pick up leftovers from another run.
pub fn ssim_to_bigquery_parquet<R: Read + Seek + Send>(
    source: R,
    output_dir: &Path,
    options: &BigQueryOptions,
) -> PolarsResult<BigQueryStats> {
    create_dir_all(output_dir).map_err(io_error)?;
    for entry in std::fs::read_dir(output_dir).map_err(io_error)? {
        let path = entry.map_err(io_error)?.path();
        if path.extension().is_some_and(|e| e == "parquet") {
            polars_bail!(ComputeError: "output directory already contains Parquet files: {}", output_dir.display());
        }
    }

    let threads = options
        .threads
        .or_else(|| std::thread::available_parallelism().ok().map(|n| n.get()))
        .unwrap_or(1)
        .max(1);

    let (text_tx, text_rx) = bounded(8);
    let (block_tx, block_rx) = bounded::<Block>(2);

    std::thread::scope(|scope| {
        let unpacker = scope.spawn(move || source::unpack(source, text_tx));
        let splitter =
            scope.spawn(move || split::split_blocks(text_rx, block_tx, options.block_size));
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                let blocks = block_rx.clone();
                scope.spawn(move || write_blocks(blocks, output_dir, options))
            })
            .collect();
        // Only the workers may keep the queue open, so that the splitter stops if they all fail.
        drop(block_rx);

        let mut stats = BigQueryStats::default();
        let mut worker_error = None;
        for worker in workers {
            match worker.join().expect("SSIM parser thread panicked") {
                Ok(part) => stats.merge(part),
                Err(e) => worker_error = Some(e),
            }
        }
        // Report the earliest stage that failed: later ones only see a truncated stream.
        stats.bytes = splitter.join().expect("SSIM splitter thread panicked");
        unpacker
            .join()
            .expect("SSIM reader thread panicked")
            .map_err(io_error)?;
        if let Some(e) = worker_error {
            return Err(e);
        }
        stats.files.sort();
        Ok(stats)
    })
}

fn write_blocks(
    blocks: Receiver<Block>,
    output_dir: &Path,
    options: &BigQueryOptions,
) -> PolarsResult<BigQueryStats> {
    let mut stats = BigQueryStats::default();
    for block in blocks {
        let mut parser = BlockParser::new(block.text.len());
        parser.parse(&block);
        stats.merge(parser.take_stats());
        if parser.is_empty() {
            continue;
        }
        let mut df = parser.finish(options.snapshot_date, &options.source_name)?;
        let path = output_dir.join(format!("part-{:05}.parquet", block.index));
        let file = File::create(&path).map_err(io_error)?;
        ParquetWriter::new(file)
            .with_compression(ParquetCompression::Zstd(None))
            .with_row_group_size(Some(usize::MAX))
            .finish(&mut df)?;
        stats.files.push(path);
    }
    Ok(stats)
}

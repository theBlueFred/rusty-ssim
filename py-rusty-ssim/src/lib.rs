use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3_polars::PyDataFrame;

use pyo3::types::PyDict;
use rusty_ssim_core::{BigQueryOptions, ReadSeek, ssim_to_bigquery_parquet};
use std::fs::File;
use std::io::{Error, Read, Seek, SeekFrom};
use std::path::PathBuf;

pub use rusty_ssim_core::{ssim_to_csv, ssim_to_dataframe, ssim_to_dataframes, ssim_to_parquets};

#[inline(always)]
fn runtime_error(msg: String) -> PyErr {
    PyRuntimeError::new_err(msg)
}

#[inline(always)]
fn value_error(msg: String) -> PyErr {
    PyValueError::new_err(msg)
}

#[pyfunction]
#[pyo3(signature = (file_path, output_path, batch_size=10000, buffer_size=8192, condense_segments=false))]
fn parse_ssim_to_csv(
    py: Python<'_>,
    file_path: &str,
    output_path: &str,
    batch_size: Option<usize>,
    buffer_size: Option<usize>,
    condense_segments: Option<bool>,
) -> PyResult<()> {
    py.detach(|| {
        ssim_to_csv(
            file_path,
            output_path,
            batch_size,
            buffer_size,
            condense_segments,
        )
    })
    .map_err(|e| runtime_error(format!("Failed to process SSIM file: {}", e)))
}

#[pyfunction]
#[pyo3(signature = (file_path, output_path=".", compression="uncompressed", batch_size=10000, buffer_size=8192, condense_segments=false, serialize_segments=false))]
fn parse_ssim_to_parquets(
    py: Python<'_>,
    file_path: &str,
    output_path: Option<&str>,
    compression: Option<&str>,
    batch_size: Option<usize>,
    buffer_size: Option<usize>,
    condense_segments: Option<bool>,
    serialize_segments: Option<bool>,
) -> PyResult<()> {
    py.detach(|| {
        ssim_to_parquets(
            file_path,
            output_path,
            compression,
            batch_size,
            buffer_size,
            condense_segments,
            serialize_segments
        )
    })
    .map_err(|e| runtime_error(format!("Failed to process SSIM file: {}", e)))
}

#[pyfunction]
#[pyo3(signature = (file_path, batch_size=10000, buffer_size=8192))]
fn split_ssim_to_dataframes(
    py: Python<'_>,
    file_path: &str,
    batch_size: Option<usize>,
    buffer_size: Option<usize>,
) -> PyResult<(PyDataFrame, PyDataFrame, PyDataFrame)> {
    let (carrier_df, flights_df, segments_df) = py
        .detach(|| ssim_to_dataframes(file_path, batch_size, buffer_size))
        .map_err(|e| value_error(e.to_string()))?;

    Ok((
        PyDataFrame(carrier_df),
        PyDataFrame(flights_df),
        PyDataFrame(segments_df),
    ))
}

#[pyfunction]
#[pyo3(signature = (file_path, batch_size=10000, buffer_size=8192, condense_segments=false, serialize_segments=false))]
fn parse_ssim_to_dataframe(
    py: Python<'_>,
    file_path: &str,
    batch_size: Option<usize>,
    buffer_size: Option<usize>,
    condense_segments: Option<bool>,
    serialize_segments: Option<bool>
) -> PyResult<PyDataFrame> {
    let ssim_dataframe = py
        .detach(|| ssim_to_dataframe(file_path, batch_size, buffer_size, condense_segments, serialize_segments))
        .map_err(|e| value_error(e.to_string()))?;

    Ok(PyDataFrame(ssim_dataframe))
}

/// A seekable binary Python file object, such as a Cloud Storage blob opened for reading.
struct PythonFile(Py<PyAny>);

impl Read for PythonFile {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        Python::attach(|py| {
            let data = self.0.call_method1(py, "read", (buf.len(),))?;
            let data: &[u8] = data.extract(py)?;
            let target = buf
                .get_mut(..data.len())
                .ok_or_else(|| value_error("read() returned too many bytes".to_string()))?;
            target.copy_from_slice(data);
            Ok(data.len())
        })
        .map_err(|e: PyErr| Error::other(e))
    }
}

impl Seek for PythonFile {
    fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
        let (offset, whence) = match position {
            SeekFrom::Start(n) => (n as i64, 0),
            SeekFrom::Current(n) => (n, 1),
            SeekFrom::End(n) => (n, 2),
        };
        Python::attach(|py| {
            self.0.call_method1(py, "seek", (offset, whence))?;
            self.0.call_method0(py, "tell")?.extract(py)
        })
        .map_err(|e: PyErr| Error::other(e))
    }
}

/// `source` is a path or a seekable binary file object. `snapshot_date` is in days since
/// 1970-01-01. The typed wrapper is in `rustyssim/gcp.py`.
#[pyfunction]
fn _bigquery_parquet<'py>(
    py: Python<'py>,
    source: Bound<'py, PyAny>,
    output_dir: PathBuf,
    snapshot_date: i32,
    source_name: String,
    block_size: usize,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let source: Box<dyn ReadSeek> = match source.extract::<PathBuf>() {
        Ok(path) => Box::new(File::open(path)?),
        Err(_) => Box::new(PythonFile(source.unbind())),
    };
    let options = BigQueryOptions {
        snapshot_date,
        source_name,
        block_size,
        threads,
    };
    let stats = py
        .detach(|| ssim_to_bigquery_parquet(source, &output_dir, &options))
        .map_err(|e| runtime_error(format!("Failed to process SSIM file: {}", e)))?;

    let result = PyDict::new(py);
    result.set_item("bytes", stats.bytes)?;
    result.set_item("carrier_sections", stats.carrier_sections)?;
    result.set_item("flight_legs", stats.flight_legs)?;
    result.set_item("segments", stats.segments)?;
    result.set_item("orphan_segments", stats.orphan_segments)?;
    result.set_item("skipped_records", stats.skipped_records)?;
    result.set_item("invalid_values", stats.invalid_values)?;
    result.set_item("files", stats.files)?;
    Ok(result)
}

#[pymodule]
fn rustyssim(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(parse_ssim_to_dataframe, m)?)?;
    m.add_function(wrap_pyfunction!(split_ssim_to_dataframes, m)?)?;
    m.add_function(wrap_pyfunction!(parse_ssim_to_csv, m)?)?;
    m.add_function(wrap_pyfunction!(parse_ssim_to_parquets, m)?)?;
    m.add_function(wrap_pyfunction!(_bigquery_parquet, m)?)?;
    Ok(())
}

//! Fetching and decompressing the source file.

use crossbeam_channel::{Receiver, Sender, bounded};
use flate2::read::{DeflateDecoder, MultiGzDecoder};
use std::io::{self, BufReader, Error, ErrorKind, Read, Seek, SeekFrom};

const FETCH_SIZE: usize = 8 * 1024 * 1024;
const TEXT_SIZE: usize = 4 * 1024 * 1024;

pub trait ReadSeek: Read + Seek + Send {}
impl<T: Read + Seek + Send> ReadSeek for T {}

/// Decompressed text on its way to the splitter.
pub(super) enum Text {
    Chunk(Vec<u8>),
    /// The current file ended; the next chunk starts a new one.
    EndOfFile,
}

enum Encoding {
    Plain,
    Gzip,
    Deflate,
    Deflate64,
}

/// A file inside a zip archive.
struct ZipEntry {
    name: String,
    start: u64,
    compressed_size: u64,
    size: u64,
    crc32: u32,
    encoding: Encoding,
}

fn invalid(message: String) -> Error {
    Error::new(ErrorKind::InvalidData, message)
}

/// Detect the source's format and send its decompressed text.
///
/// Returns `Ok` early if the receiver is gone, since the receiver then has its own error.
pub(super) fn unpack<R: Read + Seek + Send>(mut source: R, text: Sender<Text>) -> io::Result<()> {
    let mut magic = Vec::with_capacity(4);
    source.by_ref().take(4).read_to_end(&mut magic)?;
    source.seek(SeekFrom::Start(0))?;

    if magic.starts_with(b"PK") {
        for entry in zip_entries(&mut source)? {
            source.seek(SeekFrom::Start(entry.start))?;
            let mut crc = crc32fast::Hasher::new();
            let mut size = 0;
            let open = decode(
                (&mut source).take(entry.compressed_size),
                &entry.encoding,
                |chunk| {
                    crc.update(&chunk);
                    size += chunk.len() as u64;
                    text.send(Text::Chunk(chunk)).is_ok()
                },
            )?;
            if !open {
                return Ok(());
            }
            if size != entry.size || crc.finalize() != entry.crc32 {
                return Err(invalid(format!(
                    "'{}' in the zip archive is damaged (checksum mismatch)",
                    entry.name
                )));
            }
            if text.send(Text::EndOfFile).is_err() {
                return Ok(());
            }
        }
    } else {
        let encoding = if magic.starts_with(&[0x1f, 0x8b]) {
            Encoding::Gzip
        } else {
            Encoding::Plain
        };
        decode(source, &encoding, |chunk| {
            text.send(Text::Chunk(chunk)).is_ok()
        })?;
    }
    Ok(())
}

fn zip_entries<R: Read + Seek>(source: &mut R) -> io::Result<Vec<ZipEntry>> {
    let mut archive = zip::ZipArchive::new(BufReader::new(source)).map_err(Error::other)?;
    let mut entries = Vec::new();
    for i in 0..archive.len() {
        let file = archive.by_index_raw(i).map_err(Error::other)?;
        let name = file.name().map_err(Error::other)?.into_owned();
        if file.is_dir() || name.starts_with("__MACOSX/") {
            continue;
        }
        if file.encrypted() {
            return Err(invalid(format!(
                "'{name}' in the zip archive is password protected"
            )));
        }
        #[allow(deprecated)] // The named variants need zip's own decompressors compiled in.
        let encoding = match file.compression().to_u16() {
            0 => Encoding::Plain,
            8 => Encoding::Deflate,
            9 => Encoding::Deflate64,
            other => {
                return Err(invalid(format!(
                    "'{name}' uses unsupported zip compression method {other}"
                )));
            }
        };
        entries.push(ZipEntry {
            start: file
                .data_start()
                .ok_or_else(|| invalid(format!("cannot locate '{name}' in the zip archive")))?,
            compressed_size: file.compressed_size(),
            size: file.size(),
            crc32: file.crc32(),
            name,
            encoding,
        });
    }
    if entries.is_empty() {
        return Err(invalid("the zip archive contains no files".to_string()));
    }
    Ok(entries)
}

/// Decompress `input` while another thread fetches it, passing text to `emit`.
///
/// Stops and returns `false` once `emit` does.
fn decode<R: Read + Send>(
    input: R,
    encoding: &Encoding,
    mut emit: impl FnMut(Vec<u8>) -> bool,
) -> io::Result<bool> {
    let (fetch_tx, fetch_rx) = bounded(4);
    std::thread::scope(|scope| {
        scope.spawn(move || fetch(input, fetch_tx));
        // Owned by this closure, so an early return drops it and stops the fetch thread.
        let fetched = FetchedReader {
            chunks: fetch_rx,
            current: Vec::new(),
            position: 0,
        };
        let mut reader: Box<dyn Read> = match encoding {
            Encoding::Plain => Box::new(fetched),
            Encoding::Gzip => Box::new(MultiGzDecoder::new(fetched)),
            Encoding::Deflate => Box::new(DeflateDecoder::new(fetched)),
            Encoding::Deflate64 => Box::new(deflate64::Deflate64Decoder::new(fetched)),
        };
        loop {
            let mut chunk = Vec::with_capacity(TEXT_SIZE);
            reader
                .by_ref()
                .take(TEXT_SIZE as u64)
                .read_to_end(&mut chunk)?;
            if chunk.is_empty() {
                return Ok(true);
            }
            if !emit(chunk) {
                return Ok(false);
            }
        }
    })
}

fn fetch<R: Read>(mut input: R, chunks: Sender<io::Result<Vec<u8>>>) {
    loop {
        let mut chunk = Vec::with_capacity(FETCH_SIZE);
        let result = input
            .by_ref()
            .take(FETCH_SIZE as u64)
            .read_to_end(&mut chunk);
        let done = match result {
            Ok(0) => return,
            Ok(_) => chunks.send(Ok(chunk)).is_err(),
            Err(e) => {
                let _ = chunks.send(Err(e));
                true
            }
        };
        if done {
            return;
        }
    }
}

struct FetchedReader {
    chunks: Receiver<io::Result<Vec<u8>>>,
    current: Vec<u8>,
    position: usize,
}

impl Read for FetchedReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.position == self.current.len() {
            match self.chunks.recv() {
                Ok(chunk) => {
                    self.current = chunk?;
                    self.position = 0;
                }
                Err(_) => return Ok(0),
            }
        }
        let n = buf.len().min(self.current.len() - self.position);
        buf[..n].copy_from_slice(&self.current[self.position..self.position + n]);
        self.position += n;
        Ok(n)
    }
}

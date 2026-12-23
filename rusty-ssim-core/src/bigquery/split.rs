//! Cutting the text into blocks that can be parsed independently.

use super::source::Text;
use crossbeam_channel::{Receiver, Sender};

/// Complete lines of SSIM text, never separating records of the same flight.
pub(super) struct Block {
    pub index: usize,
    pub text: Vec<u8>,
    /// The carrier record in force at the start of the block.
    pub carrier: Option<Vec<u8>>,
}

/// Collect text into blocks of about `block_size` bytes. Returns the total bytes seen.
pub(super) fn split_blocks(text: Receiver<Text>, blocks: Sender<Block>, block_size: usize) -> u64 {
    let capacity = block_size + block_size / 8;
    let mut buffer: Vec<u8> = Vec::with_capacity(capacity);
    let mut carrier = None;
    let mut index = 0;
    let mut bytes = 0;
    // Size at which to look for a cut. Grows if a buffer has no place to cut.
    let mut target = block_size;

    let mut send = |text: Vec<u8>, carrier: &mut Option<Vec<u8>>| {
        let next_carrier = carrier_after(&text, carrier.clone());
        let block = Block {
            index,
            text,
            carrier: std::mem::replace(carrier, next_carrier),
        };
        index += 1;
        blocks.send(block).is_ok()
    };

    for message in text {
        match message {
            Text::Chunk(chunk) => {
                bytes += chunk.len() as u64;
                buffer.extend_from_slice(&chunk);
                if buffer.len() < target {
                    continue;
                }
                match find_cut(&buffer) {
                    Some(cut) => {
                        let mut rest = Vec::with_capacity(capacity);
                        rest.extend_from_slice(&buffer[cut..]);
                        buffer.truncate(cut);
                        if !send(std::mem::replace(&mut buffer, rest), &mut carrier) {
                            return bytes;
                        }
                        target = block_size;
                    }
                    None => target = buffer.len() + block_size,
                }
            }
            Text::EndOfFile => {
                let rest = std::mem::replace(&mut buffer, Vec::with_capacity(capacity));
                if !rest.is_empty() && !send(rest, &mut carrier) {
                    return bytes;
                }
                carrier = None;
                target = block_size;
            }
        }
    }
    if !buffer.is_empty() {
        send(buffer, &mut carrier);
    }
    bytes
}

/// Operational suffix, airline and flight number.
fn flight_key(line: &[u8]) -> Option<&[u8]> {
    match line.first() {
        Some(b'3' | b'4') => line.get(1..9),
        _ => None,
    }
}

/// The last line start where a new flight or carrier begins.
fn find_cut(text: &[u8]) -> Option<usize> {
    // The text after the last newline may be an incomplete line, so it is never inspected.
    let mut end = memchr::memrchr(b'\n', text)?;
    let mut next: Option<(usize, &[u8])> = None;
    loop {
        let start = memchr::memrchr(b'\n', &text[..end]).map_or(0, |i| i + 1);
        let line = &text[start..end];
        if let Some((next_start, next_line)) = next {
            let new_flight = next_line.first() == Some(&b'3')
                && flight_key(line).is_some()
                && flight_key(line) != flight_key(next_line);
            if new_flight || next_line.first() == Some(&b'2') {
                return Some(next_start);
            }
        }
        if start == 0 {
            return None;
        }
        next = Some((start, line));
        end = start - 1;
    }
}

fn carrier_after(text: &[u8], mut carrier: Option<Vec<u8>>) -> Option<Vec<u8>> {
    let mut start = 0;
    while start < text.len() {
        let end = memchr::memchr(b'\n', &text[start..]).map_or(text.len(), |i| start + i);
        match text[start] {
            b'2' => carrier = Some(text[start..end].to_vec()),
            b'5' => carrier = None,
            _ => {}
        }
        start = end + 1;
    }
    carrier
}

#[cfg(test)]
mod tests {
    use super::*;
    use crossbeam_channel::unbounded;

    fn split(text: &str, chunk: usize, block_size: usize) -> Vec<Block> {
        let (text_tx, text_rx) = unbounded();
        let (block_tx, block_rx) = unbounded();
        for part in text.as_bytes().chunks(chunk) {
            text_tx.send(Text::Chunk(part.to_vec())).unwrap();
        }
        drop(text_tx);
        assert_eq!(
            split_blocks(text_rx, block_tx, block_size),
            text.len() as u64
        );
        block_rx.into_iter().collect()
    }

    #[test]
    fn blocks_keep_flights_together_and_lose_nothing() {
        let mut text = String::from("1HEADER\n");
        for airline in ["AA", "BB"] {
            text += &format!("2U{airline} \n");
            for flight in 0..50 {
                for leg in 1..3 {
                    text += &format!("3 {airline} {flight:04}01{leg:02}J\n");
                    text += &format!("4 {airline} {flight:04}01{leg:02}J\n");
                }
            }
            text += &format!("5 {airline} \n");
        }
        for chunk in [1, 7, 64] {
            let blocks = split(&text, chunk, 200);
            assert!(blocks.len() > 5);
            let joined: Vec<u8> = blocks.iter().flat_map(|b| b.text.clone()).collect();
            assert_eq!(joined, text.as_bytes());
            for (previous, block) in blocks.iter().zip(&blocks[1..]) {
                let last = previous.text.split(|b| *b == b'\n').rev().nth(1).unwrap();
                let first = block.text.split(|b| *b == b'\n').next().unwrap();
                assert!(first[0] == b'2' || flight_key(last) != flight_key(first));
                if first[0] == b'3' {
                    assert_eq!(block.carrier.as_ref().unwrap()[2..4], first[2..4]);
                }
            }
        }
    }
}

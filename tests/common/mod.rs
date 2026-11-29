//! Helpers for tests that need real model files.
//!
//! Models are looked up in `$KLLM_TEST_MODELS` or `<repo>/models`. A test
//! whose model is absent prints a notice and passes, so `cargo test` works
//! offline; set `KLLM_REQUIRE_MODELS=1` to turn absence into failure.

#![allow(dead_code)]

use std::path::PathBuf;

pub fn model(file: &str) -> Option<PathBuf> {
    let dir = std::env::var_os("KLLM_TEST_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models"));
    let path = dir.join(file);
    if path.exists() {
        return Some(path);
    }
    if std::env::var_os("KLLM_REQUIRE_MODELS").is_some() {
        panic!("required test model {} is missing", path.display());
    }
    eprintln!("skipping: {} not found", path.display());
    None
}

pub fn fixture(name: &str) -> serde_json::Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

/// Build a deterministic, runnable one-layer Llama GGUF for stateful tests.
pub fn tiny_model(name: &str) -> PathBuf {
    const DIM: usize = 16;
    const HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const FF: usize = 24;
    const VOCAB: usize = 32;
    const ALIGN: usize = 32;

    fn string_bytes(value: &str) -> Vec<u8> {
        let mut bytes = (value.len() as u64).to_le_bytes().to_vec();
        bytes.extend(value.as_bytes());
        bytes
    }
    fn values(count: usize, seed: u64) -> Vec<u8> {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..count)
            .flat_map(|_| {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                let bits = (state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as u32;
                (bits as f32 / 8_388_608.0 - 1.0).to_le_bytes()
            })
            .collect()
    }
    let string = |value: &str| {
        let mut bytes = 8_u32.to_le_bytes().to_vec();
        bytes.extend(string_bytes(value));
        bytes
    };
    let u32_value = |value: u32| {
        let mut bytes = 4_u32.to_le_bytes().to_vec();
        bytes.extend(value.to_le_bytes());
        bytes
    };
    let f32_value = |value: f32| {
        let mut bytes = 6_u32.to_le_bytes().to_vec();
        bytes.extend(value.to_le_bytes());
        bytes
    };
    let metadata = vec![
        ("general.architecture", string("llama")),
        ("general.name", string("kLLM tiny state fixture")),
        ("llama.block_count", u32_value(1)),
        ("llama.embedding_length", u32_value(DIM as u32)),
        ("llama.feed_forward_length", u32_value(FF as u32)),
        ("llama.attention.head_count", u32_value(HEADS as u32)),
        ("llama.attention.head_count_kv", u32_value(KV_HEADS as u32)),
        ("llama.context_length", u32_value(64)),
        ("llama.vocab_size", u32_value(VOCAB as u32)),
        ("llama.attention.layer_norm_rms_epsilon", f32_value(1e-5)),
        ("llama.rope.freq_base", f32_value(10_000.0)),
    ];
    let kv = KV_HEADS * (DIM / HEADS);
    let specs = [
        ("token_embd.weight", vec![DIM, VOCAB], 1),
        ("output_norm.weight", vec![DIM], 2),
        ("output.weight", vec![DIM, VOCAB], 3),
        ("blk.0.attn_norm.weight", vec![DIM], 10),
        ("blk.0.attn_q.weight", vec![DIM, DIM], 20),
        ("blk.0.attn_k.weight", vec![DIM, kv], 30),
        ("blk.0.attn_v.weight", vec![DIM, kv], 40),
        ("blk.0.attn_output.weight", vec![DIM, DIM], 50),
        ("blk.0.ffn_norm.weight", vec![DIM], 60),
        ("blk.0.ffn_gate.weight", vec![DIM, FF], 70),
        ("blk.0.ffn_up.weight", vec![DIM, FF], 80),
        ("blk.0.ffn_down.weight", vec![FF, DIM], 90),
    ];
    let tensors: Vec<_> = specs
        .into_iter()
        .map(|(name, dimensions, seed)| {
            let elements = dimensions.iter().product();
            (name, dimensions, values(elements, seed))
        })
        .collect();

    let mut header = b"GGUF".to_vec();
    header.extend(3_u32.to_le_bytes());
    header.extend((tensors.len() as u64).to_le_bytes());
    header.extend((metadata.len() as u64).to_le_bytes());
    for (key, value) in metadata {
        header.extend(string_bytes(key));
        header.extend(value);
    }
    let mut directory = Vec::new();
    let mut offset = 0_u64;
    for (tensor_name, dimensions, bytes) in &tensors {
        directory.extend(string_bytes(tensor_name));
        directory.extend((dimensions.len() as u32).to_le_bytes());
        for dimension in dimensions {
            directory.extend((*dimension as u64).to_le_bytes());
        }
        directory.extend(0_u32.to_le_bytes()); // F32
        directory.extend(offset.to_le_bytes());
        offset += (bytes.len() as u64).next_multiple_of(ALIGN as u64);
    }
    header.extend(directory);
    while !header.len().is_multiple_of(ALIGN) {
        header.push(0);
    }
    for (_, _, bytes) in tensors {
        header.extend(bytes);
        while !header.len().is_multiple_of(ALIGN) {
            header.push(0);
        }
    }
    let directory = std::env::temp_dir().join(format!("kllm-tiny-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join(name);
    std::fs::write(&path, header).unwrap();
    path
}

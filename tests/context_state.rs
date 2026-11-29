//! Persistent compiled-context correctness.

mod common;

use std::fs;

use kllm::model::{Logits, Model};

#[test]
fn restored_context_matches_uninterrupted_session() {
    let model_path = common::tiny_model("context-state.gguf");
    let model = Model::load(model_path).unwrap();
    let vocab = model.config.n_vocab as u32;
    let prefix: Vec<u32> = (0..32).map(|i| (13 + i * 7919) % vocab).collect();
    let suffix: Vec<u32> = (0..7).map(|i| (29 + i * 3571) % vocab).collect();
    let path = std::env::temp_dir().join(format!(
        "kllm-context-state-{}-{}.kctx",
        std::process::id(),
        std::thread::current().name().unwrap_or("test")
    ));

    let mut uninterrupted = model.new_session(64, 32).unwrap();
    uninterrupted.forward(&prefix, Logits::Last).unwrap();
    let saved = uninterrupted.save_context(&path).unwrap();
    assert_eq!(saved.tokens, prefix.len());
    assert!(saved.bytes > 0);
    let expected = uninterrupted
        .forward(&suffix, Logits::Last)
        .unwrap()
        .to_vec();

    let mut restored = model.new_session(64, 32).unwrap();
    let loaded = restored.load_context(&path).unwrap();
    assert_eq!(loaded.tokens, prefix.len());
    assert_eq!(restored.history(), prefix);
    let actual = restored.forward(&suffix, Logits::Last).unwrap();
    assert_eq!(actual.len(), expected.len());
    assert!(
        actual
            .iter()
            .zip(&expected)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "restoring a context image changed the continuation logits"
    );
    assert_eq!(restored.history(), [prefix, suffix].concat());

    let _ = fs::remove_file(path);
}

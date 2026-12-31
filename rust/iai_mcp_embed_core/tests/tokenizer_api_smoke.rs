use tokenizers::{Tokenizer, TruncationDirection, TruncationParams, TruncationStrategy};

#[test]
fn truncation_api_compiles_and_runs() {
    let cache_root = dirs::home_dir().unwrap().join(".cache/huggingface/hub");
    let candidate = cache_root
        .join("models--BAAI--bge-small-en-v1.5")
        .join("snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/tokenizer.json");
    if !candidate.exists() {
        eprintln!(
            "tokenizer.json absent at {} — skipping smoke (lazy fetch happens on first embedder use)",
            candidate.display()
        );
        return;
    }

    let mut tokenizer = Tokenizer::from_file(&candidate).expect("from_file");

    let trunc = TruncationParams {
        max_length: 512,
        strategy: TruncationStrategy::LongestFirst,
        stride: 0,
        direction: TruncationDirection::Right,
    };
    tokenizer
        .with_truncation(Some(trunc))
        .expect("with_truncation should accept Some(TruncationParams)");

    let long_text = "word ".repeat(800);
    let encoding = tokenizer.encode(long_text.as_str(), true).expect("encode");
    assert!(
        encoding.get_ids().len() <= 512,
        "truncation did NOT trim to 512 tokens (got {})",
        encoding.get_ids().len()
    );
}

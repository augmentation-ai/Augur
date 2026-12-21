#[test]
fn shared_forks() {
    let lab = TempDir::new("forks");
    let (hf, moe, _) = build_synthetic_moe_fixture(&lab.path, "google/gemma-4-26B-A4B-it", true);
    let engine = Gemma4MoeEngine::load_with_threads(&hf, &moe, None, 2).unwrap();
    let mut a: Vec<_> = (0..2060).map(|i| 1 + i % 19).collect();
    let mut b = a.clone();
    b[1697..].fill(22);
    let run = |prompt: &[u32]| {
        let start = std::time::Instant::now();
        let (out, t) = engine
            .generate_with_prefix_cache(prompt, 2, 0., 1., 7)
            .unwrap();
        eprintln!(
            "synthetic tokens={} reused={} prefill={} elapsed_us={}",
            prompt.len(),
            t.prefix_cache_hits,
            prompt.len() - t.prefix_cache_hits,
            start.elapsed().as_micros()
        );
        (out, t.prefix_cache_hits)
    };
    assert_eq!(run(&a).1, 0);
    assert_eq!(run(&b).1, 1697);
    a[2052..].fill(23);
    let (out, hits) = run(&a);
    assert_eq!(hits, 2052, "longest committed branch evicted");
    let (dup, exact) = run(&a);
    assert_eq!(exact, 2059);
    assert_eq!(dup, out);
    for id in 24..29 {
        run(&[id, 1, 2]);
    }
    assert_eq!(run(&a), (out.clone(), 0), "four newer entries evict the old fork");
    assert_eq!(run(&a), (out.clone(), 2059));
    engine.clear_prefix_kv_cache();
    assert_eq!(run(&a), (out, 0));
}

#[test]
fn parallel_queries() {
    use augur_gemma4_moe_infer::model::KvCache;
    let lab = TempDir::new("queries");
    let (hf, moe, _) = build_synthetic_moe_fixture(&lab.path, "google/gemma-4-26B-A4B-it", true);
    let ids: Vec<u32> = (0..257).map(|i| 1 + (i * 7) % 29).collect();
    let run = |n| {
        let e = Gemma4MoeEngine::load_with_threads(&hf, &moe, None, n).unwrap();
        let mut kv = KvCache::new_for_config(&e.config);
        let mut tel = MoeRunTelemetry::default();
        let logits = e
            .forward_prefill_batch_all_logits_with_telemetry(&ids, 0, &mut kv, &mut tel, None)
            .unwrap();
        let bits = |v: Vec<Vec<f32>>| {
            v.into_iter()
                .flatten()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        };
        (bits(logits), bits(kv.k_layers), bits(kv.v_layers))
    };
    let one = run(1);
    assert!(one == run(8), "bit mismatch");
    let digest = sha256_bytes(
        &one.0
            .iter()
            .chain(&one.1)
            .chain(&one.2)
            .flat_map(|i| i.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    eprintln!("attention oracle {digest}");
}

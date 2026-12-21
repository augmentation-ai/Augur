#[test]
fn visual_prefill_accounting() {
    use augur_gemma4_moe_infer::model::*;
    use augur_gemma4_moe_infer::security::strict_json_parse;
    let td = TempDir::new("accounting");
    let (hf, m, _) = fixture_with_tower(&td.path, "google/gemma-4-26B-A4B-it", false, 64, true);
    let engine = Gemma4MoeEngine::load_with_threads(&hf, &m, None, 2).unwrap();
    let tok = augur_gemma4_moe_infer::tokenizer::Tokenizer::from_file(
        &hf.join("tokenizer.json"),
        engine.config.bos_token_id,
        engine.config.eos_token_ids.clone(),
    )
    .unwrap();
    let rgb = "ff0000".repeat(192 * 192);
    let extra = engine.project_raster(&rgb).unwrap().len() as u64 + 2;
    let image = format!(r#","image_rgb":"{rgb}""#);
    let text_len = tok.encode("hello world test", true).len() as u64;
    let mut warm = 0;
    for (i, opt) in ["", "", &image, ""].iter().enumerate() {
        let q =
            format!(r#"{{"id":1,"op":"infer","prompt":"hello world test","max_tokens":2{opt}}}"#);
        let (r, _) = handle_daemon_line(&engine, &tok, &q);
        let j = strict_json_parse(&r).unwrap();
        assert_eq!(
            j.get("prompt_tokens").unwrap().as_arr().unwrap().len() as u64,
            text_len
        );
        let effective = j.get("effective_prefill_tokens").unwrap().as_u64().unwrap();
        assert_eq!(effective, text_len + if i == 2 { extra } else { 0 });
        let hits = j.get("prefix_cache_hits").unwrap().as_u64().unwrap();
        if i == 1 {
            warm = engine.prefix_kv_cache_tokens();
            assert!(warm > 0 && hits > 0);
        } else if i == 2 {
            assert_eq!(hits, 0);
            assert_eq!(engine.prefix_kv_cache_tokens(), warm);
        } else if i == 3 {
            assert_eq!(hits, text_len - 1);
        }
    }
    let seq = AtomicU64::new(0);
    let mut plain = 0;
    for opt in ["", &image] {
        let body = format!(
            r#"{{"messages":[{{"role":"user","content":"hello world test"}}],"max_tokens":2{opt}}}"#
        );
        let (status, r) = handle_http_request_with_lock(
            &engine,
            &tok,
            "POST",
            "/v1/chat/completions",
            body.as_bytes(),
            None,
            &seq,
        );
        assert_eq!(status, 200);
        let j = strict_json_parse(&r).unwrap();
        let usage = j.get("usage").unwrap();
        let count = |k| usage.get(k).unwrap().as_u64().unwrap();
        let n = count("prompt_tokens");
        assert_eq!(count("total_tokens"), n + count("completion_tokens"));
        if opt.is_empty() {
            plain = n;
        } else {
            assert_eq!(n, plain + extra);
        }
    }
}

#[test]
fn visual_prefill() {
    visual_roundtrip(false);
}

#[test]
fn q4_full_image_rgb() {
    visual_roundtrip(true);
}

fn visual_roundtrip(q4: bool) {
    use augur_gemma4_moe_infer::model::*;
    let td = TempDir::new("visual");
    let (hf, m, _) = fixture_with_tower(&td.path, "google/gemma-4-26B-A4B-it", false, 64, true);
    let load = |threads| {
        let e = Gemma4MoeEngine::load_with_threads(&hf, &m, None, threads).unwrap();
        if q4 { e.with_q4_full().unwrap() } else { e }
    };
    let engine = load(2);
    let red = "ff0000".repeat(192 * 192);
    let visual = engine.project_raster(&red).unwrap();
    let reference: Vec<f32> = include_str!("vision_reference.txt")
        .split_whitespace()
        .map(|n| n.parse().unwrap())
        .collect();
    assert_eq!(visual.len(), 16);
    assert_eq!(visual.iter().flatten().count(), reference.len());
    let delta = visual
        .iter()
        .flatten()
        .zip(reference)
        .map(|(got, want)| (got - want).abs())
        .reduce(f32::max)
        .unwrap();
    println!("Visual projection max absolute error {delta:e}");
    assert!(
        visual.iter().flatten().all(|v| v.is_finite()) && delta <= 1e-5,
        "projection drift"
    );
    let blue = "0000ff".repeat(192 * 192);
    let ids = vec![4; 35];
    let a = engine.image_logits(&ids, 24, &red).unwrap();
    let b = engine.image_logits(&ids, 24, &blue).unwrap();
    assert!(a.iter().zip(&b).any(|(x, y)| (x - y).abs() > 1e-5));
    assert_eq!(a, load(1).image_logits(&ids, 24, &red).unwrap());
    assert!(engine.image_logits(&ids, 0, "abc").is_err());
    let tok = augur_gemma4_moe_infer::tokenizer::Tokenizer::from_file(
        &hf.join("tokenizer.json"),
        engine.config.bos_token_id,
        engine.config.eos_token_ids.clone(),
    )
    .unwrap();
    let seq = AtomicU64::new(0);
    let payload = |rgb: &str, stream: bool| {
        format!(
            r#"{{"messages":[{{"role":"user","content":"hello"}}],"max_tokens":2,"stream":{stream},"image_rgb":"{rgb}"}}"#
        )
    };
    let request = |body: &str| {
        handle_http_request_with_lock(
            &engine,
            &tok,
            "POST",
            "/v1/chat/completions",
            body.as_bytes(),
            None,
            &seq,
        )
    };
    assert_eq!(request(&payload("aa", false)).0, 400);
    let (status, json) = request(&payload(&red, false));
    assert_eq!(status, 200, "{json}");
    assert!(json.contains("\"image_processed\":true"));
    let mut out = Vec::new();
    stream_http_chat_sse_for_writer(
        &mut out,
        &engine,
        &tok,
        payload(&blue, true).as_bytes(),
        None,
        &seq,
    )
    .unwrap();
    assert!(String::from_utf8(out)
        .unwrap()
        .contains("X-Augur-Image: processed"));
    let (reply, _) = handle_daemon_line(
        &engine,
        &tok,
        &format!(r#"{{"id":1,"op":"infer","prompt":"hello","max_tokens":2,"image_rgb":"{red}"}}"#),
    );
    assert!(reply.contains("\"image_processed\":true"), "{reply}");
    assert_eq!(engine.prefix_kv_cache_tokens(), 0);
}

#[test]
fn image_and_text_disconnect_policy() {
    use augur_gemma4_moe_infer::model::stream_http_chat_sse_for_writer;
    struct Broken;
    impl std::io::Write for Broken {
        fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::ErrorKind::BrokenPipe.into())
        }
    }
    let td = TempDir::new("visual_abort");
    let (hf, m, _) = fixture_with_tower(&td.path, "google/gemma-4-26B-A4B-it", false, 64, true);
    for q4 in [false, true] {
        let e = Gemma4MoeEngine::load_with_threads(&hf, &m, None, 2).unwrap();
        let engine = if q4 { e.with_q4_full().unwrap() } else { e };
        let tok = augur_gemma4_moe_infer::tokenizer::Tokenizer::from_file(
            &hf.join("tokenizer.json"), engine.config.bos_token_id, engine.config.eos_token_ids.clone(),
        ).unwrap();
        for image in [format!(r#","image_rgb":"{}""#, "ff0000".repeat(192 * 192)), String::new()] {
            engine.generate_with_prefix_cache(&[4, 4, 4], 1, 0., 1., 1).unwrap();
            let before = engine.prefix_kv_cache_tokens();
            assert!(before > 0);
            let body = format!(r#"{{"messages":[{{"role":"user","content":"hello"}}],"max_tokens":2,"stream":true{image}}}"#);
            let aborts = engine.sse_disconnect_aborts();
            stream_http_chat_sse_for_writer(&mut Broken, &engine, &tok, body.as_bytes(), None, &AtomicU64::new(0)).unwrap();
            assert_eq!(engine.sse_disconnect_aborts(), aborts + 1);
            assert_eq!(engine.prefix_kv_cache_tokens(), if q4 { before } else { 0 });
        }
    }
}

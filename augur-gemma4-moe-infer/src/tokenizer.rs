// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

//! Zero-dependency `tokenizer.json` encoder & decoder for Gemma-4 / BPE / WordLevel vocabularies
//! with `MAX_VOCAB_ID` bound, `added_tokens[].special` tracking, normalizer/pre_tokenizer/decoder
//! validation, and UTF-8 `<0xXX>` byte-fallback codec.

use crate::security::{read_regular_nofollow_capped, JsonParser, JsonValue};
use crate::{InferError, Result};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

pub const MAX_VOCAB_ID: usize = 1_048_576;

pub struct AddedTokenRule {
    pub content: String,
    pub id: u32,
    pub lstrip: bool,
    pub rstrip: bool,
}

#[derive(Clone, Debug)]
enum NormalizerStep {
    Prepend(String),
    Replace { pattern: String, content: String },
    Lowercase,
}

#[derive(Clone, Debug)]
enum PreTokenizerStep {
    Metaspace {
        replacement: String,
        prepend_scheme: String,
        split: bool,
    },
    Whitespace,
    WhitespaceSplit,
    Digits {
        individual_digits: bool,
    },
    SplitMergedWithPrevious(String),
}

#[derive(Clone, Debug)]
enum DecoderStep {
    ByteFallback,
    Fuse,
    Strip {
        content: String,
        start: usize,
        stop: usize,
    },
    Replace {
        pattern: String,
        content: String,
    },
    Metaspace {
        replacement: String,
        prepend_scheme: String,
    },
}

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    id_to_piece: Vec<String>,
    merges: HashMap<(String, String), usize>,
    added_special_ids: HashSet<u32>,
    added_sorted: Vec<AddedTokenRule>,
    normalizers: Vec<NormalizerStep>,
    pre_tokenizers: Vec<PreTokenizerStep>,
    decoders: Vec<DecoderStep>,
    has_decoder: bool,
    is_bpe: bool,
    fuse_unk: bool,
    byte_fallback: bool,
    unk_token_str: Option<String>,
    pub bos_id: Option<u32>,
    pub eos_ids: Vec<u32>,
    pub unk_id: Option<u32>,
}

fn extract_single_string_pattern<'a>(node: &'a JsonValue, ctx: &str) -> Result<&'a str> {
    let pat_obj = node
        .get("pattern")
        .and_then(|p| p.as_obj())
        .ok_or_else(|| {
            InferError::policy(
                "unsupported_tokenizer_config",
                format!("{ctx} requires pattern object"),
            )
        })?;
    if pat_obj.len() != 1 {
        return Err(InferError::policy(
            "unsupported_tokenizer_config",
            format!("{ctx} pattern must have a single key"),
        ));
    }
    pat_obj
        .get("String")
        .and_then(|v| v.as_str())
        .ok_or_else(|| {
            InferError::policy(
                "unsupported_tokenizer_config",
                format!("{ctx} requires pattern.String"),
            )
        })
}

fn validate_normalizer(node: &JsonValue, steps: &mut Vec<NormalizerStep>) -> Result<()> {
    if matches!(node, JsonValue::Null) {
        return Ok(());
    }
    let ntype = node.get("type").and_then(|v| v.as_str()).ok_or_else(|| {
        InferError::policy("unsupported_tokenizer_config", "normalizer missing type")
    })?;
    match ntype {
        "Sequence" => {
            let arr = node
                .get("normalizers")
                .and_then(|v| v.as_arr())
                .ok_or_else(|| {
                    InferError::policy(
                        "unsupported_tokenizer_config",
                        "Sequence normalizer missing normalizers",
                    )
                })?;
            for item in arr {
                validate_normalizer(item, steps)?;
            }
            Ok(())
        }
        "Prepend" => {
            let prepend = node.get("prepend").and_then(|v| v.as_str()).unwrap_or("");
            if prepend != "\u{2581}" {
                return Err(InferError::policy(
                    "unsupported_tokenizer_config",
                    format!("unsupported Prepend normalizer prepend={prepend:?}"),
                ));
            }
            steps.push(NormalizerStep::Prepend(prepend.to_string()));
            Ok(())
        }
        "Replace" => {
            let pat = extract_single_string_pattern(node, "Replace normalizer")?;
            let content = node
                .get("content")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    InferError::policy(
                        "unsupported_tokenizer_config",
                        "Replace normalizer missing content",
                    )
                })?;
            if pat != " " || content != "\u{2581}" {
                return Err(InferError::policy(
                    "unsupported_tokenizer_config",
                    format!("unsupported Replace normalizer ({pat:?} -> {content:?})"),
                ));
            }
            steps.push(NormalizerStep::Replace {
                pattern: pat.to_string(),
                content: content.to_string(),
            });
            Ok(())
        }
        "Lowercase" => {
            steps.push(NormalizerStep::Lowercase);
            Ok(())
        }
        other => Err(InferError::policy(
            "unsupported_tokenizer_config",
            format!("unsupported tokenizer normalizer type '{other}'"),
        )),
    }
}

fn validate_pre_tokenizer(node: &JsonValue, steps: &mut Vec<PreTokenizerStep>) -> Result<()> {
    if matches!(node, JsonValue::Null) {
        return Ok(());
    }
    let ptype = node.get("type").and_then(|v| v.as_str()).ok_or_else(|| {
        InferError::policy("unsupported_tokenizer_config", "pre_tokenizer missing type")
    })?;
    match ptype {
        "Sequence" => {
            let arr = node
                .get("pretokenizers")
                .and_then(|v| v.as_arr())
                .ok_or_else(|| {
                    InferError::policy(
                        "unsupported_tokenizer_config",
                        "Sequence pre_tokenizer missing pretokenizers",
                    )
                })?;
            for item in arr {
                validate_pre_tokenizer(item, steps)?;
            }
            Ok(())
        }
        "Metaspace" => {
            let replacement = node
                .get("replacement")
                .and_then(|v| v.as_str())
                .unwrap_or("\u{2581}");
            if replacement != "\u{2581}" {
                return Err(InferError::policy(
                    "unsupported_tokenizer_config",
                    format!("unsupported Metaspace replacement={replacement:?}"),
                ));
            }
            let prepend_scheme = node
                .get("prepend_scheme")
                .and_then(|v| v.as_str())
                .unwrap_or("always");
            if !matches!(prepend_scheme, "always" | "first" | "never") {
                return Err(InferError::policy(
                    "unsupported_tokenizer_config",
                    format!("unsupported Metaspace prepend_scheme={prepend_scheme:?}"),
                ));
            }
            let split = node.get("split").and_then(|v| v.as_bool()).unwrap_or(true);
            steps.push(PreTokenizerStep::Metaspace {
                replacement: replacement.to_string(),
                prepend_scheme: prepend_scheme.to_string(),
                split,
            });
            Ok(())
        }
        "Whitespace" => {
            steps.push(PreTokenizerStep::Whitespace);
            Ok(())
        }
        "WhitespaceSplit" => {
            steps.push(PreTokenizerStep::WhitespaceSplit);
            Ok(())
        }
        "Digits" => {
            let individual_digits = node
                .get("individual_digits")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            steps.push(PreTokenizerStep::Digits { individual_digits });
            Ok(())
        }
        "Split" => {
            let pat = extract_single_string_pattern(node, "Split pre_tokenizer")?;
            if pat.is_empty() {
                return Err(InferError::policy(
                    "unsupported_tokenizer_config",
                    "Split pre_tokenizer pattern.String must be non-empty",
                ));
            }
            let behavior = node
                .get("behavior")
                .and_then(|v| v.as_str())
                .unwrap_or("Isolated");
            if behavior != "MergedWithPrevious" {
                return Err(InferError::policy(
                    "unsupported_tokenizer_config",
                    format!("unsupported Split behavior '{behavior}'"),
                ));
            }
            match node.get("invert") {
                Some(JsonValue::Bool(false)) => {}
                _ => {
                    return Err(InferError::policy(
                        "unsupported_tokenizer_config",
                        "Split requires invert=false",
                    ));
                }
            }
            steps.push(PreTokenizerStep::SplitMergedWithPrevious(pat.to_string()));
            Ok(())
        }
        other => Err(InferError::policy(
            "unsupported_tokenizer_config",
            format!("unsupported tokenizer pre_tokenizer type '{other}'"),
        )),
    }
}

fn validate_decoder(node: &JsonValue, steps: &mut Vec<DecoderStep>) -> Result<()> {
    if matches!(node, JsonValue::Null) {
        return Ok(());
    }
    let dtype = node.get("type").and_then(|v| v.as_str()).ok_or_else(|| {
        InferError::policy("unsupported_tokenizer_config", "decoder missing type")
    })?;
    match dtype {
        "Sequence" => {
            let arr = node
                .get("decoders")
                .and_then(|v| v.as_arr())
                .ok_or_else(|| {
                    InferError::policy(
                        "unsupported_tokenizer_config",
                        "Sequence decoder missing decoders",
                    )
                })?;
            for item in arr {
                validate_decoder(item, steps)?;
            }
            Ok(())
        }
        "Strip" => {
            let content = node
                .get("content")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    InferError::policy(
                        "unsupported_tokenizer_config",
                        "Strip decoder missing content",
                    )
                })?;
            let start = node.get("start").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let stop = node.get("stop").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            steps.push(DecoderStep::Strip {
                content: content.to_string(),
                start,
                stop,
            });
            Ok(())
        }
        "Metaspace" => {
            let replacement = node
                .get("replacement")
                .and_then(|v| v.as_str())
                .unwrap_or("\u{2581}");
            let scheme = node
                .get("prepend_scheme")
                .and_then(|v| v.as_str())
                .unwrap_or("always");
            if !matches!(scheme, "always" | "first" | "never") {
                return Err(InferError::policy(
                    "unsupported_tokenizer_config",
                    format!("unsupported Metaspace decoder prepend_scheme={scheme:?}"),
                ));
            }
            steps.push(DecoderStep::Metaspace {
                replacement: replacement.to_string(),
                prepend_scheme: scheme.to_string(),
            });
            Ok(())
        }
        "Replace" => {
            let pat = extract_single_string_pattern(node, "Replace decoder")?;
            let content = node
                .get("content")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    InferError::policy(
                        "unsupported_tokenizer_config",
                        "Replace decoder missing content",
                    )
                })?;
            steps.push(DecoderStep::Replace {
                pattern: pat.to_string(),
                content: content.to_string(),
            });
            Ok(())
        }
        "ByteFallback" => {
            steps.push(DecoderStep::ByteFallback);
            Ok(())
        }
        "Fuse" => {
            steps.push(DecoderStep::Fuse);
            Ok(())
        }
        other => Err(InferError::policy(
            "unsupported_tokenizer_config",
            format!("unsupported tokenizer decoder type '{other}'"),
        )),
    }
}

struct ParsedTokenizerJson {
    root_fields: BTreeMap<String, JsonValue>,
    model_fields: BTreeMap<String, JsonValue>,
    has_model: bool,
    non_obj_model: bool,
    vocab: Option<HashMap<String, u32>>,
    non_obj_vocab: bool,
    max_vocab_id: usize,
    deferred_vocab_err: Option<InferError>,
    raw_merges: Option<Vec<(String, String)>>,
    deferred_merges_err: Option<InferError>,
    non_arr_merges: bool,
}

fn expect_colon(p: &mut JsonParser<'_>) -> Result<()> {
    if p.peek() != Some(b':') {
        return Err(InferError::policy("json_parse", "expected ':' after key"));
    }
    p.pos += 1;
    Ok(())
}

fn stream_vocab_object(
    p: &mut JsonParser<'_>,
) -> Result<(HashMap<String, u32>, usize, Option<InferError>)> {
    if p.depth > 128 {
        return Err(InferError::policy(
            "json_depth",
            "JSON nesting depth exceeded",
        ));
    }
    p.pos += 1; // '{'
    p.depth += 1;
    let mut vocab = HashMap::with_capacity(4096);
    let mut max_id = 0usize;
    let mut deferred_err: Option<(String, InferError)> = None;
    if p.peek() == Some(b'}') {
        p.pos += 1;
        p.depth -= 1;
        return Ok((vocab, max_id, None));
    }
    loop {
        if p.peek() != Some(b'"') {
            return Err(InferError::policy(
                "json_parse",
                "expected object key string",
            ));
        }
        let key = p.parse_string()?;
        expect_colon(p)?;
        let id_opt: Option<u64> = match p.peek() {
            Some(b'0'..=b'9') => {
                let start = p.pos;
                let mut val: u64 = 0;
                let mut overflow = false;
                while p.pos < p.bytes.len() && p.bytes[p.pos].is_ascii_digit() {
                    let d = (p.bytes[p.pos] - b'0') as u64;
                    if let Some(next) = val.checked_mul(10).and_then(|v| v.checked_add(d)) {
                        val = next;
                    } else {
                        overflow = true;
                    }
                    p.pos += 1;
                }
                if matches!(p.bytes.get(p.pos), Some(b'.' | b'e' | b'E')) || overflow {
                    p.pos = start;
                    let v = p.parse_value()?;
                    v.as_u64()
                } else if val > i64::MAX as u64 {
                    None
                } else {
                    Some(val)
                }
            }
            _ => {
                let v = p.parse_value()?;
                v.as_u64()
            }
        };
        let mut record_err = |k: &str, err: InferError| {
            let replace = match &deferred_err {
                None => true,
                Some((prev_k, _)) => k < prev_k.as_str(),
            };
            if replace {
                deferred_err = Some((k.to_string(), err));
            }
        };
        let id_u32 = match id_opt {
            Some(id) => {
                let id_u = id as usize;
                if id_u > MAX_VOCAB_ID {
                    record_err(
                        &key,
                        InferError::policy(
                            "tokenizer_vocab_too_large",
                            format!("vocab token id {id_u} exceeds MAX_VOCAB_ID ({MAX_VOCAB_ID})"),
                        ),
                    );
                } else if id_u > max_id {
                    max_id = id_u;
                }
                id as u32
            }
            None => {
                record_err(
                    &key,
                    InferError::new("tokenizer_bad_id", "non-integer token id"),
                );
                0
            }
        };
        if vocab.insert(key, id_u32).is_some() {
            return Err(InferError::policy(
                "json_duplicate_key",
                "duplicate JSON key refused",
            ));
        }
        match p.peek() {
            Some(b',') => p.pos += 1,
            Some(b'}') => {
                p.pos += 1;
                p.depth -= 1;
                return Ok((vocab, max_id, deferred_err.map(|(_, e)| e)));
            }
            _ => {
                return Err(InferError::policy(
                    "json_parse",
                    "expected ',' or '}' in object",
                ))
            }
        }
    }
}

type StreamMergesResult = Result<(Vec<(String, String)>, Option<InferError>)>;

fn stream_merges_array(p: &mut JsonParser<'_>) -> StreamMergesResult {
    if p.depth > 128 {
        return Err(InferError::policy(
            "json_depth",
            "JSON nesting depth exceeded",
        ));
    }
    p.pos += 1; // '['
    p.depth += 1;
    let mut merges = Vec::with_capacity(4096);
    let mut deferred_err: Option<InferError> = None;
    if p.peek() == Some(b']') {
        p.pos += 1;
        p.depth -= 1;
        return Ok((merges, None));
    }
    let mut merges_kind_str: Option<bool> = None;
    loop {
        match p.peek() {
            Some(b'"') => {
                match merges_kind_str {
                    None => merges_kind_str = Some(true),
                    Some(false) => {
                        if deferred_err.is_none() {
                            deferred_err = Some(InferError::policy(
                                "unsupported_tokenizer_config",
                                "mixed string and pair-array entries in model.merges",
                            ));
                        }
                    }
                    Some(true) => {}
                }
                let s = p.parse_string()?;
                if let Some((lhs, rhs)) = s.split_once(' ') {
                    if lhs.is_empty() || rhs.is_empty() || rhs.contains(' ') {
                        if deferred_err.is_none() {
                            deferred_err = Some(InferError::policy(
                                "unsupported_tokenizer_config",
                                "invalid BPE merge string",
                            ));
                        }
                    } else if deferred_err.is_none() {
                        merges.push((lhs.to_string(), rhs.to_string()));
                    }
                } else if deferred_err.is_none() {
                    deferred_err = Some(InferError::policy(
                        "unsupported_tokenizer_config",
                        "invalid BPE merge string",
                    ));
                }
            }
            Some(b'[') => {
                match merges_kind_str {
                    None => merges_kind_str = Some(false),
                    Some(true) => {
                        if deferred_err.is_none() {
                            deferred_err = Some(InferError::policy(
                                "unsupported_tokenizer_config",
                                "mixed string and pair-array entries in model.merges",
                            ));
                        }
                    }
                    Some(false) => {}
                }
                if p.depth > 128 {
                    return Err(InferError::policy(
                        "json_depth",
                        "JSON nesting depth exceeded",
                    ));
                }
                p.pos += 1;
                p.depth += 1;
                if p.peek() == Some(b']') {
                    p.pos += 1;
                    p.depth -= 1;
                    if deferred_err.is_none() {
                        deferred_err = Some(InferError::policy(
                            "unsupported_tokenizer_config",
                            "BPE merge pair must be length 2",
                        ));
                    }
                } else {
                    let mut pair_ok = true;
                    let lhs = if p.peek() == Some(b'"') {
                        p.parse_string()?
                    } else {
                        let _ = p.parse_value()?;
                        pair_ok = false;
                        if deferred_err.is_none() {
                            deferred_err = Some(InferError::policy(
                                "unsupported_tokenizer_config",
                                "BPE merge pair element must be string",
                            ));
                        }
                        String::new()
                    };
                    match p.peek() {
                        Some(b']') => {
                            p.pos += 1;
                            p.depth -= 1;
                            if deferred_err.is_none() {
                                deferred_err = Some(InferError::policy(
                                    "unsupported_tokenizer_config",
                                    "BPE merge pair must be length 2",
                                ));
                            }
                        }
                        Some(b',') => {
                            p.pos += 1;
                            let rhs = if p.peek() == Some(b'"') {
                                p.parse_string()?
                            } else {
                                let _ = p.parse_value()?;
                                pair_ok = false;
                                if deferred_err.is_none() {
                                    deferred_err = Some(InferError::policy(
                                        "unsupported_tokenizer_config",
                                        "BPE merge pair element must be string",
                                    ));
                                }
                                String::new()
                            };
                            match p.peek() {
                                Some(b']') => {
                                    p.pos += 1;
                                    p.depth -= 1;
                                    if pair_ok && deferred_err.is_none() {
                                        merges.push((lhs, rhs));
                                    }
                                }
                                Some(b',') => {
                                    if deferred_err.is_none() {
                                        deferred_err = Some(InferError::policy(
                                            "unsupported_tokenizer_config",
                                            "BPE merge pair must be length 2",
                                        ));
                                    }
                                    loop {
                                        p.pos += 1;
                                        let _ = p.parse_value()?;
                                        match p.peek() {
                                            Some(b',') => continue,
                                            Some(b']') => {
                                                p.pos += 1;
                                                p.depth -= 1;
                                                break;
                                            }
                                            _ => {
                                                return Err(InferError::policy(
                                                    "json_parse",
                                                    "expected ',' or ']' in array",
                                                ))
                                            }
                                        }
                                    }
                                }
                                _ => {
                                    return Err(InferError::policy(
                                        "json_parse",
                                        "expected ',' or ']' in array",
                                    ))
                                }
                            }
                        }
                        _ => {
                            return Err(InferError::policy(
                                "json_parse",
                                "expected ',' or ']' in array",
                            ))
                        }
                    }
                }
            }
            _ => {
                let _ = p.parse_value()?;
                if deferred_err.is_none() {
                    deferred_err = Some(InferError::policy(
                        "unsupported_tokenizer_config",
                        "invalid BPE merge entry",
                    ));
                }
            }
        }
        match p.peek() {
            Some(b',') => p.pos += 1,
            Some(b']') => {
                p.pos += 1;
                p.depth -= 1;
                return Ok((merges, deferred_err));
            }
            _ => {
                return Err(InferError::policy(
                    "json_parse",
                    "expected ',' or ']' in array",
                ))
            }
        }
    }
}

fn parse_tokenizer_json(raw: &str) -> Result<ParsedTokenizerJson> {
    let mut p = JsonParser::new(raw);
    if p.peek() != Some(b'{') {
        let _ = p.parse_value()?;
        if p.peek().is_some() {
            return Err(InferError::policy(
                "json_trailing",
                "trailing bytes after JSON value",
            ));
        }
        return Err(InferError::new(
            "tokenizer_missing_model",
            "tokenizer.json missing model",
        ));
    }
    p.pos += 1;
    p.depth += 1;
    let mut root_fields = BTreeMap::new();
    let mut model_fields = BTreeMap::new();
    let mut has_model = false;
    let mut non_obj_model = false;
    let mut vocab: Option<HashMap<String, u32>> = None;
    let mut non_obj_vocab = false;
    let mut max_vocab_id = 0usize;
    let mut deferred_vocab_err: Option<InferError> = None;
    let mut raw_merges: Option<Vec<(String, String)>> = None;
    let mut deferred_merges_err: Option<InferError> = None;
    let mut non_arr_merges = false;

    if p.peek() != Some(b'}') {
        loop {
            if p.peek() != Some(b'"') {
                return Err(InferError::policy(
                    "json_parse",
                    "expected object key string",
                ));
            }
            let key = p.parse_string()?;
            expect_colon(&mut p)?;
            if key == "model" {
                if has_model {
                    return Err(InferError::policy(
                        "json_duplicate_key",
                        "duplicate JSON key 'model' refused",
                    ));
                }
                has_model = true;
                if p.peek() != Some(b'{') {
                    let _ = p.parse_value()?;
                    non_obj_model = true;
                } else {
                    p.pos += 1;
                    p.depth += 1;
                    if p.peek() != Some(b'}') {
                        loop {
                            if p.peek() != Some(b'"') {
                                return Err(InferError::policy(
                                    "json_parse",
                                    "expected object key string",
                                ));
                            }
                            let mkey = p.parse_string()?;
                            expect_colon(&mut p)?;
                            if mkey == "vocab" {
                                if vocab.is_some() || non_obj_vocab {
                                    return Err(InferError::policy(
                                        "json_duplicate_key",
                                        "duplicate JSON key 'vocab' refused",
                                    ));
                                }
                                if p.peek() != Some(b'{') {
                                    let _ = p.parse_value()?;
                                    non_obj_vocab = true;
                                } else {
                                    let (v, m_id, d_err) = stream_vocab_object(&mut p)?;
                                    vocab = Some(v);
                                    max_vocab_id = m_id;
                                    deferred_vocab_err = d_err;
                                }
                            } else if mkey == "merges" {
                                if raw_merges.is_some() || non_arr_merges {
                                    return Err(InferError::policy(
                                        "json_duplicate_key",
                                        "duplicate JSON key 'merges' refused",
                                    ));
                                }
                                if p.peek() != Some(b'[') {
                                    let _ = p.parse_value()?;
                                    non_arr_merges = true;
                                } else {
                                    let (m, d_merr) = stream_merges_array(&mut p)?;
                                    raw_merges = Some(m);
                                    deferred_merges_err = d_merr;
                                }
                            } else {
                                let val = p.parse_value()?;
                                if model_fields.insert(mkey.clone(), val).is_some() {
                                    return Err(InferError::policy(
                                        "json_duplicate_key",
                                        format!("duplicate JSON key '{mkey}' refused"),
                                    ));
                                }
                            }
                            match p.peek() {
                                Some(b',') => p.pos += 1,
                                Some(b'}') => {
                                    p.pos += 1;
                                    p.depth -= 1;
                                    break;
                                }
                                _ => {
                                    return Err(InferError::policy(
                                        "json_parse",
                                        "expected ',' or '}' in object",
                                    ))
                                }
                            }
                        }
                    } else {
                        p.pos += 1;
                        p.depth -= 1;
                    }
                }
            } else {
                let val = p.parse_value()?;
                if root_fields.insert(key.clone(), val).is_some() {
                    return Err(InferError::policy(
                        "json_duplicate_key",
                        format!("duplicate JSON key '{key}' refused"),
                    ));
                }
            }
            match p.peek() {
                Some(b',') => p.pos += 1,
                Some(b'}') => {
                    p.pos += 1;
                    p.depth -= 1;
                    break;
                }
                _ => {
                    return Err(InferError::policy(
                        "json_parse",
                        "expected ',' or '}' in object",
                    ))
                }
            }
        }
    } else {
        p.pos += 1;
        p.depth -= 1;
    }
    if p.peek().is_some() {
        return Err(InferError::policy(
            "json_trailing",
            "trailing bytes after JSON value",
        ));
    }
    Ok(ParsedTokenizerJson {
        root_fields,
        model_fields,
        has_model,
        non_obj_model,
        vocab,
        non_obj_vocab,
        max_vocab_id,
        deferred_vocab_err,
        raw_merges,
        deferred_merges_err,
        non_arr_merges,
    })
}

impl Tokenizer {
    pub fn from_file(path: &Path, bos_id: Option<u32>, eos_ids: Vec<u32>) -> Result<Self> {
        let raw = String::from_utf8(read_regular_nofollow_capped(path, 64 * 1024 * 1024)?)
            .map_err(|_| InferError::new("tokenizer_utf8", "tokenizer.json not UTF-8"))?;
        let parsed = parse_tokenizer_json(&raw)?;
        if !parsed.has_model {
            return Err(InferError::new(
                "tokenizer_missing_model",
                "tokenizer.json missing model",
            ));
        }
        if parsed.non_obj_model {
            return Err(InferError::policy(
                "unsupported_tokenizer_config",
                "tokenizer.json model.vocab must be an object",
            ));
        }
        let model_fields = &parsed.model_fields;
        let root_fields = &parsed.root_fields;

        let mtype = match model_fields.get("type") {
            None => {
                if parsed.raw_merges.is_some() || parsed.non_arr_merges {
                    "BPE"
                } else {
                    "WordLevel"
                }
            }
            Some(v) => v.as_str().ok_or_else(|| {
                InferError::policy(
                    "unsupported_tokenizer_config",
                    "model.type must be a string",
                )
            })?,
        };
        if !matches!(mtype, "BPE" | "WordLevel") {
            return Err(InferError::policy(
                "unsupported_tokenizer_config",
                format!("unsupported tokenizer model.type '{mtype}'"),
            ));
        }
        let is_bpe = mtype == "BPE";

        if is_bpe && parsed.raw_merges.is_none() && !parsed.non_arr_merges {
            return Err(InferError::policy(
                "unsupported_tokenizer_config",
                "BPE model missing merges",
            ));
        }

        let parse_opt_bool = |key: &str| -> Result<bool> {
            match model_fields.get(key) {
                None | Some(JsonValue::Null) => Ok(false),
                Some(JsonValue::Bool(b)) => Ok(*b),
                Some(_) => Err(InferError::policy(
                    "unsupported_tokenizer_config",
                    format!("model.{key} must be boolean or null"),
                )),
            }
        };
        let fuse_unk = parse_opt_bool("fuse_unk")?;
        let ignore_merges = parse_opt_bool("ignore_merges")?;
        let byte_fallback = parse_opt_bool("byte_fallback")?;

        if ignore_merges
            || model_fields
                .get("continuing_subword_prefix")
                .is_some_and(|v| !matches!(v, JsonValue::Null))
            || model_fields
                .get("max_input_chars_per_word")
                .is_some_and(|v| !matches!(v, JsonValue::Null))
            || model_fields
                .get("unk_id")
                .is_some_and(|v| !matches!(v, JsonValue::Null))
            || model_fields
                .get("end_of_word_suffix")
                .is_some_and(|v| !matches!(v, JsonValue::Null) && v.as_str() != Some(""))
            || model_fields
                .get("dropout")
                .is_some_and(|v| !matches!(v, JsonValue::Null))
        {
            return Err(InferError::policy(
                "unsupported_tokenizer_config",
                "unsupported model flag (ignore_merges/continuing_subword_prefix/max_input_chars_per_word/end_of_word_suffix/dropout)",
            ));
        }

        let mut normalizers = Vec::new();
        let mut pre_tokenizers = Vec::new();
        let mut decoders = Vec::new();
        let mut has_decoder = false;

        if let Some(norm) = root_fields.get("normalizer") {
            validate_normalizer(norm, &mut normalizers)?;
        }
        if let Some(pre) = root_fields.get("pre_tokenizer") {
            validate_pre_tokenizer(pre, &mut pre_tokenizers)?;
        }
        if let Some(dec) = root_fields.get("decoder") {
            if !matches!(dec, JsonValue::Null) {
                has_decoder = true;
                validate_decoder(dec, &mut decoders)?;
            }
        }

        if parsed.non_obj_vocab {
            return Err(InferError::policy(
                "unsupported_tokenizer_config",
                "tokenizer.json model.vocab must be an object",
            ));
        }
        let vocab = parsed.vocab.ok_or_else(|| {
            InferError::policy(
                "unsupported_tokenizer_config",
                "tokenizer.json model.vocab must be an object",
            )
        })?;
        if let Some(err) = parsed.deferred_vocab_err {
            return Err(err);
        }
        let mut max_id = parsed.max_vocab_id;

        let mut added_tokens: BTreeMap<String, AddedTokenRule> = BTreeMap::new();
        let mut added_special_ids = HashSet::new();
        if let Some(arr) = root_fields.get("added_tokens").and_then(|v| v.as_arr()) {
            for item in arr {
                if let (Some(content), Some(id)) = (
                    item.get("content").and_then(|v| v.as_str()),
                    item.get("id").and_then(|v| v.as_u64()),
                ) {
                    let id_u = id as usize;
                    if id_u > MAX_VOCAB_ID {
                        return Err(InferError::policy(
                            "tokenizer_vocab_too_large",
                            format!("added_token id {id_u} exceeds MAX_VOCAB_ID ({MAX_VOCAB_ID})"),
                        ));
                    }
                    if id_u > max_id {
                        max_id = id_u;
                    }
                    if !content.is_empty() {
                        if item.get("single_word").and_then(|v| v.as_bool()) == Some(true)
                            || (item.get("normalized").and_then(|v| v.as_bool()) == Some(true)
                                && !normalizers.is_empty())
                        {
                            return Err(InferError::policy(
                                "unsupported_tokenizer_config",
                                format!("unsupported added_token flags on {content:?}"),
                            ));
                        }
                        let lstrip = item
                            .get("lstrip")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false);
                        let rstrip = item
                            .get("rstrip")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false);
                        added_tokens.insert(
                            content.to_string(),
                            AddedTokenRule {
                                content: content.to_string(),
                                id: id as u32,
                                lstrip,
                                rstrip,
                            },
                        );
                        if item.get("special").and_then(|v| v.as_bool()) == Some(true) {
                            added_special_ids.insert(id as u32);
                        }
                    }
                }
            }
        }

        let mut id_to_piece = vec![String::new(); max_id + 1];
        for (piece, &id) in &vocab {
            let slot = &mut id_to_piece[id as usize];
            if slot.is_empty() || piece.as_str() > slot.as_str() {
                *slot = piece.clone();
            }
        }
        for (piece, rule) in &added_tokens {
            if (rule.id as usize) < id_to_piece.len() {
                id_to_piece[rule.id as usize] = piece.clone();
            }
        }

        let mut added_sorted: Vec<AddedTokenRule> = added_tokens.into_values().collect();
        added_sorted.sort_by(|a, b| {
            b.content
                .len()
                .cmp(&a.content.len())
                .then_with(|| a.content.cmp(&b.content))
        });

        let merges = if parsed.non_arr_merges {
            return Err(InferError::policy(
                "unsupported_tokenizer_config",
                "model.merges must be an array",
            ));
        } else if let Some(err) = parsed.deferred_merges_err {
            return Err(err);
        } else if let Some(raw_merges) = parsed.raw_merges {
            let mut m = HashMap::with_capacity(raw_merges.len());
            let mut joined = String::with_capacity(64);
            for (rank, (a, b)) in raw_merges.into_iter().enumerate() {
                joined.clear();
                joined.push_str(&a);
                joined.push_str(&b);
                if !vocab.contains_key(&a)
                    || !vocab.contains_key(&b)
                    || !vocab.contains_key(&joined)
                {
                    return Err(InferError::policy(
                        "unsupported_tokenizer_config",
                        format!("BPE merge ({a:?}, {b:?}) not in model.vocab"),
                    ));
                }
                m.insert((a, b), rank);
            }
            m
        } else {
            HashMap::new()
        };

        let unk_token_str = match model_fields.get("unk_token") {
            None | Some(JsonValue::Null) => None,
            Some(v) => {
                let tok = v.as_str().ok_or_else(|| {
                    InferError::policy(
                        "unsupported_tokenizer_config",
                        "model.unk_token must be a string or null",
                    )
                })?;
                if !vocab.contains_key(tok) {
                    return Err(InferError::policy(
                        "unk_token_out_of_vocabulary",
                        format!("model.unk_token {tok:?} not found in model.vocab"),
                    ));
                }
                Some(tok.to_string())
            }
        };
        let unk_id = unk_token_str.as_ref().and_then(|t| vocab.get(t).copied());
        if !is_bpe && unk_id.is_none() {
            return Err(InferError::policy(
                "wordlevel_missing_unk_token",
                "WordLevel model requires non-null unk_token in model.vocab",
            ));
        }

        Ok(Self {
            vocab,
            id_to_piece,
            merges,
            added_special_ids,
            added_sorted,
            normalizers,
            pre_tokenizers,
            decoders,
            has_decoder,
            is_bpe,
            fuse_unk,
            byte_fallback,
            unk_token_str,
            bos_id,
            eos_ids,
            unk_id,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_piece.len()
    }

    fn encode_segment(&self, seg: &str, is_first_segment: bool, out: &mut Vec<u32>) {
        if seg.is_empty() {
            return;
        }
        let mut normalized = seg.to_string();
        for step in &self.normalizers {
            match step {
                NormalizerStep::Prepend(p) => {
                    if !normalized.is_empty() {
                        normalized = format!("{p}{normalized}");
                    }
                }
                NormalizerStep::Replace { pattern, content } => {
                    normalized = normalized.replace(pattern.as_str(), content.as_str());
                }
                NormalizerStep::Lowercase => {
                    normalized = normalized.to_lowercase();
                }
            }
        }

        let mut chunks = vec![normalized];
        for step in &self.pre_tokenizers {
            let mut next_chunks = Vec::new();
            for (c_idx, chunk) in chunks.into_iter().enumerate() {
                if chunk.is_empty() {
                    continue;
                }
                match step {
                    PreTokenizerStep::Metaspace {
                        replacement,
                        prepend_scheme,
                        split,
                    } => {
                        let mut s = chunk.replace(' ', replacement.as_str());
                        let should_prepend = match prepend_scheme.as_str() {
                            "always" => true,
                            "first" => is_first_segment && c_idx == 0,
                            _ => false,
                        };
                        if should_prepend && !s.starts_with(replacement.as_str()) {
                            s = format!("{replacement}{s}");
                        }
                        if *split {
                            let rep = replacement.as_str();
                            let mut cur = String::new();
                            for ch in s.chars() {
                                if ch.to_string() == rep && !cur.is_empty() {
                                    next_chunks.push(cur);
                                    cur = String::new();
                                }
                                cur.push(ch);
                            }
                            if !cur.is_empty() {
                                next_chunks.push(cur);
                            }
                        } else {
                            next_chunks.push(s);
                        }
                    }
                    PreTokenizerStep::Whitespace => {
                        let mut cur = String::new();
                        let mut cur_is_word: Option<bool> = None;
                        for ch in chunk.chars() {
                            if ch.is_whitespace() {
                                if !cur.is_empty() {
                                    next_chunks.push(std::mem::take(&mut cur));
                                    cur_is_word = None;
                                }
                                continue;
                            }
                            let is_w = ch.is_alphanumeric() || ch == '_';
                            if let Some(prev_w) = cur_is_word {
                                if prev_w == is_w {
                                    cur.push(ch);
                                } else {
                                    next_chunks.push(std::mem::take(&mut cur));
                                    cur.push(ch);
                                    cur_is_word = Some(is_w);
                                }
                            } else {
                                cur.push(ch);
                                cur_is_word = Some(is_w);
                            }
                        }
                        if !cur.is_empty() {
                            next_chunks.push(cur);
                        }
                    }
                    PreTokenizerStep::WhitespaceSplit => {
                        for w in chunk.split_whitespace() {
                            next_chunks.push(w.to_string());
                        }
                    }
                    PreTokenizerStep::Digits { individual_digits } => {
                        if *individual_digits {
                            let mut cur = String::new();
                            for ch in chunk.chars() {
                                if ch.is_numeric() {
                                    if !cur.is_empty() {
                                        next_chunks.push(std::mem::take(&mut cur));
                                    }
                                    next_chunks.push(ch.to_string());
                                } else {
                                    cur.push(ch);
                                }
                            }
                            if !cur.is_empty() {
                                next_chunks.push(cur);
                            }
                        } else {
                            let mut cur = String::new();
                            let mut cur_is_dig: Option<bool> = None;
                            for ch in chunk.chars() {
                                let is_d = ch.is_numeric();
                                if cur_is_dig == Some(is_d) {
                                    cur.push(ch);
                                } else {
                                    if !cur.is_empty() {
                                        next_chunks.push(std::mem::take(&mut cur));
                                    }
                                    cur.push(ch);
                                    cur_is_dig = Some(is_d);
                                }
                            }
                            if !cur.is_empty() {
                                next_chunks.push(cur);
                            }
                        }
                    }
                    PreTokenizerStep::SplitMergedWithPrevious(pat) => {
                        let mut start = 0usize;
                        while let Some(rel) = chunk[start..].find(pat.as_str()) {
                            let end = start + rel + pat.len();
                            next_chunks.push(chunk[start..end].to_string());
                            start = end;
                        }
                        if start < chunk.len() {
                            next_chunks.push(chunk[start..].to_string());
                        }
                    }
                }
            }
            chunks = next_chunks;
        }

        for piece_in in chunks {
            self.encode_bpe_piece(&piece_in, out);
        }
    }

    fn encode_bpe_piece(&self, normalized: &str, out: &mut Vec<u32>) {
        if normalized.is_empty() {
            return;
        }

        if self.is_bpe {
            let mut symbols: Vec<String> = Vec::with_capacity(normalized.len());
            let mut pending_unk: Option<String> = None;
            for ch in normalized.chars() {
                let ch_s = ch.to_string();
                if self.vocab.contains_key(&ch_s) {
                    if let Some(u) = pending_unk.take() {
                        symbols.push(u);
                    }
                    symbols.push(ch_s);
                } else {
                    self.expand_unknown_or_bytes(&ch_s, &mut symbols, &mut pending_unk);
                }
            }
            if let Some(u) = pending_unk {
                symbols.push(u);
            }
            if !self.merges.is_empty() {
                loop {
                    if symbols.len() < 2 {
                        break;
                    }
                    let mut best_rank = usize::MAX;
                    let mut best_idx = None;
                    for i in 0..symbols.len() - 1 {
                        if let Some(&rank) = self
                            .merges
                            .get(&(symbols[i].clone(), symbols[i + 1].clone()))
                        {
                            if rank < best_rank {
                                best_rank = rank;
                                best_idx = Some(i);
                            }
                        }
                    }
                    match best_idx {
                        Some(i) => {
                            let merged = format!("{}{}", symbols[i], symbols[i + 1]);
                            symbols.splice(i..=i + 1, [merged]);
                        }
                        None => break,
                    }
                }
            }
            for sym in symbols {
                if let Some(&id) = self.vocab.get(&sym) {
                    out.push(id);
                } else if let Some(uid) = self.unk_id {
                    out.push(uid);
                }
            }
            return;
        }

        // WordLevel direct whole-piece lookup in model.vocab
        if let Some(&id) = self.vocab.get(normalized) {
            out.push(id);
        } else if let Some(uid) = self.unk_id {
            out.push(uid);
        }
    }

    fn expand_unknown_or_bytes(
        &self,
        s: &str,
        symbols: &mut Vec<String>,
        pending_unk: &mut Option<String>,
    ) {
        if self.byte_fallback {
            let mut byte_toks = Vec::with_capacity(s.len());
            let mut all_present = true;
            for b in s.as_bytes() {
                let byte_tok = format!("<0x{b:02X}>");
                if self.vocab.contains_key(&byte_tok) {
                    byte_toks.push(byte_tok);
                } else {
                    all_present = false;
                    break;
                }
            }
            if all_present && !byte_toks.is_empty() {
                symbols.extend(byte_toks);
                return;
            }
        }
        if let Some(ref u) = self.unk_token_str {
            if let Some(prev) = pending_unk.take() {
                if !self.fuse_unk {
                    symbols.push(prev);
                }
            }
            *pending_unk = Some(u.clone());
        }
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut ids = Vec::new();
        if add_bos {
            if let Some(bos) = self.bos_id {
                ids.push(bos);
            }
        }
        if text.is_empty() {
            return ids;
        }

        let mut pos = 0usize;
        let mut seg_start = 0usize;
        while pos < text.len() {
            let mut hit: Option<(usize, u32, bool, bool)> = None;
            for rule in &self.added_sorted {
                if text[pos..].starts_with(&rule.content) {
                    hit = Some((rule.content.len(), rule.id, rule.lstrip, rule.rstrip));
                    break;
                }
            }
            if let Some((len, tok_id, lstrip, rstrip)) = hit {
                if pos > seg_start {
                    let seg = if lstrip {
                        text[seg_start..pos].trim_end_matches(char::is_whitespace)
                    } else {
                        &text[seg_start..pos]
                    };
                    if !seg.is_empty() {
                        self.encode_segment(seg, seg_start == 0, &mut ids);
                    }
                }
                ids.push(tok_id);
                pos += len;
                if rstrip {
                    while pos < text.len() {
                        if let Some(ch) = text[pos..].chars().next() {
                            if ch.is_whitespace() {
                                pos += ch.len_utf8();
                                continue;
                            }
                        }
                        break;
                    }
                }
                seg_start = pos;
            } else {
                let ch_len = text[pos..]
                    .chars()
                    .next()
                    .map(|c| c.len_utf8())
                    .unwrap_or(1);
                pos += ch_len;
            }
        }
        if pos > seg_start {
            self.encode_segment(&text[seg_start..pos], seg_start == 0, &mut ids);
        }
        ids
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        self.decode_inner(ids, None)
    }

    /// Decodes token IDs while preserving only `added_tokens` special markers listed in
    /// `preserve_markers` (still skipping BOS, EOS, and all other `added_special_ids`).
    pub fn decode_preserving_markers(&self, ids: &[u32], preserve_markers: &[&str]) -> String {
        self.decode_inner(ids, Some(preserve_markers))
    }

    fn decode_inner(&self, ids: &[u32], preserve_markers: Option<&[&str]>) -> String {
        let mut pieces: Vec<(String, bool)> = Vec::new();
        for &id in ids {
            if Some(id) == self.bos_id || self.eos_ids.contains(&id) {
                continue;
            }
            let Some(piece) = self.id_to_piece.get(id as usize) else {
                continue;
            };
            let is_added_special = self.added_special_ids.contains(&id);
            if is_added_special && !preserve_markers.is_some_and(|ms| ms.contains(&piece.as_str()))
            {
                continue;
            }
            pieces.push((piece.clone(), is_added_special));
        }
        if !self.has_decoder {
            let mut joined = String::new();
            let mut prev_special = false;
            for (idx, (piece, is_special)) in pieces.iter().enumerate() {
                if idx > 0 && !prev_special && !*is_special {
                    joined.push(' ');
                }
                joined.push_str(piece);
                prev_special = *is_special;
            }
            return joined;
        }
        let mut pieces: Vec<String> = pieces.into_iter().map(|(p, _)| p).collect();
        if self.decoders.is_empty() {
            return pieces.concat();
        }

        for step in &self.decoders {
            match step {
                DecoderStep::ByteFallback => {
                    let mut next = Vec::with_capacity(pieces.len());
                    let mut byte_buf: Vec<u8> = Vec::new();
                    let flush_run = |buf: &mut Vec<u8>, dst: &mut Vec<String>| {
                        if !buf.is_empty() {
                            let raw = std::mem::take(buf);
                            let n = raw.len();
                            match String::from_utf8(raw) {
                                Ok(s) => dst.push(s),
                                Err(_) => dst.push("\u{FFFD}".repeat(n)),
                            }
                        }
                    };
                    for piece in pieces {
                        if let Some(b) = parse_byte_token(&piece) {
                            byte_buf.push(b);
                        } else {
                            flush_run(&mut byte_buf, &mut next);
                            next.push(piece);
                        }
                    }
                    flush_run(&mut byte_buf, &mut next);
                    pieces = next;
                }
                DecoderStep::Fuse => {
                    pieces = vec![pieces.concat()];
                }
                DecoderStep::Strip {
                    content,
                    start,
                    stop,
                } => {
                    if !content.is_empty() {
                        for piece in &mut pieces {
                            let mut s = piece.as_str();
                            for _ in 0..*start {
                                if let Some(rest) = s.strip_prefix(content.as_str()) {
                                    s = rest;
                                } else {
                                    break;
                                }
                            }
                            for _ in 0..*stop {
                                if let Some(rest) = s.strip_suffix(content.as_str()) {
                                    s = rest;
                                } else {
                                    break;
                                }
                            }
                            *piece = s.to_string();
                        }
                    }
                }
                DecoderStep::Replace { pattern, content } => {
                    for piece in &mut pieces {
                        *piece = piece.replace(pattern.as_str(), content.as_str());
                    }
                }
                DecoderStep::Metaspace {
                    replacement,
                    prepend_scheme,
                } => {
                    for (idx, piece) in pieces.iter_mut().enumerate() {
                        if idx == 0 && (prepend_scheme == "always" || prepend_scheme == "first") {
                            *piece = piece.replace(replacement.as_str(), "");
                        } else {
                            *piece = piece.replace(replacement.as_str(), " ");
                        }
                    }
                }
            }
        }
        pieces.concat()
    }
}

fn parse_byte_token(piece: &str) -> Option<u8> {
    if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
        u8::from_str_radix(&piece[3..5], 16).ok()
    } else {
        None
    }
}

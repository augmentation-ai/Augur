// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use augur_mesh_bus::crypto::ed25519_public_key_from_seed;
use augur_mesh_bus::kv_store::{init_store, load_store_index, put_kv, verify_and_read_kv};
use augur_mesh_bus::peer_log::{
    append_signed_event, load_and_verify_log, register_peer, verify_kv_snapshot_payload,
    EventKind, SignedPeerEvent,
};
use augur_mesh_bus::security::{
    decode_hex, encode_hex, enforce_writable, is_readonly_gate, random_seed_32,
    read_regular_nofollow, strict_json_parse, validate_lower_hex_64, write_atomic_0600_nofollow,
    JsonValue, MAX_BLOB_FILE_BYTES, MAX_JSON_BYTES,
};
use augur_mesh_bus::{MeshBusError, Result};
use std::collections::BTreeMap;
use std::path::Path;
use std::process;

fn print_help() {
    println!(
        "augur-mesh-bus - Pure-Rust KV-prefix store & RFC 8032 Ed25519 peer mesh bus\n\
         Usage:\n\
         \taugur-mesh-bus health [--json]\n\
         \taugur-mesh-bus keygen [--seed-hex <hex>] --out-seed-hex <path> --out-pub-hex <path> [--json]\n\
         \taugur-mesh-bus kv init --store-dir <dir> --max-bytes <n> [--json]\n\
         \taugur-mesh-bus kv put --store-dir <dir> --model-sha256 <hex> --tokens <csv> --in-file <path> [--max-bytes <n>] [--json]\n\
         \taugur-mesh-bus kv get --store-dir <dir> --prefix-sha <hex> --model-sha256 <hex> --tokens <csv> [--out-file <path>] [--json]\n\
         \taugur-mesh-bus kv verify --store-dir <dir> --prefix-sha <hex> --model-sha256 <hex> --tokens <csv> [--json]\n\
         \taugur-mesh-bus kv list --store-dir <dir> [--json]\n\
         \taugur-mesh-bus peer register --bus-dir <dir> --peer-id <id> --pubkey-hex <hex> [--json]\n\
         \taugur-mesh-bus event sign --peer-id <id> --seq <u64> --kind <kind> --seed-hex-file <path> --payload-json <json> [--timestamp-ns <u64>] [--out-file <path>] [--json]\n\
         \taugur-mesh-bus event append --bus-dir <dir> --event-file <path> [--json]\n\
         \taugur-mesh-bus event verify --bus-dir <dir> [--event-file <path>] [--store-dir <dir>] [--json]\n\
         \taugur-mesh-bus event list --bus-dir <dir> [--json]"
    );
}

fn take_opt_val(args: &[String], i: &mut usize, flag: &str) -> Result<String> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| MeshBusError::Usage(format!("{flag} requires a value")))
}

fn parse_tokens_csv(raw: &str) -> Result<Vec<u32>> {
    if raw.trim().is_empty() {
        return Err(MeshBusError::Validation(
            "tokens CSV must not be empty".to_string(),
        ));
    }
    let mut out = Vec::new();
    for part in raw.split(',') {
        let tid: u32 = part
            .trim()
            .parse()
            .map_err(|_| MeshBusError::Validation(format!("invalid u32 token id: {part}")))?;
        out.push(tid);
    }
    Ok(out)
}

fn run_health(args: &[String]) -> Result<()> {
    let mut json_mode = false;
    for a in args {
        match a.as_str() {
            "--json" => json_mode = true,
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            _ => return Err(MeshBusError::Usage(format!("unknown flag: {a}"))),
        }
    }
    if json_mode {
        let mut obj = BTreeMap::new();
        obj.insert("status".to_string(), JsonValue::Str("ok".to_string()));
        obj.insert(
            "readonly_gate".to_string(),
            JsonValue::Bool(is_readonly_gate()),
        );
        obj.insert("external_crates".to_string(), JsonValue::Int(0));
        println!("{}", JsonValue::Object(obj).to_canonical_json());
    } else {
        println!(
            "STATUS=OK readonly_gate={} external_crates=0",
            is_readonly_gate()
        );
    }
    Ok(())
}

fn run_keygen(args: &[String]) -> Result<()> {
    enforce_writable("keygen")?;
    let mut seed_hex_opt: Option<String> = None;
    let mut out_seed: Option<String> = None;
    let mut out_pub: Option<String> = None;
    let mut json_mode = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seed-hex" => seed_hex_opt = Some(take_opt_val(args, &mut i, "--seed-hex")?),
            "--out-seed-hex" => out_seed = Some(take_opt_val(args, &mut i, "--out-seed-hex")?),
            "--out-pub-hex" => out_pub = Some(take_opt_val(args, &mut i, "--out-pub-hex")?),
            "--json" => json_mode = true,
            other => return Err(MeshBusError::Usage(format!("unknown arg: {other}"))),
        }
        i += 1;
    }
    let out_seed_p =
        out_seed.ok_or_else(|| MeshBusError::Usage("--out-seed-hex required".to_string()))?;
    let out_pub_p =
        out_pub.ok_or_else(|| MeshBusError::Usage("--out-pub-hex required".to_string()))?;
    let seed = if let Some(sh) = seed_hex_opt {
        validate_lower_hex_64(&sh, "seed-hex")?
    } else {
        random_seed_32()?
    };
    let pub_raw = ed25519_public_key_from_seed(&seed);
    let seed_hex = encode_hex(&seed);
    let pub_hex = encode_hex(&pub_raw);
    write_atomic_0600_nofollow(Path::new(&out_seed_p), format!("{seed_hex}\n").as_bytes())?;
    write_atomic_0600_nofollow(Path::new(&out_pub_p), format!("{pub_hex}\n").as_bytes())?;
    if json_mode {
        let mut obj = BTreeMap::new();
        obj.insert("pubkey_hex".to_string(), JsonValue::Str(pub_hex));
        obj.insert("seed_path".to_string(), JsonValue::Str(out_seed_p));
        obj.insert("pub_path".to_string(), JsonValue::Str(out_pub_p));
        println!("{}", JsonValue::Object(obj).to_canonical_json());
    } else {
        println!("PUBKEY_HEX={pub_hex}");
    }
    Ok(())
}

fn run_kv(args: &[String]) -> Result<()> {
    let sub = args
        .first()
        .map(String::as_str)
        .ok_or_else(|| MeshBusError::Usage("kv subcommand required".to_string()))?;
    let rest = &args[1..];
    match sub {
        "init" => {
            enforce_writable("kv init")?;
            let mut store_dir = None;
            let mut max_bytes: Option<u64> = None;
            let mut json_mode = false;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--store-dir" => {
                        store_dir = Some(take_opt_val(rest, &mut i, "--store-dir")?)
                    }
                    "--max-bytes" => {
                        let v = take_opt_val(rest, &mut i, "--max-bytes")?;
                        max_bytes = Some(v.parse::<u64>().map_err(|_| {
                            MeshBusError::Usage("invalid u64 for --max-bytes".to_string())
                        })?);
                    }
                    "--json" => json_mode = true,
                    other => return Err(MeshBusError::Usage(format!("unknown arg: {other}"))),
                }
                i += 1;
            }
            let dir =
                store_dir.ok_or_else(|| MeshBusError::Usage("--store-dir required".to_string()))?;
            let mb =
                max_bytes.ok_or_else(|| MeshBusError::Usage("--max-bytes required".to_string()))?;
            let idx = init_store(Path::new(&dir), mb)?;
            if json_mode {
                let mut obj = BTreeMap::new();
                obj.insert("max_bytes".to_string(), JsonValue::Int(idx.max_bytes as i64));
                obj.insert(
                    "total_bytes".to_string(),
                    JsonValue::Int(idx.total_bytes() as i64),
                );
                println!("{}", JsonValue::Object(obj).to_canonical_json());
            } else {
                println!(
                    "KV_INIT_OK max_bytes={} total_bytes={}",
                    idx.max_bytes,
                    idx.total_bytes()
                );
            }
            Ok(())
        }
        "put" => {
            enforce_writable("kv put")?;
            let mut store_dir = None;
            let mut model_sha = None;
            let mut tokens_csv = None;
            let mut in_file = None;
            let mut max_bytes: Option<u64> = None;
            let mut json_mode = false;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--store-dir" => {
                        store_dir = Some(take_opt_val(rest, &mut i, "--store-dir")?)
                    }
                    "--model-sha256" => {
                        model_sha = Some(take_opt_val(rest, &mut i, "--model-sha256")?)
                    }
                    "--tokens" => tokens_csv = Some(take_opt_val(rest, &mut i, "--tokens")?),
                    "--in-file" => in_file = Some(take_opt_val(rest, &mut i, "--in-file")?),
                    "--max-bytes" => {
                        let v = take_opt_val(rest, &mut i, "--max-bytes")?;
                        max_bytes = Some(v.parse::<u64>().map_err(|_| {
                            MeshBusError::Usage("invalid u64 for --max-bytes".to_string())
                        })?);
                    }
                    "--json" => json_mode = true,
                    other => return Err(MeshBusError::Usage(format!("unknown arg: {other}"))),
                }
                i += 1;
            }
            let dir =
                store_dir.ok_or_else(|| MeshBusError::Usage("--store-dir required".to_string()))?;
            let msha = model_sha
                .ok_or_else(|| MeshBusError::Usage("--model-sha256 required".to_string()))?;
            let tcsv =
                tokens_csv.ok_or_else(|| MeshBusError::Usage("--tokens required".to_string()))?;
            let inf =
                in_file.ok_or_else(|| MeshBusError::Usage("--in-file required".to_string()))?;
            let tokens = parse_tokens_csv(&tcsv)?;
            let payload = read_regular_nofollow(Path::new(&inf), MAX_BLOB_FILE_BYTES)?;
            let rec = put_kv(Path::new(&dir), max_bytes, &msha, &tokens, &payload)?;
            if json_mode {
                let mut obj = BTreeMap::new();
                obj.insert("prefix_sha".to_string(), JsonValue::Str(rec.prefix_sha));
                obj.insert("model_sha256".to_string(), JsonValue::Str(rec.model_sha256));
                obj.insert(
                    "payload_sha256".to_string(),
                    JsonValue::Str(rec.payload_sha256),
                );
                obj.insert("blob_bytes".to_string(), JsonValue::Int(rec.blob_bytes as i64));
                obj.insert(
                    "total_bytes_used".to_string(),
                    JsonValue::Int(rec.total_bytes_used as i64),
                );
                obj.insert("max_bytes".to_string(), JsonValue::Int(rec.max_bytes as i64));
                obj.insert(
                    "evicted_prefixes".to_string(),
                    JsonValue::Array(
                        rec.evicted_prefixes
                            .into_iter()
                            .map(JsonValue::Str)
                            .collect(),
                    ),
                );
                println!("{}", JsonValue::Object(obj).to_canonical_json());
            } else {
                println!(
                    "KV_PUT_OK prefix_sha={} blob_bytes={} used={}/{} evicted={}",
                    rec.prefix_sha,
                    rec.blob_bytes,
                    rec.total_bytes_used,
                    rec.max_bytes,
                    rec.evicted_prefixes.len()
                );
            }
            Ok(())
        }
        "get" | "verify" => {
            let is_get = sub == "get";
            let mut store_dir = None;
            let mut prefix_sha = None;
            let mut model_sha = None;
            let mut tokens_csv = None;
            let mut out_file = None;
            let mut json_mode = false;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--store-dir" => {
                        store_dir = Some(take_opt_val(rest, &mut i, "--store-dir")?)
                    }
                    "--prefix-sha" => {
                        prefix_sha = Some(take_opt_val(rest, &mut i, "--prefix-sha")?)
                    }
                    "--model-sha256" => {
                        model_sha = Some(take_opt_val(rest, &mut i, "--model-sha256")?)
                    }
                    "--tokens" => tokens_csv = Some(take_opt_val(rest, &mut i, "--tokens")?),
                    "--out-file" if is_get => {
                        out_file = Some(take_opt_val(rest, &mut i, "--out-file")?)
                    }
                    "--json" => json_mode = true,
                    other => return Err(MeshBusError::Usage(format!("unknown arg: {other}"))),
                }
                i += 1;
            }
            if out_file.is_some() {
                enforce_writable("kv get --out-file")?;
            }
            let dir =
                store_dir.ok_or_else(|| MeshBusError::Usage("--store-dir required".to_string()))?;
            let psha = prefix_sha
                .ok_or_else(|| MeshBusError::Usage("--prefix-sha required".to_string()))?;
            let msha = model_sha
                .ok_or_else(|| MeshBusError::Usage("--model-sha256 required".to_string()))?;
            let tcsv =
                tokens_csv.ok_or_else(|| MeshBusError::Usage("--tokens required".to_string()))?;
            let tokens = parse_tokens_csv(&tcsv)?;
            let touch_lru = is_get && out_file.is_some();
            let blob = verify_and_read_kv(Path::new(&dir), &psha, &msha, &tokens, touch_lru)?;
            if let Some(outp) = &out_file {
                write_atomic_0600_nofollow(Path::new(outp), &blob.payload)?;
            }
            if json_mode {
                let mut obj = BTreeMap::new();
                obj.insert("prefix_sha".to_string(), JsonValue::Str(blob.prefix_sha));
                obj.insert("model_sha256".to_string(), JsonValue::Str(blob.model_sha256));
                obj.insert(
                    "payload_sha256".to_string(),
                    JsonValue::Str(blob.payload_sha256),
                );
                obj.insert(
                    "payload_bytes".to_string(),
                    JsonValue::Int(blob.payload.len() as i64),
                );
                obj.insert(
                    "blob_bytes".to_string(),
                    JsonValue::Int(blob.blob_bytes as i64),
                );
                println!("{}", JsonValue::Object(obj).to_canonical_json());
            } else {
                println!(
                    "KV_OK prefix_sha={} payload_bytes={} payload_sha256={}",
                    blob.prefix_sha,
                    blob.payload.len(),
                    blob.payload_sha256
                );
            }
            Ok(())
        }
        "list" => {
            let mut store_dir = None;
            let mut json_mode = false;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--store-dir" => {
                        store_dir = Some(take_opt_val(rest, &mut i, "--store-dir")?)
                    }
                    "--json" => json_mode = true,
                    other => return Err(MeshBusError::Usage(format!("unknown arg: {other}"))),
                }
                i += 1;
            }
            let dir =
                store_dir.ok_or_else(|| MeshBusError::Usage("--store-dir required".to_string()))?;
            let idx = load_store_index(Path::new(&dir))?;
            if json_mode {
                let mut obj = BTreeMap::new();
                obj.insert("max_bytes".to_string(), JsonValue::Int(idx.max_bytes as i64));
                obj.insert(
                    "total_bytes".to_string(),
                    JsonValue::Int(idx.total_bytes() as i64),
                );
                obj.insert(
                    "entries".to_string(),
                    JsonValue::Array(idx.entries.keys().cloned().map(JsonValue::Str).collect()),
                );
                println!("{}", JsonValue::Object(obj).to_canonical_json());
            } else {
                println!(
                    "KV_LIST entries={} used={}/{}",
                    idx.entries.len(),
                    idx.total_bytes(),
                    idx.max_bytes
                );
            }
            Ok(())
        }
        other => Err(MeshBusError::Usage(format!("unknown kv subcommand: {other}"))),
    }
}

fn run_peer(args: &[String]) -> Result<()> {
    let sub = args
        .first()
        .map(String::as_str)
        .ok_or_else(|| MeshBusError::Usage("peer subcommand required".to_string()))?;
    let rest = &args[1..];
    match sub {
        "register" => {
            enforce_writable("peer register")?;
            let mut bus_dir = None;
            let mut peer_id = None;
            let mut pubkey_hex = None;
            let mut json_mode = false;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--bus-dir" => bus_dir = Some(take_opt_val(rest, &mut i, "--bus-dir")?),
                    "--peer-id" => peer_id = Some(take_opt_val(rest, &mut i, "--peer-id")?),
                    "--pubkey-hex" => {
                        pubkey_hex = Some(take_opt_val(rest, &mut i, "--pubkey-hex")?)
                    }
                    "--json" => json_mode = true,
                    other => return Err(MeshBusError::Usage(format!("unknown arg: {other}"))),
                }
                i += 1;
            }
            let dir =
                bus_dir.ok_or_else(|| MeshBusError::Usage("--bus-dir required".to_string()))?;
            let pid =
                peer_id.ok_or_else(|| MeshBusError::Usage("--peer-id required".to_string()))?;
            let pk = pubkey_hex
                .ok_or_else(|| MeshBusError::Usage("--pubkey-hex required".to_string()))?;
            let canon = register_peer(Path::new(&dir), &pid, &pk)?;
            if json_mode {
                let mut obj = BTreeMap::new();
                obj.insert("peer_id".to_string(), JsonValue::Str(pid));
                obj.insert("pubkey_hex".to_string(), JsonValue::Str(canon));
                println!("{}", JsonValue::Object(obj).to_canonical_json());
            } else {
                println!("PEER_REGISTERED peer_id={pid} pubkey_hex={canon}");
            }
            Ok(())
        }
        other => Err(MeshBusError::Usage(format!(
            "unknown peer subcommand: {other}"
        ))),
    }
}

fn run_event(args: &[String]) -> Result<()> {
    let sub = args
        .first()
        .map(String::as_str)
        .ok_or_else(|| MeshBusError::Usage("event subcommand required".to_string()))?;
    let rest = &args[1..];
    match sub {
        "sign" => {
            let mut peer_id = None;
            let mut seq: Option<u64> = None;
            let mut kind_str = None;
            let mut seed_hex_file = None;
            let mut payload_json = None;
            let mut timestamp_ns = augur_mesh_bus::peer_log::unix_time_ns()?;
            let mut out_file = None;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--peer-id" => peer_id = Some(take_opt_val(rest, &mut i, "--peer-id")?),
                    "--seq" => {
                        let v = take_opt_val(rest, &mut i, "--seq")?;
                        seq = Some(
                            v.parse::<u64>()
                                .map_err(|_| MeshBusError::Usage("invalid --seq".to_string()))?,
                        );
                    }
                    "--kind" => kind_str = Some(take_opt_val(rest, &mut i, "--kind")?),
                    "--seed-hex-file" => {
                        seed_hex_file = Some(take_opt_val(rest, &mut i, "--seed-hex-file")?)
                    }
                    "--payload-json" => {
                        payload_json = Some(take_opt_val(rest, &mut i, "--payload-json")?)
                    }
                    "--timestamp-ns" => {
                        let v = take_opt_val(rest, &mut i, "--timestamp-ns")?;
                        timestamp_ns = v.parse::<u64>().map_err(|_| {
                            MeshBusError::Usage("invalid --timestamp-ns".to_string())
                        })?;
                    }
                    "--out-file" => out_file = Some(take_opt_val(rest, &mut i, "--out-file")?),
                    "--json" => {}
                    other => return Err(MeshBusError::Usage(format!("unknown arg: {other}"))),
                }
                i += 1;
            }
            if out_file.is_some() {
                enforce_writable("event sign --out-file")?;
            }
            let pid =
                peer_id.ok_or_else(|| MeshBusError::Usage("--peer-id required".to_string()))?;
            let sq = seq.ok_or_else(|| MeshBusError::Usage("--seq required".to_string()))?;
            let kstr = kind_str.ok_or_else(|| MeshBusError::Usage("--kind required".to_string()))?;
            let sfile = seed_hex_file
                .ok_or_else(|| MeshBusError::Usage("--seed-hex-file required".to_string()))?;
            let pjson = payload_json
                .ok_or_else(|| MeshBusError::Usage("--payload-json required".to_string()))?;
            let kind = EventKind::parse(&kstr)?;
            let seed_raw = read_regular_nofollow(Path::new(&sfile), 1024)?;
            let seed_txt = std::str::from_utf8(&seed_raw)
                .map_err(|_| MeshBusError::Validation("seed file not UTF-8".to_string()))?
                .trim();
            let seed_vec = decode_hex(seed_txt)?;
            if seed_vec.len() != 32 {
                return Err(MeshBusError::Validation(
                    "seed hex must decode to 32 bytes".to_string(),
                ));
            }
            let mut seed = [0u8; 32];
            seed.copy_from_slice(&seed_vec);
            let pval = strict_json_parse(&pjson)?;
            let pobj = pval
                .as_object()
                .ok_or_else(|| {
                    MeshBusError::Validation("--payload-json must be a JSON object".to_string())
                })?
                .clone();
            let ev = SignedPeerEvent::sign_new(&seed, &pid, sq, kind, timestamp_ns, pobj)?;
            let out_txt = format!("{}\n", ev.to_json().to_canonical_json());
            if let Some(op) = out_file {
                write_atomic_0600_nofollow(Path::new(&op), out_txt.as_bytes())?;
            }
            print!("{out_txt}");
            Ok(())
        }
        "append" => {
            enforce_writable("event append")?;
            let mut bus_dir = None;
            let mut event_file = None;
            let mut json_mode = false;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--bus-dir" => bus_dir = Some(take_opt_val(rest, &mut i, "--bus-dir")?),
                    "--event-file" => {
                        event_file = Some(take_opt_val(rest, &mut i, "--event-file")?)
                    }
                    "--json" => json_mode = true,
                    other => return Err(MeshBusError::Usage(format!("unknown arg: {other}"))),
                }
                i += 1;
            }
            let dir =
                bus_dir.ok_or_else(|| MeshBusError::Usage("--bus-dir required".to_string()))?;
            let efile = event_file
                .ok_or_else(|| MeshBusError::Usage("--event-file required".to_string()))?;
            let raw = read_regular_nofollow(Path::new(&efile), MAX_JSON_BYTES)?;
            let txt = std::str::from_utf8(&raw)
                .map_err(|_| MeshBusError::Validation("event file not UTF-8".to_string()))?;
            let ev = SignedPeerEvent::from_json(&strict_json_parse(txt)?)?;
            let entry = append_signed_event(Path::new(&dir), &ev)?;
            if json_mode {
                println!("{}", entry.to_json().to_canonical_json());
            } else {
                println!(
                    "EVENT_APPEND_OK log_seq={} peer_id={} seq={} entry_sha256={}",
                    entry.log_seq, entry.event.peer_id, entry.event.seq, entry.entry_sha256
                );
            }
            Ok(())
        }
        "verify" => {
            let mut bus_dir = None;
            let mut event_file = None;
            let mut store_dir = None;
            let mut json_mode = false;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--bus-dir" => bus_dir = Some(take_opt_val(rest, &mut i, "--bus-dir")?),
                    "--event-file" => {
                        event_file = Some(take_opt_val(rest, &mut i, "--event-file")?)
                    }
                    "--store-dir" => {
                        store_dir = Some(take_opt_val(rest, &mut i, "--store-dir")?)
                    }
                    "--json" => json_mode = true,
                    other => return Err(MeshBusError::Usage(format!("unknown arg: {other}"))),
                }
                i += 1;
            }
            let dir =
                bus_dir.ok_or_else(|| MeshBusError::Usage("--bus-dir required".to_string()))?;
            let (peers, entries, state) = load_and_verify_log(Path::new(&dir))?;
            if let Some(efile) = event_file {
                let raw = read_regular_nofollow(Path::new(&efile), MAX_JSON_BYTES)?;
                let txt = std::str::from_utf8(&raw)
                    .map_err(|_| MeshBusError::Validation("event file not UTF-8".to_string()))?;
                let ev = SignedPeerEvent::from_json(&strict_json_parse(txt)?)?;
                ev.verify_against_peers(&peers)?;
                if let Some(sdir) = store_dir {
                    verify_kv_snapshot_payload(Path::new(&sdir), &ev)?;
                }
                if json_mode {
                    println!("{}", ev.to_json().to_canonical_json());
                } else {
                    println!("EVENT_VERIFY_OK peer_id={} seq={}", ev.peer_id, ev.seq);
                }
            } else {
                if let Some(sdir) = store_dir {
                    for ent in &entries {
                        if ent.event.kind == EventKind::KvSnapshot {
                            verify_kv_snapshot_payload(Path::new(&sdir), &ent.event)?;
                        }
                    }
                }
                if json_mode {
                    println!("{}", state.to_json().to_canonical_json());
                } else {
                    println!(
                        "LOG_VERIFY_OK entries={} head={}",
                        state.entry_count, state.head_entry_sha256
                    );
                }
            }
            Ok(())
        }
        "list" => {
            let mut bus_dir = None;
            let mut json_mode = false;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--bus-dir" => bus_dir = Some(take_opt_val(rest, &mut i, "--bus-dir")?),
                    "--json" => json_mode = true,
                    other => return Err(MeshBusError::Usage(format!("unknown arg: {other}"))),
                }
                i += 1;
            }
            let dir =
                bus_dir.ok_or_else(|| MeshBusError::Usage("--bus-dir required".to_string()))?;
            let (_, entries, state) = load_and_verify_log(Path::new(&dir))?;
            if json_mode {
                let mut obj = BTreeMap::new();
                obj.insert(
                    "entry_count".to_string(),
                    JsonValue::Int(state.entry_count as i64),
                );
                obj.insert(
                    "entries".to_string(),
                    JsonValue::Array(entries.iter().map(LogEntryView::to_json).collect()),
                );
                println!("{}", JsonValue::Object(obj).to_canonical_json());
            } else {
                println!("LOG_LIST entries={}", entries.len());
            }
            Ok(())
        }
        other => Err(MeshBusError::Usage(format!(
            "unknown event subcommand: {other}"
        ))),
    }
}

struct LogEntryView;
impl LogEntryView {
    fn to_json(e: &augur_mesh_bus::peer_log::LogEntry) -> JsonValue {
        e.to_json()
    }
}

fn dispatch() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_help();
        return Ok(());
    };
    let rest = &args[1..];
    match cmd {
        "-h" | "--help" | "help" => {
            print_help();
            Ok(())
        }
        "health" => run_health(rest),
        "keygen" => run_keygen(rest),
        "kv" => run_kv(rest),
        "peer" => run_peer(rest),
        "event" => run_event(rest),
        other => Err(MeshBusError::Usage(format!("unknown command: {other}"))),
    }
}

fn main() {
    if let Err(err) = dispatch() {
        eprintln!("ERR: {err}");
        process::exit(err.exit_code());
    }
}

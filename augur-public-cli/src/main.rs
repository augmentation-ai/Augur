// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.
// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use augur_public_cli::eula::{format_version_banner, APACHE_LICENSE_TEXT};
use augur_public_cli::pack::{infer_pack, load_pubkey_file, verify_and_load_pack};
use augur_public_cli::security::{strict_json_parse, write_output_nofollow, JsonValue};
use augur_public_cli::PublicRuntimeError;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;

fn print_help() {
    println!(
        "{}\n\nUSAGE:\n  augur-public-cli --version | version\n  augur-public-cli --license | license\n  augur-public-cli --verify-pack <pack_dir> (--pubkey-hex <hex> | --pubkey-file <path>) [--out <path>]\n  augur-public-cli --inspect-pack <pack_dir> (--pubkey-hex <hex> | --pubkey-file <path>)\n  augur-public-cli --infer <pack_dir> --input <comma_floats> (--pubkey-hex <hex> | --pubkey-file <path>) [--layer <n>] [--matrix <name>] [--out <path>]",
        format_version_banner()
    );
}

fn parse_input_vec(raw: &str) -> Result<Vec<f64>, PublicRuntimeError> {
    let trimmed = raw.trim();
    if trimmed.starts_with('[') {
        let parsed = strict_json_parse(trimmed)?;
        let arr = parsed
            .as_array()
            .ok_or_else(|| PublicRuntimeError::Usage("--input JSON must be array".to_string()))?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            let num = v
                .as_f64()
                .ok_or_else(|| PublicRuntimeError::Usage("--input array elements must be numbers".to_string()))?;
            out.push(num);
        }
        return Ok(out);
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let val: f64 = p
            .parse()
            .map_err(|_| PublicRuntimeError::Usage(format!("invalid float '{p}' in --input")))?;
        if !val.is_finite() {
            return Err(PublicRuntimeError::Usage(
                "non-finite number in --input".to_string(),
            ));
        }
        out.push(val);
    }
    if out.is_empty() {
        return Err(PublicRuntimeError::Usage("--input cannot be empty".to_string()));
    }
    Ok(out)
}

fn summary_to_json(
    schema: &str,
    pack_id: &str,
    version: &str,
    digest_sha256: &str,
    slice_count: usize,
    layers: &[usize],
) -> String {
    let mut m = BTreeMap::new();
    m.insert("status".to_string(), JsonValue::Str("VERIFIED".to_string()));
    m.insert("schema".to_string(), JsonValue::Str(schema.to_string()));
    m.insert("pack_id".to_string(), JsonValue::Str(pack_id.to_string()));
    m.insert("version".to_string(), JsonValue::Str(version.to_string()));
    m.insert(
        "digest_sha256".to_string(),
        JsonValue::Str(digest_sha256.to_string()),
    );
    m.insert("slice_count".to_string(), JsonValue::Int(slice_count as i64));
    m.insert(
        "layers".to_string(),
        JsonValue::Array(layers.iter().map(|&l| JsonValue::Int(l as i64)).collect()),
    );
    m.insert("signature_verified".to_string(), JsonValue::Bool(true));
    JsonValue::Object(m).to_canonical_json()
}

fn run(args: &[String]) -> Result<(), PublicRuntimeError> {
    if args.is_empty() {
        print_help();
        return Ok(());
    }
    match args[0].as_str() {
        "--help" | "-h" | "help" => {
            print_help();
            Ok(())
        }
        "--version" | "-V" | "version" => {
            println!("{}", format_version_banner());
            Ok(())
        }
        "--license" | "license" => {
            print!("{APACHE_LICENSE_TEXT}");
            Ok(())
        }
        "--verify-pack" | "verify-pack" | "--inspect-pack" | "inspect" | "--infer" | "infer" => {
            let cmd = args[0].as_str();
            let mut pack_dir: Option<PathBuf> = None;
            let mut pubkey_hex: Option<String> = None;
            let mut pubkey_file: Option<PathBuf> = None;
            let mut input_raw: Option<String> = None;
            let mut layer_idx: Option<usize> = None;
            let mut matrix_name: Option<String> = None;
            let mut out_path: Option<PathBuf> = None;

            let mut idx = 1usize;
            while idx < args.len() {
                match args[idx].as_str() {
                    "--pack" => {
                        idx += 1;
                        let val = args.get(idx).ok_or_else(|| {
                            PublicRuntimeError::Usage("--pack requires path".to_string())
                        })?;
                        pack_dir = Some(PathBuf::from(val));
                    }
                    "--pubkey-hex" => {
                        idx += 1;
                        let val = args.get(idx).ok_or_else(|| {
                            PublicRuntimeError::Usage("--pubkey-hex requires value".to_string())
                        })?;
                        pubkey_hex = Some(val.clone());
                    }
                    "--pubkey-file" => {
                        idx += 1;
                        let val = args.get(idx).ok_or_else(|| {
                            PublicRuntimeError::Usage("--pubkey-file requires path".to_string())
                        })?;
                        pubkey_file = Some(PathBuf::from(val));
                    }
                    "--input" => {
                        idx += 1;
                        let val = args.get(idx).ok_or_else(|| {
                            PublicRuntimeError::Usage("--input requires vector".to_string())
                        })?;
                        input_raw = Some(val.clone());
                    }
                    "--layer" => {
                        idx += 1;
                        let val = args.get(idx).ok_or_else(|| {
                            PublicRuntimeError::Usage("--layer requires integer".to_string())
                        })?;
                        layer_idx = Some(val.parse::<usize>().map_err(|_| {
                            PublicRuntimeError::Usage("invalid integer for --layer".to_string())
                        })?);
                    }
                    "--matrix" => {
                        idx += 1;
                        let val = args.get(idx).ok_or_else(|| {
                            PublicRuntimeError::Usage("--matrix requires name".to_string())
                        })?;
                        matrix_name = Some(val.clone());
                    }
                    "--out" => {
                        idx += 1;
                        let val = args.get(idx).ok_or_else(|| {
                            PublicRuntimeError::Usage("--out requires path".to_string())
                        })?;
                        out_path = Some(PathBuf::from(val));
                    }
                    pos if !pos.starts_with('-') && pack_dir.is_none() => {
                        pack_dir = Some(PathBuf::from(pos));
                    }
                    other => {
                        return Err(PublicRuntimeError::Usage(format!(
                            "unexpected argument: {other}"
                        )));
                    }
                }
                idx += 1;
            }

            let dir = pack_dir.ok_or_else(|| {
                PublicRuntimeError::Usage("missing pack directory argument".to_string())
            })?;
            if pubkey_hex.is_some() && pubkey_file.is_some() {
                return Err(PublicRuntimeError::Usage(
                    "specify either --pubkey-hex or --pubkey-file, not both".to_string(),
                ));
            }
            let effective_pubkey = match pubkey_file {
                Some(path) => Some(load_pubkey_file(&path)?),
                None => pubkey_hex,
            };
            let loaded = verify_and_load_pack(&dir, effective_pubkey.as_deref())?;

            let payload = if cmd == "--infer" || cmd == "infer" {
                let raw = input_raw.ok_or_else(|| {
                    PublicRuntimeError::Usage("--infer requires --input".to_string())
                })?;
                let vec_in = parse_input_vec(&raw)?;
                let output = infer_pack(&loaded, &vec_in, layer_idx, matrix_name.as_deref())?;
                let mut m = BTreeMap::new();
                m.insert("status".to_string(), JsonValue::Str("OK".to_string()));
                m.insert(
                    "pack_id".to_string(),
                    JsonValue::Str(loaded.summary.pack_id.clone()),
                );
                m.insert("signature_verified".to_string(), JsonValue::Bool(true));
                m.insert(
                    "output".to_string(),
                    JsonValue::Array(output.into_iter().map(JsonValue::Float).collect()),
                );
                JsonValue::Object(m).to_canonical_json()
            } else {
                summary_to_json(
                    &loaded.summary.schema,
                    &loaded.summary.pack_id,
                    &loaded.summary.version,
                    &loaded.summary.digest_sha256,
                    loaded.summary.slice_count,
                    &loaded.summary.layers,
                )
            };

            if let Some(target) = out_path {
                write_output_nofollow(&target, payload.as_bytes())?;
            }
            println!("{payload}");
            Ok(())
        }
        unknown => Err(PublicRuntimeError::Usage(format!(
            "unknown command: {unknown}"
        ))),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::from(err.exit_code() as u8)
        }
    }
}

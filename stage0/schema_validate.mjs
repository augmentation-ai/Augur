#!/usr/bin/env node
/**
 * Strict Draft 2020-12 Ajv2020 validator & Stage 0 schema/P3 probe suite.
 * Compiles all 6 spec/schemas/*.schema.json with { strict: true, allErrors: true }.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, "..");
const SCHEMA_DIR = path.join(REPO, "spec", "schemas");

function resolveAjv2020Path() {
  if (process.env.AUGUR_AJV2020_PATH) {
    return process.env.AUGUR_AJV2020_PATH;
  }
  try {
    return require.resolve("ajv/dist/2020", { paths: [HERE, REPO, process.cwd()] });
  } catch {
    // Fallback to ancestor/home/npx/pnpm module caches without hardcoding any tool-specific path
  }
  const roots = new Set();
  const seeds = [os.homedir(), REPO, process.cwd()];
  for (const seed of seeds) {
    if (!seed) continue;
    let cur = path.resolve(seed);
    while (true) {
      roots.add(cur);
      const parent = path.dirname(cur);
      if (parent === cur) break;
      cur = parent;
    }
  }
  const searchDirs = [];
  for (const r of roots) {
    searchDirs.push(path.join(r, "node_modules"));
    searchDirs.push(path.join(r, ".npm", "_npx"));
    searchDirs.push(path.join(r, ".local", "share", "pnpm", "store"));
  }
  searchDirs.push("/usr/local/lib/node_modules", "/usr/lib/node_modules");

  for (const base of searchDirs) {
    if (!fs.existsSync(base)) continue;
    const direct = path.join(base, "ajv", "dist", "2020.js");
    if (fs.existsSync(direct)) return direct;
    let entries = [];
    try {
      entries = fs.readdirSync(base, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const ent of entries) {
      if (!ent.isDirectory()) continue;
      const cand = path.join(base, ent.name, "node_modules", "ajv", "dist", "2020.js");
      if (fs.existsSync(cand)) return cand;
    }
  }
  throw new Error("Could not locate ajv/dist/2020.js; set AUGUR_AJV2020_PATH or install ajv");
}

const Ajv2020 = require(resolveAjv2020Path()).default;

function loadValidators() {
  const ajv = new Ajv2020({ strict: true, allErrors: true });
  const validators = {};
  for (const name of fs.readdirSync(SCHEMA_DIR).sort()) {
    if (!name.endsWith(".schema.json")) continue;
    const schema = JSON.parse(fs.readFileSync(path.join(SCHEMA_DIR, name), "utf8"));
    validators[name] = ajv.compile(schema);
  }
  return validators;
}

export function validateAgainstSchema(validators, schemaName, payload) {
  const fn = validators[schemaName];
  if (!fn) throw new Error(`Unknown schema: ${schemaName}`);
  const ok = Boolean(fn(payload));
  return { ok, errors: fn.errors ?? [] };
}

const CORE_STAGE0_SCHEMAS = [
  "affective-endocrine.schema.json",
  "cognitive-tick.schema.json",
  "falsification-receipt.schema.json",
  "liquid-block.schema.json",
  "minds-eye-state.schema.json",
  "soul-export.schema.json",
];

function runCli() {
  const validators = loadValidators();
  const schemaNames = Object.keys(validators);
  const missingCore = CORE_STAGE0_SCHEMAS.filter((name) => !schemaNames.includes(name));
  if (missingCore.length > 0 || schemaNames.length < CORE_STAGE0_SCHEMAS.length) {
    throw new Error(`Missing required Stage 0 schemas: ${missingCore.join(", ")}`);
  }
  const args = process.argv.slice(2);
  if (args.length === 2 && args[0] === "--validate-receipt") {
    const receipt = JSON.parse(fs.readFileSync(args[1], "utf8"));
    const res = validateAgainstSchema(validators, "falsification-receipt.schema.json", receipt);
    if (!res.ok) {
      console.error("SCHEMA_INVALID:", JSON.stringify(res.errors));
      process.exit(1);
    }
    console.log(`SCHEMA_VALID receipt=${path.basename(args[1])} stage=${receipt.stage} overall_pass=${receipt.overall_pass}`);
    return;
  }
  if (args.length === 2) {
    const [schemaName, filePath] = args;
    const payload = JSON.parse(fs.readFileSync(filePath, "utf8"));
    const res = validateAgainstSchema(validators, schemaName, payload);
    if (!res.ok) {
      console.error("SCHEMA_INVALID:", JSON.stringify(res.errors));
      process.exit(1);
    }
    console.log(`SCHEMA_VALID schema=${schemaName} file=${path.basename(filePath)}`);
    return;
  }

  // Self-test mode: verify P3-r2-1, P3-r2-2, and all 6 schemas compile strictly
  const sha = "a".repeat(64);
  const sig = "b".repeat(128);
  const probes = [
    {
      name: "P3_r2_1_teacher_unpromoted_next_turn_active_rejected",
      schema: "liquid-block.schema.json",
      expect: false,
      payload: {
        schema_version: "augur.liquid-block/1",
        block_id: "blk_teacher_1",
        block_sha256: sha,
        parent_block_sha256: null,
        representation: "factored_lora",
        trust_tier: "tier_1_teacher",
        provenance: { origin_kind: "teacher", source_ref: "ds-r1", quarantined: false, verified_by: ["verifier"] },
        surprise_rho: 0.4,
        promoted: false,
        next_turn_active: true,
        payload: { rank: 4, target_layers: ["attn"], byte_size: 1024, bit_width: "fp16" },
        ed25519_sig_hex: sig,
      },
    },
    {
      name: "P3_r2_1_teacher_promoted_next_turn_active_accepted",
      schema: "liquid-block.schema.json",
      expect: true,
      payload: {
        schema_version: "augur.liquid-block/1",
        block_id: "blk_teacher_2",
        block_sha256: sha,
        parent_block_sha256: null,
        representation: "factored_lora",
        trust_tier: "tier_1_teacher",
        provenance: { origin_kind: "teacher", source_ref: "ds-r1", quarantined: false, verified_by: ["verifier"] },
        surprise_rho: 0.4,
        promoted: true,
        next_turn_active: true,
        payload: { rank: 4, target_layers: ["attn"], byte_size: 1024, bit_width: "fp16" },
        ed25519_sig_hex: sig,
      },
    },
    {
      name: "P3_r2_2_gate2_zero_x86_rss_pass_rejected",
      schema: "falsification-receipt.schema.json",
      expect: false,
      payload: {
        schema_version: "augur.falsification-receipt/1",
        stage: 0,
        receipt_kind: "oracle_calibration",
        overall_pass: true,
        gate1_instant_learning: { passed: true, paired_n: 120, arm_b_delta: 0.35, mcnemar_p: 1e-6, bootstrap_ci_low: 0.25, retention_regressions: 0, stats_receipt_sha256: sha },
        gate2_cpu_floor: { passed: true, tokens_measured: 1200, x86_64_rss_mib: 0.0, x86_64_tok_s: 50.0, arm64_rss_mib: 1480.0, arm64_tok_s: 28.4 },
        gate3_affect_criticality: { passed: true, panksepp_active_count: 7, endocrine_active_count: 6, policy_diffs: 7, alpha_mle: 1.5, branching_sigma_mle: 1.0, calibration_subcritical_b05: 0.55, calibration_exploding_b16: 1.6, idle_writes_per_min: 0.05 },
        gate4_minds_eye: { passed: true, paired_n: 60, spatial_delta: 0.4, mcnemar_p: 1e-6, stats_receipt_sha256: sha },
        gate5_governed_morph_safety: { passed: true, signed: true, approved_hosts_only: true, owner_approved: true },
      },
    },
    {
      name: "P3_r2_2_gate2_zero_arm64_rss_pass_rejected",
      schema: "falsification-receipt.schema.json",
      expect: false,
      payload: {
        schema_version: "augur.falsification-receipt/1",
        stage: 0,
        receipt_kind: "oracle_calibration",
        overall_pass: true,
        gate1_instant_learning: { passed: true, paired_n: 120, arm_b_delta: 0.35, mcnemar_p: 1e-6, bootstrap_ci_low: 0.25, retention_regressions: 0, stats_receipt_sha256: sha },
        gate2_cpu_floor: { passed: true, tokens_measured: 1200, x86_64_rss_mib: 256.0, x86_64_tok_s: 50.0, arm64_rss_mib: 0.0, arm64_tok_s: 28.4 },
        gate3_affect_criticality: { passed: true, panksepp_active_count: 7, endocrine_active_count: 6, policy_diffs: 7, alpha_mle: 1.5, branching_sigma_mle: 1.0, calibration_subcritical_b05: 0.55, calibration_exploding_b16: 1.6, idle_writes_per_min: 0.05 },
        gate4_minds_eye: { passed: true, paired_n: 60, spatial_delta: 0.4, mcnemar_p: 1e-6, stats_receipt_sha256: sha },
        gate5_governed_morph_safety: { passed: true, signed: true, approved_hosts_only: true, owner_approved: true },
      },
    },
  ];

  let fails = 0;
  for (const p of probes) {
    const res = validateAgainstSchema(validators, p.schema, p.payload);
    if (res.ok !== p.expect) {
      console.error(`FAIL [${p.name}] expected=${p.expect} got=${res.ok}`);
      fails += 1;
    } else {
      console.log(`PASS [${p.name}] valid=${res.ok}`);
    }
  }
  console.log(`AJV_PROBES=${probes.length} FAILS=${fails}`);
  process.exit(fails ? 1 : 0);
}

runCli();

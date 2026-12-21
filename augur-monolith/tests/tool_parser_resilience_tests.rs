// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use augur::sandbox::{execute_allowlisted_tool, parse_agent_tool_call, AgentToolCall};
use augur::security::JsonValue;
use std::fs;

const LIST: &str = r#"{"tool":"sandbox_list","args":{}}"#;
const MULTIPLE: &str = "multiple tool_call blocks refused \u{2014} emit exactly ONE <tool_call>{\"tool\":\"NAME\",\"args\":{...}}</tool_call> per step";
const TAG: &str = "unclosed or nested tool_call tag \u{2014} wrap a single JSON object in <tool_call>...</tool_call>";
const LONG: &str = "tool_call prose too long \u{2014} keep text around <tool_call> brief";

fn tagged(body: &str) -> String {
    format!("<tool_call>{body}</tool_call>")
}
fn parsed(text: &str) -> AgentToolCall {
    parse_agent_tool_call(text)
        .unwrap()
        .expect("expected one call")
}
fn refused(text: &str, reason: &str) {
    let e = parse_agent_tool_call(text).unwrap_err();
    assert_eq!(e.exit_code, 65);
    assert_eq!(e.code, "tool_input");
    assert_eq!(e.detail, reason);
}
fn write_call(path: &str) -> String {
    format!(
        r#"{{"tool":"sandbox_write","args":{{"path":"{path}","content":"```rust\nfn main() {{}}\n```"}}}}"#
    )
}
#[test]
fn accepts_content_backticks() {
    let call = parsed(&tagged(&write_call("demo.md")));
    assert_eq!(call.tool, "sandbox_write");
    assert_eq!(
        call.args.get("content").and_then(JsonValue::as_str),
        Some("```rust\nfn main() {}\n```")
    );
}
#[test]
fn accepts_json_fence() {
    let raw = format!("\n```json\n{LIST}\n```\n");
    assert_eq!(parsed(&tagged(&raw)), parsed(LIST));
}
#[test]
fn accepts_prose_braces() {
    let call = tagged(LIST);
    assert_eq!(
        parsed(&format!("Use {{}} here. {call} Details {{\"count\":0}}.")),
        parsed(LIST)
    );
}
#[test]
fn accepts_800_chars() {
    assert_eq!(
        parsed(&format!("{}{}", "a".repeat(800), tagged(LIST))),
        parsed(LIST)
    );
}
#[test]
fn markdown_and_plain_fence() {
    let body = write_call("demo.md");
    let payload = tagged(&format!("  ```\r\n {body}\r\n  ```  "));
    assert_eq!(
        parsed(&format!(
            "```rust\nfn f() {{}}\n```\n{payload} ```text\nDone\n```"
        )),
        parsed(&body)
    );
    assert_eq!(
        parsed(&tagged(&format!("```json\r\n{body}\r\n```"))),
        parsed(&body)
    );
    assert!(parse_agent_tool_call("```json\n{}\n```").unwrap().is_none());
}
#[test]
fn unicode_bound() {
    let before = "x".repeat(800);
    let after = "\u{1f600}".repeat(1248);
    for call in [tagged(LIST), format!("```tool_call\n{LIST}\n```")] {
        assert_eq!(parsed(&format!("{before}{call}{after}")), parsed(LIST));
        refused(&format!("{before}{call}{after}!"), LONG);
        refused(&format!("{}{call}", "x".repeat(2049)), LONG);
        refused(&format!("{call}{}", "y".repeat(2049)), LONG);
    }
}
#[test]
fn tags() {
    let one = tagged(LIST);
    for bad in [
        format!("<tool_call>{LIST}"),
        format!("{LIST}</tool_call>"),
        format!("</tool_call>{one}"),
        format!("{one}</tool_call>"),
        format!("{one}<tool_call>"),
        format!("<tool_call>{one}"),
        format!("</tool_call>{LIST}<tool_call>"),
        tagged(&one),
        format!("<tool_call extra>{one}"),
        format!("{one}</tool_call"),
        format!("{one}<tool_call"),
        format!("<tool_call>{LIST}</tool_call x>"),
        format!("</tool_call attr>{one}"),
        format!("bad <tool_call {one}"),
        tagged(r#"{"tool":"memory_search","args":{"query":"<tool_call"}}"#),
        tagged(r#"{"tool":"memory_search","args":{"query":"</tool_call"}}"#),
    ] {
        refused(&bad, TAG);
    }
}
#[test]
fn multiple() {
    for call in [tagged(LIST), format!("```tool_call\n{LIST}\n```")] {
        refused(&format!("{call} and then {call}"), MULTIPLE);
        refused(&format!("{call}{call}{call}"), MULTIPLE);
    }
}
#[test]
fn mixed() {
    let call = tagged(LIST);
    let fence = format!("```tool_call\n{LIST}\n```");
    for bad in [
        format!("{call}{fence}"),
        format!("{fence}{call}"),
        tagged(&fence),
        format!("{call}```tool_call"),
        tagged(r#"{"tool":"memory_search","args":{"query":"```tool_call"}}"#),
    ] {
        refused(
            &bad,
            "mixed tool_call wrappers refused - use only one tagged or fenced call",
        );
    }
}
#[test]
fn malformed_fences() {
    for bad in [
        format!("```json\n{LIST}"),
        format!("```\n{LIST}```"),
        format!("```yaml\n{LIST}\n```"),
        format!("```json {LIST}```"),
        format!("```json\n{LIST}\n``` ignored"),
        format!("```\n```json\n{LIST}\n```\n```"),
        format!("```json\n{LIST}\n```\n```\n{LIST}\n```"),
        format!("{LIST}\n```"),
        format!("```json\n{LIST}\n```~"),
        "```".into(),
    ] {
        assert_eq!(
            parse_agent_tool_call(&tagged(&bad)).unwrap_err().exit_code,
            65
        );
    }
    for bad in [
        format!("```tool_call\n{LIST}"),
        format!("{{}} ```tool_call\n{LIST}\n```"),
        format!("```tool_call\n{LIST}\n``` {{}}"),
        format!("```tool_call\n{LIST}\n``` ```"),
    ] {
        assert_eq!(parse_agent_tool_call(&bad).unwrap_err().exit_code, 65);
    }
}
#[test]
fn strict_payload() {
    for raw in [
        "",
        "[]",
        "{bad}",
        r#"{"tool":"sandbox_list","tool":"sandbox_write"}"#,
        r#"{"tool":"sandbox_read","args":{}}"#,
        r#"{"tool":"sandbox_list","args":{"bad":1}}"#,
        r#"{"tool":"sandbox_write","args":{"path":"x","content":false}}"#,
        r#"{"tool":"sandbox_list","name":"sandbox_read"}"#,
        r#"{"tool":"sandbox_exec","args":{"runner":"bash","args":["x"]}}"#,
        r#"{"tool":"sandbox_list"} {"tool":"sandbox_read"}"#,
    ] {
        let baseline = parse_agent_tool_call(&tagged(raw)).unwrap_err();
        assert_eq!(baseline.exit_code, 65);
        let fenced = tagged(&format!("```json\n{raw}\n```"));
        assert_eq!(parse_agent_tool_call(&fenced).unwrap_err(), baseline);
    }
    let unknown = tagged("```json\n{\"tool\":\"unknown\",\"args\":{}}\n```");
    let err = parse_agent_tool_call(&unknown).unwrap_err();
    assert_eq!(err.exit_code, 65);
    assert_eq!(err.code, "policy_blocked");
    assert_eq!(err.detail, "unallowlisted tool refused");
}
#[test]
fn confined_write() {
    // Limit writable settings to a disposable child. Never change the parent's gate.
    if std::env::var_os("AUGUR_PARSER_FIXTURE").is_none() {
        let child = std::env::current_exe().unwrap();
        for gate in ["1", "0"] {
            assert!(std::process::Command::new(&child)
                .args(["--exact", "confined_write"])
                .env("AUGUR_PARSER_FIXTURE", "1")
                .env("AUG_READONLY_GATE", gate)
                .status()
                .unwrap()
                .success());
        }
        return;
    }
    let tmp = std::env::temp_dir().join(format!("parser-{}", std::process::id()));
    fs::create_dir(&tmp).unwrap();
    let root = tmp.join("box");
    fs::create_dir(&root).unwrap();
    let run = |path: &str| {
        let payload = format!("```json\n{}\n```", write_call(path));
        let c = parsed(&format!(
            "{}{{}} ```notes\nwhy\n``` {}",
            "z".repeat(800),
            tagged(&payload)
        ));
        execute_allowlisted_tool(&c, Some(&root), None, None, "test")
    };
    if std::env::var("AUG_READONLY_GATE").unwrap() == "1" {
        assert_eq!(run("ok.md").unwrap_err().exit_code, 64);
        assert!(!root.join("ok.md").exists());
    } else {
        assert!(run("ok.md").unwrap().ok);
        assert_eq!(
            fs::read_to_string(root.join("ok.md")).unwrap(),
            "```rust\nfn main() {}\n```"
        );
        assert_eq!(run("../out").unwrap_err().exit_code, 65);
        assert!(!tmp.join("out").exists());
        #[cfg(unix)]
        {
            fs::write(tmp.join("outside"), "safe").unwrap();
            std::os::unix::fs::symlink(tmp.join("outside"), root.join("link")).unwrap();
            assert_eq!(run("link").unwrap_err().exit_code, 65);
            assert_eq!(fs::read_to_string(tmp.join("outside")).unwrap(), "safe");
        }
    }
    fs::remove_dir_all(tmp).unwrap();
}

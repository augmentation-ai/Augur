// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Explicit stateless task coordination. Ordinary turns stay on the local agent.
use super::*;

struct Slot<'a>(&'a AtomicU64);
impl Drop for Slot<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}
impl WorkerServer {
    pub(super) fn stack(&self, id: &str, params: Option<&JsonValue>, send: &mut dyn FnMut(String)) {
        let Some(p) = params.and_then(JsonValue::as_obj) else {
            send(rpc_error(id, -32602, "missing task"));
            return;
        };
        let Some(text) = p
            .get("prompt")
            .or_else(|| p.get("text"))
            .and_then(JsonValue::as_str)
            .filter(|s| !s.trim().is_empty() && s.len() <= 4096)
        else {
            send(rpc_error(id, -32602, "invalid task"));
            return;
        };
        if p.keys().any(|k| {
            !matches!(
                k.as_str(),
                "prompt" | "text" | "turnId" | "turn_id" | "threadId" | "thread_id"
            )
        }) {
            send(rpc_error(
                id,
                -32065,
                "stack accepts only text and identifiers",
            ));
            return;
        }
        if self
            .stack_active
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < 8).then_some(n + 1)
            })
            .is_err()
        {
            send(rpc_error(id, -32000, "worker busy"));
            return;
        }
        let _slot = Slot(&self.stack_active);
        let answer = self.pool.as_ref().and_then(|pool| pool.dispatch(text));
        if let Some(reply) = answer {
            send(rpc_ok(
                id,
                &format!(r#"{{"route":"contributor","reply":"{}"}}"#, esc(&reply)),
            ));
        } else {
            // The identical restricted, stateless path runs locally when peers cannot serve.
            match self.compute_text(text) {
                Ok(reply) => send(rpc_ok(
                    id,
                    &format!(r#"{{"route":"local","reply":"{}"}}"#, esc(&reply)),
                )),
                Err(e) => send(rpc_error(
                    id,
                    match e.exit_code {
                        64 => -32064,
                        65 => -32065,
                        _ => -32000,
                    },
                    "local inference unavailable",
                )),
            }
        }
    }
    pub(super) fn compute_text(&self, text: &str) -> Result<String> {
        let input = crate::bridge::PromptBuildInput {
            user_prompt: text.into(),
            self_episodes: vec![],
            workspace_facts_ro: vec![],
            factory_context_ro: vec![],
            recent_turns: vec![],
        };
        let built = crate::bridge::format_sovereign_prompt(&input, true);
        let out = crate::live_spine::execute_sovereign_turn_with_stream(
            self.spine.as_deref(),
            &built,
            text,
            None,
            "medium",
            false,
            self.cfg.inference_socket.as_deref(),
            false,
            |_, _, _| {},
        )?;
        Ok(crate::security::redact_secrets(&out.reply).0)
    }
}

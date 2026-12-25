// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use augur::liquid_reflex::{Context, Engine, RouteDecision as R, CAPACITY, STORE};
use std::{
    fs,
    os::unix::fs::{symlink, MetadataExt, PermissionsExt},
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
    time::Instant,
};
const KEY: [u8; 32] = [37; 32];
const Q: &str = "what is vector routing";
const P: &str = "describe vector routing";
const A: &str = "Vector routing compares a query with known patterns.";
struct Lab(PathBuf);
impl Lab {
    fn new() -> Self {
        static N: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "ref-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
        Self(dir)
    }
    fn path(&self) -> PathBuf {
        self.0.join(STORE)
    }
    fn cold(&self) -> Engine {
        Engine::load(&self.0, KEY).unwrap()
    }
    fn hot(&self) -> Engine {
        let mut e = self.cold();
        train(&mut e, Q, A);
        e
    }
    fn refused(&self) {
        assert!(matches!(Engine::load(&self.0,KEY),Err(x) if x.exit_code==65));
    }
}
impl Drop for Lab {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn train(e: &mut Engine, q: &str, a: &str) {
    e.distill_verified_turn(q, a, true, 1., Context::default())
        .unwrap();
}
fn score(r: R) -> (f32, f32) {
    match r {
        R::System1 {
            confidence,
            surprise,
            ..
        }
        | R::System2 {
            confidence,
            surprise,
            ..
        } => (confidence, surprise),
    }
}
fn miss(r: R) {
    assert!(matches!(r, R::System2 { .. }), "{r:?}");
}
fn answer(r: R) -> String {
    if let R::System1 { answer, .. } = r {
        answer
    } else {
        panic!("{r:?}")
    }
}
fn key(r: R) -> String {
    if let R::System2 {
        attractor_kv_key, ..
    } = r
    {
        attractor_kv_key
    } else {
        panic!("{r:?}")
    }
}
fn ctx() -> Context {
    Context::default()
}
#[test]
fn cold_route() {
    if fixture("cold_route") {
        return;
    }

    let l = Lab::new();
    let e = l.cold();
    assert!(e.is_empty());
    let k = key(e.route(Q, ctx()));
    assert_eq!(k.len(), 64);
    assert_eq!(k, key(e.route(P, ctx())));
    assert_ne!(k, key(e.route("explain memory", ctx())));
    assert!(!l.path().exists());
}
#[test]
fn exact() {
    if fixture("exact") {
        return;
    }

    let l = Lab::new();
    let e = l.hot();
    let r = e.route(Q, ctx());
    assert!(
        matches!(r,R::System1{confidence,margin,surprise,..} if confidence>0.99999 && margin>0.99999 && surprise<0.0001)
    );
    assert_eq!(answer(r), A);
}
#[test]
fn paraphrase() {
    if fixture("paraphrase") {
        return;
    }

    let l = Lab::new();
    let mut e = l.hot();
    let before = score(e.route(P, ctx())).0;
    train(&mut e, P, A);
    let after = score(e.route(P, ctx())).0;
    println!("centroid similarity {before} -> {after}");
    assert!(after > before && after < 1.);
    assert_eq!(answer(e.route(P, ctx())), A);
    assert_eq!(e.len(), 1);
}
#[test]
fn threshold() {
    if fixture("threshold") {
        return;
    }

    let l = Lab::new();
    let e = l.hot();
    assert_eq!(answer(e.route(P, ctx())), A);
    miss(e.route(
        P,
        Context {
            threshold: 1.,
            ..ctx()
        },
    ));
}
#[test]
fn margin() {
    if fixture("margin") {
        return;
    }

    let l = Lab::new();
    let mut e = l.hot();
    train(
        &mut e,
        "what is local routing",
        "Local routing stays on this device.",
    );
    assert_eq!(answer(e.route(Q, ctx())), A);
    miss(e.route(
        Q,
        Context {
            min_margin: 1.,
            ..ctx()
        },
    ));
}
#[test]
fn surprise() {
    if fixture("surprise") {
        return;
    }

    let l = Lab::new();
    let e = l.hot();
    assert_eq!(answer(e.route(P, ctx())), A);
    miss(e.route(
        P,
        Context {
            max_surprise: 0.,
            ..ctx()
        },
    ));
}
#[test]
fn modulation() {
    if fixture("modulation") {
        return;
    }

    let l = Lab::new();
    let e = l.hot();
    let s = score(e.route(P, ctx()));
    for c in [
        Context {
            sigma: 1.9,
            ..ctx()
        },
        Context {
            dominant_drive: 5,
            ..ctx()
        },
        Context {
            hormones: [0.8; 7],
            ..ctx()
        },
    ] {
        let other = score(e.route(P, c));
        assert_eq!(other.0, s.0);
        assert_ne!(other.1, s.1);
    }
}
#[test]
fn policy() {
    if fixture("policy") {
        return;
    }

    let l = Lab::new();
    let mut e = l.hot();
    for c in [
        Context {
            owner_context_ro: false,
            ..ctx()
        },
        Context {
            allow_paid_api: true,
            ..ctx()
        },
        Context {
            sigma: f32::NAN,
            ..ctx()
        },
        Context {
            dominant_drive: 7,
            ..ctx()
        },
        Context {
            hormones: [2.; 7],
            ..ctx()
        },
        Context {
            threshold: 0.,
            ..ctx()
        },
        Context {
            min_margin: 0.,
            ..ctx()
        },
        Context {
            max_surprise: 1.,
            ..ctx()
        },
    ] {
        miss(e.route(Q, c));
        assert!(e.distill_verified_turn(Q, A, true, 1., c).is_err());
    }
}
#[test]
fn receipt() {
    if fixture("receipt") {
        return;
    }

    let l = Lab::new();
    let mut e = l.cold();
    assert!(e.distill_verified_turn(Q, A, false, 1., ctx()).is_err());
    assert!(e
        .distill_verified_turn(Q, A, true, f32::NAN, ctx())
        .is_err());
    assert!(e.is_empty());
    miss(e.route(Q, ctx()));
}
#[test]
fn conflict() {
    if fixture("conflict") {
        return;
    }

    let l = Lab::new();
    let mut e = l.hot();
    train(&mut e, Q, "A different verified response.");
    miss(e.route(Q, ctx()));
}
#[test]
fn boundaries() {
    if fixture("boundaries") {
        return;
    }

    let l = Lab::new();
    let mut e = l.hot();
    for q in [
        "run this tool",
        "write python code",
        "fetch the latest web news",
        "what is the weather",
        "what is vector routing today",
        "what is vector routing and code",
        "what is vector routing? search",
        "what is vector routing\n",
        "explain owner memory",
        "update owner memory",
        "what is the current stock price",
        "who won",
        "explain vector routing now",
        "what is vector routing!",
        "what is vector routing online",
        concat!("what is vector routing /ho", "me/user"),
        "what is vector routing; execute",
        "what is vector routing tomorrow",
        "unknown",
        "",
    ] {
        miss(e.route(q, ctx()));
        assert!(
            e.distill_verified_turn(q, A, true, 1., ctx()).is_err(),
            "{q}"
        );
    }
    miss(e.route("what is vector routing policy", ctx()));
}
#[test]
fn secrets() {
    if fixture("secrets") {
        return;
    }

    let l = Lab::new();
    let mut e = l.cold();
    for a in [
        "api_key=syntheticfixture",
        "Bearer example",
        concat!("/ho", "me/demo/test"),
        "C:\\private",
        "password sample",
        "Owner memory changed.",
        "credential",
        "secret",
        "http://example.invalid",
        "Token abc",
        "example.local",
        "passcode sample",
        "<tool_call>",
        "test\nfile",
        "abc123",
        "../etc/passwd",
        "",
    ] {
        assert!(
            e.distill_verified_turn(Q, a, true, 1., ctx()).is_err(),
            "{a}"
        );
    }
    assert!(e.is_empty());
}
#[test]
fn presence() {
    if fixture("presence") {
        return;
    }

    let l = Lab::new();
    let mut e = l.cold();
    assert!(e
        .distill_verified_turn("status", "All systems healthy.", true, 1., ctx())
        .is_err());
    train(&mut e, "status", "I am here.");
    assert_eq!(answer(e.route("status", ctx())), "I am here.");
    miss(e.route("server status now", ctx()));
}
#[test]
fn reward() {
    if fixture("reward") {
        return;
    }

    let l = Lab::new();
    let mut e = l.hot();
    e.distill_verified_turn(Q, A, true, 0., ctx()).unwrap();
    assert_eq!(e.stats("vector routing"), Some((2, 0.75)));
}
#[test]
fn roundtrip() {
    if fixture("roundtrip") {
        return;
    }

    let l = Lab::new();
    let mut e = l.hot();
    e.save().unwrap();
    let m = fs::metadata(l.path()).unwrap();
    assert_eq!(m.mode() & 0o7777, 0o600);
    assert_eq!(m.nlink(), 1);
    assert!(!fs::read_to_string(l.path()).unwrap().contains(Q));
    train(&mut e, P, A);
    e.save().unwrap();
    assert_ne!(m.ino(), fs::metadata(l.path()).unwrap().ino());
    let saved = l.cold();
    assert_eq!(saved.route(Q, ctx()), e.route(Q, ctx()));
    assert_eq!(saved.stats("vector routing"), Some((2, 1.)));
    assert_eq!(fs::read_dir(&l.0).unwrap().count(), 1);
}
#[test]
fn mac() {
    if fixture("mac") {
        return;
    }

    let l = Lab::new();
    let mut e = l.hot();
    e.save().unwrap();
    assert!(Engine::load(&l.0, [44; 32]).is_err());
    let raw = fs::read_to_string(l.path()).unwrap();
    assert!(raw.contains(A));
    fs::write(l.path(), raw.replace(A, "Wrong.")).unwrap();
    l.refused();
    assert!(e.save().is_err());
}
#[test]
fn stale() {
    if fixture("stale") {
        return;
    }

    let l = Lab::new();
    let mut e = l.hot();
    let mut other = l.cold();
    e.save().unwrap();
    assert!(other.save().is_err());
    fs::remove_file(l.path()).unwrap();
    assert!(e.save().is_err());
    assert!(!l.path().exists());
}
#[test]
fn links() {
    if fixture("links") {
        return;
    }

    let l = Lab::new();
    let mut e = l.hot();
    e.save().unwrap();
    let alias = l.0.join("alias");
    fs::hard_link(l.path(), &alias).unwrap();
    l.refused();
    assert!(e.save().is_err());
    fs::remove_file(l.path()).unwrap();
    symlink(&alias, l.path()).unwrap();
    l.refused();
    assert!(e.save().is_err());
}
#[test]
fn modes() {
    if fixture("modes") {
        return;
    }

    let l = Lab::new();
    let mut e = l.hot();
    e.save().unwrap();
    fs::set_permissions(l.path(), fs::Permissions::from_mode(0o644)).unwrap();
    l.refused();
    assert!(e.save().is_err());
    fs::set_permissions(l.path(), fs::Permissions::from_mode(0o600)).unwrap();
    fs::set_permissions(&l.0, fs::Permissions::from_mode(0o755)).unwrap();
    l.refused();
}
#[test]
fn oversized() {
    if fixture("oversized") {
        return;
    }

    let l = Lab::new();
    let mut e = l.hot();
    e.save().unwrap();
    fs::write(l.path(), vec![b'x'; 262145]).unwrap();
    l.refused();
    assert!(e.save().is_err());
}
#[test]
fn readonly() {
    if let Ok(dir) = std::env::var("REFLEX_FIXTURE") {
        let mut e = Engine::load(std::path::Path::new(&dir), KEY).unwrap();
        assert_eq!(answer(e.route(Q, ctx())), A);
        assert_eq!(
            e.distill_verified_turn(Q, A, true, 1., ctx())
                .unwrap_err()
                .exit_code,
            64
        );
        assert_eq!(e.save().unwrap_err().exit_code, 64);
        return;
    }
    if fixture("readonly") {
        return;
    }

    let l = Lab::new();
    let mut e = l.hot();
    e.save().unwrap();
    let res = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "readonly"])
        .env("AUG_READONLY_GATE", "1")
        .env("REFLEX_FIXTURE", &l.0)
        .status()
        .unwrap();
    assert!(res.success());
}
fn full(e: &mut Engine) {
    let words = [
        "sleep",
        "vector",
        "cache",
        "semantic",
        "criticality",
        "routing",
        "distillation",
        "basin",
        "drive",
        "context",
        "inference",
        "attention",
    ];
    for x in words {
        for y in words {
            if e.len() == CAPACITY {
                return;
            }
            train(e, &format!("define {x} {y}"), A);
        }
    }
}
#[test]
fn capacity() {
    if fixture("capacity") {
        return;
    }

    let l = Lab::new();
    let mut e = l.cold();
    full(&mut e);
    assert_eq!(e.len(), 128);
    train(&mut e, "define sleep sleep", A);
    train(&mut e, "define memory", A);
    assert_eq!(e.len(), 128);
    assert!(e.stats("sleep sleep").is_some());
    assert!(e.stats("sleep vector").is_none());
    e.save().unwrap();
    assert!(fs::metadata(l.path()).unwrap().len() <= 262144);
    assert_eq!(l.cold().len(), 128);
}
#[test]
fn latency() {
    if fixture("latency") {
        return;
    }

    let l = Lab::new();
    let mut e = l.hot();
    full(&mut e);
    let mut times = vec![];
    for _ in 0..500 {
        let t = Instant::now();
        let r = e.route(std::hint::black_box(Q), ctx());
        times.push(t.elapsed().as_nanos());
        assert_eq!(answer(r), A);
    }
    times.sort_unstable();
    println!(
        "128 basins, 500 routes, ns p50={} p99={} max={}",
        times[250], times[494], times[499]
    );
    assert!(times[494] < 5_000_000);
}

#[test]
fn unknown_intent() {
    if fixture("unknown_intent") {
        return;
    }
    let l = Lab::new();
    let e = l.hot();
    let mut positive = false;
    for subject in [
        "vector routing policy",
        "local routing",
        "vector",
        "routing",
        "vector routing model",
        "vector routing system",
        "vector routing memory",
        "semantic vector routing",
    ] {
        let r = e.route(&format!("what is {subject}"), ctx());
        assert!(matches!(r, R::System2 { .. }));
        let (confidence, surprise) = score(r);
        positive |= confidence > 0.15;
        assert_eq!(surprise, 1., "{subject}");
    }
    assert!(
        positive,
        "must test a neighboring basin with positive cosine"
    );
}
#[test]
fn zero_key() {
    if fixture("zero_key") {
        return;
    }
    let l = Lab::new();
    assert!(Engine::load(&l.0, [0; 32]).is_err());
}
#[test]
fn lock() {
    if fixture("lock") {
        return;
    }
    let l = Lab::new();
    let mut e = l.hot();
    let d = fs::File::open(&l.0).unwrap();
    d.lock().unwrap();
    assert!(e.save().is_err());
    l.refused();
}

// Keep the parent's gate intact. Only this test process sees the writable fixture.
fn fixture(name: &str) -> bool {
    if !augur::security::is_readonly_gated() {
        return false;
    }
    let result = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name, "--nocapture"])
        .env("AUG_READONLY_GATE", "0")
        .env_remove("REFLEX_FIXTURE")
        .output()
        .unwrap();
    assert!(
        result.status.success() && String::from_utf8_lossy(&result.stdout).contains("1 passed"),
        "{} {}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    true
}

#[test]
fn hmac_vector() {
    if fixture("hmac_vector") {
        return;
    }
    let l = Lab::new();
    let mut e = l.cold();
    e.save().unwrap();
    assert_eq!(
        fs::read_to_string(l.path()).unwrap(),
        r#"["edf94f1adbd1168604f86386d28f28f4a5d0f5b104d016d4946ca709cf5a5881",[1]]"#
    );
}

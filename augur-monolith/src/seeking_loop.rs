// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
//! Bounded Linux idle worker. Provision a private seeking/ directory with a
//! private sandbox/ of decimal byte lists. Never execute caller-supplied code.
//! A separate thread calls preempt_now on wake. The idle scheduler explicitly
//! rearms after observing a new idle interval.
use crate::security::{
    assert_isolated_store_path, now_unix_s, require_writable_gate, strict_json_parse,
    JsonValue as J, Sha256, O_NOFOLLOW_FLAG,
};
use crate::{MonolithError, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::{
    fs::{DirBuilderExt, MetadataExt, OpenOptionsExt},
    process::CommandExt,
};
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::SeqCst};
use std::time::{Duration, Instant};

const MAX_LOG: usize = 2 * 1024 * 1024;
const MAX_INPUT: usize = 1024;
const LEDGER: &str = "progression_ledger.jsonl";
const OUTBOX: &str = "board.jsonl";
const IDLE: Duration = Duration::from_secs(30);
const HASH: &str = "/usr/bin/sha256sum";
const SORT: &str = "/usr/bin/sort";
type Map = BTreeMap<String, J>;

fn deny() -> MonolithError {
    MonolithError::policy_blocked("idle work refused")
}
fn check(ok: bool) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(deny())
    }
}
fn text(s: &str) -> J {
    J::Str(s.to_owned())
}
fn digest(data: &[u8]) -> String {
    Sha256::digest_hex(data)
}
fn field<'a>(v: &'a J, key: &str) -> Result<&'a str> {
    v.get(key).and_then(J::as_str).ok_or_else(deny)
}
fn compact(s: &str) -> String {
    s.bytes()
        .filter(u8::is_ascii_alphanumeric)
        .map(|b| b.to_ascii_lowercase() as char)
        .collect()
}
fn allowed(s: &str) -> bool {
    let v = compact(s);
    ![
        "deploylock",
        "memoryv3",
        "ownermemory",
        "memoryowner",
        "memorywrite",
        "writememory",
        "memorysave",
        "storewrite",
        "memoryput",
        "memorydelete",
        "memoryforget",
        "memorystore",
        "ownerstore",
        "ownerdata",
        "workspaceuser",
        "userstore",
        "credential",
        "apikey",
        "provider",
        "secret",
        "password",
        "bearer",
        "verdict",
        "approve",
        "changes",
        "blocked",
        "claim",
        "seat1",
        "seat2",
        "hold",
    ]
    .iter()
    .any(|k| v.contains(k))
}

#[derive(Clone)]
pub struct SeekingPolicy {
    pub allow_paid_api: bool,
    pub owner_context_ro: bool,
    pub endpoint: Option<String>,
    pub credential: Option<String>,
    pub max_steps: usize,
    pub wall_ms: u64,
    pub output_bytes: usize,
}
impl Default for SeekingPolicy {
    fn default() -> Self {
        Self {
            allow_paid_api: false,
            owner_context_ro: true,
            endpoint: None,
            credential: None,
            max_steps: 2,
            wall_ms: 2000,
            output_bytes: 32768,
        }
    }
}
impl SeekingPolicy {
    fn validate(&self) -> Result<()> {
        check(
            !self.allow_paid_api
                && self.owner_context_ro
                && self.endpoint.is_none()
                && self.credential.is_none(),
        )?;
        check(
            (1..=2).contains(&self.max_steps)
                && (1..=3000).contains(&self.wall_ms)
                && (1..=65536).contains(&self.output_bytes),
        )?;
        for (name, _) in std::env::vars_os() {
            let key = name.to_string_lossy().to_ascii_uppercase();
            // The chat generation limit is a count, never a provider token.
            if key == "AUGUR_STARTUP_MAX_TOKENS" {
                continue;
            }
            let provider = key.starts_with("AUGUR_")
                || key.starts_with("PROVIDER_")
                || key.starts_with("LLM_")
                || key.starts_with("OPENAI_")
                || key.starts_with("ANTHROPIC_")
                || key.starts_with("GOOGLE_")
                || key.starts_with("AZURE_")
                || key.starts_with("AWS_");
            check(
                !(key.ends_with("API_KEY")
                    || key.ends_with("_API_TOKEN")
                    || key.ends_with("_API_URL")
                    || key.ends_with("_ENDPOINT")
                    || key.ends_with("_ACCESS_TOKEN")
                    || key.ends_with("_PROVIDER_URL")
                    || key.ends_with("_BASE_URL")
                    || key.ends_with("_CREDENTIALS")
                    || key == "HF_TOKEN"
                    || (key == "AUGUR_ALLOW_PAID_API"
                        && !matches!(std::env::var(&key).as_deref(), Ok("0" | "false")))
                    || (key == "AUGUR_OWNER_CONTEXT_RO"
                        && !matches!(std::env::var(&key).as_deref(), Ok("1" | "true")))
                    || (provider
                        && [
                            "ENDPOINT",
                            "CREDENTIAL",
                            "AUTH",
                            "SECRET",
                            "PASSWORD",
                            "_URL",
                            "_TOKEN",
                            "_KEY",
                            "_PROVIDER",
                        ]
                        .iter()
                        .any(|s| key.contains(s)))),
            )?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Task {
    Code,
    Test,
    Research,
}
impl Task {
    fn name(self) -> &'static str {
        match self {
            Self::Code => "lookup",
            Self::Test => "membership",
            Self::Research => "duplicates",
        }
    }
    fn domain(self) -> &'static str {
        if self == Self::Research {
            "research"
        } else {
            "coding_rust"
        }
    }
}
#[derive(Debug, PartialEq)]
pub enum Tick {
    Busy,
    Preempted,
    TimedOut,
    Duplicate,
    Verified { event_id: String, proposal: J },
}

pub struct SeekingLoopController {
    policy: SeekingPolicy,
    running: AtomicBool,
    wake: AtomicU64,
    group: AtomicU32,
}
impl SeekingLoopController {
    pub fn new(policy: SeekingPolicy) -> Result<Self> {
        policy.validate()?;
        Ok(Self {
            policy,
            running: false.into(),
            wake: 0.into(),
            group: 0.into(),
        })
    }
    /// Odd epochs latch a wake. Only the owning worker signals and waits for
    /// its children, so a recycled numeric PID is never targeted by a waker.
    pub fn preempt_now(&self) {
        let _ = self
            .wake
            .try_update(SeqCst, SeqCst, |n| Some(n.wrapping_add(2) | 1));
    }
    pub fn resume_idle(&self, idle_for: Duration) -> bool {
        let generation = self.wake.load(SeqCst);
        idle_for >= IDLE
            && !self.running.load(SeqCst)
            && (generation.is_multiple_of(2)
                || self
                    .wake
                    .compare_exchange(generation, generation.wrapping_add(1), SeqCst, SeqCst)
                    .is_ok())
    }
    pub fn active_group(&self) -> Option<u32> {
        let id = self.group.load(SeqCst);
        (id != 0).then_some(id)
    }
    /// Caller supplies its private sovereign substore (named seeking), a
    /// trusted idle observation and one sandbox file name. Two external
    /// steps, each capped at one CPU second, share one wall deadline.
    pub fn tick_if_idle(
        &self,
        dir: &Path,
        idle_for: Duration,
        task: Task,
        input: &str,
    ) -> Result<Tick> {
        self.policy.validate()?;
        if idle_for < IDLE
            || self
                .running
                .compare_exchange(false, true, SeqCst, SeqCst)
                .is_err()
        {
            return Ok(Tick::Busy);
        }
        struct Reset<'a>(&'a AtomicBool);
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.0.store(false, SeqCst);
            }
        }
        let _busy = Reset(&self.running);
        let epoch = self.wake.load(SeqCst);
        if epoch & 1 != 0 {
            return Ok(Tick::Preempted);
        }
        require_writable_gate("idle task")?;
        check(self.policy.max_steps >= 2)?;
        let stop = Instant::now() + Duration::from_millis(self.policy.wall_ms);
        let state = Dir::private(dir)?;
        check(dir.file_name().is_some_and(|s| s == "seeking"))?;
        let sandbox = state.child("sandbox")?;
        check(
            input.ends_with(".numbers")
                && input.len() <= 72
                && allowed(input)
                && !input.contains("..")
                && input
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)),
        )?;
        let data = sandbox.read(input, MAX_INPUT)?.ok_or_else(deny)?;
        let plan = Plan::make(task, &data)?;
        let _ledger = state.lock("augur.lock")?;
        let _board = state.lock("board.lock")?;
        let status = || {
            if self.wake.load(SeqCst) != epoch {
                Some(Tick::Preempted)
            } else if Instant::now() >= stop {
                Some(Tick::TimedOut)
            } else {
                None
            }
        };
        if let Some(t) = status() {
            return Ok(t);
        }
        let Some(mut history) = History::read(&state, &status)? else {
            return Ok(status().unwrap_or(Tick::Preempted));
        };
        if let Some(t) = status() {
            return Ok(t);
        }
        if history.seen.contains(&plan.id) {
            history.flush_board(&state)?;
            return Ok(Tick::Duplicate);
        }
        history.quota(now_unix_s())?;
        let workspace = Workspace::new(&sandbox)?;
        let mut group = Group::start(&workspace.dir, &plan)?;
        let Some(outputs) = group.finish(self, &status, &plan)? else {
            return Ok(status().unwrap_or(Tick::Preempted));
        };
        drop(group);
        drop(workspace);
        let out = plan.verify(outputs)?;
        if let Some(t) = status() {
            return Ok(t);
        }
        let now = now_unix_s();
        history.quota(now)?;
        let prior = history.ledger.len();
        let proposal = history.add(&plan, &out, now)?;
        // Publication is the commit point. Recheck cancellation after validation.
        if let Some(t) = status() {
            return Ok(t);
        }
        require_writable_gate("idle publish")?;
        if let Some(t) = state.replace(LEDGER, history.ledger.as_bytes(), prior, &status)? {
            return Ok(t);
        }
        history.flush_board(&state)?;
        Ok(Tick::Verified {
            event_id: plan.id,
            proposal,
        })
    }
}

#[repr(C)]
struct Limit {
    soft: u64,
    hard: u64,
}
unsafe extern "C" {
    #[cfg(target_os = "linux")]
    fn syscall(n: i64, ...) -> i64;
    #[cfg(target_os = "linux")]
    fn prctl(option: i32, ...) -> i32;
    fn close(fd: i32) -> i32;
    fn geteuid() -> u32;
    fn fchdir(fd: i32) -> i32;
    fn umask(mask: u32) -> u32;
    #[cfg(target_os = "linux")]
    fn setrlimit(which: i32, limit: *const Limit) -> i32;
    fn killpg(group: i32, signal: i32) -> i32;
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
}

// Linux directory descriptors anchor all I/O. Input names are single components.
struct Dir(File);
impl Dir {
    fn private(raw: &Path) -> Result<Self> {
        // Filesystem paths must NOT pass through the message/identifier
        // deny-list (`allowed`): legitimate temp dirs (TMPDIR) and store
        // roots may incidentally contain deny-listed substrings. Path safety
        // is enforced by `assert_isolated_store_path` + the nofollow walk
        // below instead.
        check(cfg!(all(target_os = "linux", target_pointer_width = "64")) && raw.is_absolute())?;
        assert_isolated_store_path(raw)?;
        let mut dir = Self(File::open("/")?);
        for part in raw.components() {
            if let Component::Normal(name) = part {
                dir = Self(
                    OpenOptions::new()
                        .read(true)
                        .custom_flags(O_NOFOLLOW_FLAG | 0o200000)
                        .open(dir.path().join(name))
                        .map_err(|_| deny())?,
                );
            }
        }
        dir.validate()
    }
    fn child(&self, name: &str) -> Result<Self> {
        Self(
            OpenOptions::new()
                .read(true)
                .custom_flags(O_NOFOLLOW_FLAG | 0o200000)
                .open(self.path().join(name))
                .map_err(|_| deny())?,
        )
        .validate()
    }
    fn validate(self) -> Result<Self> {
        let dir = self;
        let m = dir.0.metadata()?;
        check(m.is_dir() && m.uid() == unsafe { geteuid() } && m.mode() & 0o7777 == 0o700)?;
        Ok(dir)
    }
    fn path(&self) -> PathBuf {
        PathBuf::from(format!("/proc/self/fd/{}", self.0.as_raw_fd()))
    }
    fn checked(file: &File) -> Result<()> {
        let m = file.metadata()?;
        check(
            m.is_file()
                && m.nlink() == 1
                && m.mode() & 0o7777 == 0o600
                && m.uid() == unsafe { geteuid() },
        )
    }
    fn read(&self, name: &str, cap: usize) -> Result<Option<Vec<u8>>> {
        let f = match OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW_FLAG | 0o4000)
            .open(self.path().join(name))
        {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(_) => return Err(deny()),
        };
        Self::checked(&f)?;
        check(f.metadata()?.len() <= cap as u64)?;
        let mut buf = Vec::new();
        f.take(cap as u64 + 1).read_to_end(&mut buf)?;
        check(buf.len() <= cap)?;
        Ok(Some(buf))
    }
    fn lock(&self, name: &str) -> Result<File> {
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .custom_flags(O_NOFOLLOW_FLAG | 0o4000)
            .open(self.path().join(name))
            .map_err(|_| deny())?;
        Self::checked(&f)?;
        f.try_lock().map_err(|_| deny())?;
        Ok(f)
    }
    fn replace(
        &self,
        name: &str,
        bytes: &[u8],
        prior: usize,
        status: &impl Fn() -> Option<Tick>,
    ) -> Result<Option<Tick>> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        check(bytes.len() <= MAX_LOG)?;
        let tmp = self.path().join(format!(
            ".stage-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, SeqCst)
        ));
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(O_NOFOLLOW_FLAG)
            .open(&tmp)
            .map_err(|_| deny())?;
        let result = (|| -> Result<Option<Tick>> {
            Self::checked(&file)?;
            file.write_all(bytes)?;
            file.sync_all()?;
            check(self.read(name, MAX_LOG)?.unwrap_or_default() == bytes[..prior])?;
            if let Some(t) = status() {
                return Ok(Some(t));
            }
            require_writable_gate("idle commit")?;
            std::fs::rename(&tmp, self.path().join(name))?;
            self.0.sync_all()?;
            Ok(None)
        })();
        if !matches!(result, Ok(None)) {
            let _ = std::fs::remove_file(tmp);
        }
        result
    }
}

// Exclusive per-tick scratch. No caller path or old files enter this directory.
struct Workspace {
    dir: Dir,
    path: PathBuf,
}
impl Workspace {
    fn new(sandbox: &Dir) -> Result<Self> {
        static RUN: AtomicU64 = AtomicU64::new(0);
        let path = sandbox.path().join(format!(
            ".check-{}-{}",
            std::process::id(),
            RUN.fetch_add(1, SeqCst)
        ));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&path)
            .map_err(|_| deny())?;
        let dir = Dir(OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW_FLAG | 0o200000)
            .open(&path)
            .map_err(|_| deny())?);
        Ok(Self { dir, path })
    }
}
impl Drop for Workspace {
    fn drop(&mut self) {
        if let (Ok(a), Ok(b)) = (self.dir.0.metadata(), self.path.symlink_metadata()) {
            if a.dev() == b.dev() && a.ino() == b.ino() {
                let _ = std::fs::remove_dir_all(&self.path);
            }
        }
    }
}

struct Plan {
    task: Task,
    id: String,
    input: String,
    artifact: String,
    command: &'static str,
    lesson: String,
}
impl Plan {
    fn make(task: Task, raw: &[u8]) -> Result<Self> {
        check(
            !raw.is_empty()
                && raw.len() <= MAX_INPUT
                && raw
                    .iter()
                    .all(|c| c.is_ascii_digit() || c.is_ascii_whitespace()),
        )?;
        let mut values = std::str::from_utf8(raw)
            .map_err(|_| deny())?
            .split_ascii_whitespace()
            .map(|w| w.parse::<u8>().map_err(|_| deny()))
            .collect::<Result<Vec<_>>>()?;
        check((2..=64).contains(&values.len()))?;
        values.sort_unstable();
        let total = values.len();
        let input = values.iter().map(|n| format!("{n}\n")).collect::<String>();
        values.dedup();
        let n = values.len();
        let list = values.iter().map(u8::to_string).collect::<Vec<_>>();
        let (artifact, lesson, command) = match task {
            Task::Research => {
                check(total > n)?;
                (format!("{}\n",list.join("\n")),format!("Remove {} duplicate entries from {total} observations and retain {n} distinct values",total-n),"sort -nu")
            }
            Task::Code | Task::Test => {
                // Two representations with independent exhaustive compile-time checks.
                let code = if task == Task::Code {
                    format!(
                        "pub const fn member(x:u8)->bool {{ matches!(x,{}) }}",
                        list.join("|")
                    )
                } else {
                    format!("pub const fn member(x:u8)->bool {{ let a=[{}]; let mut lo=0; let mut hi=a.len(); while lo<hi {{ let m=(lo+hi)/2; if a[m]<x {{lo=m+1}}else{{hi=m}} }} lo<a.len() && a[lo]==x }}",list.join(","))
                };
                let table = (0..=255u8)
                    .map(|i| values.contains(&i).to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                let src=format!("{code}\nconst _: () = {{ let expected=[{table}]; let mut i=0; while i<256 {{assert!(member(i as u8)==expected[i]); i+=1;}} }};\n");
                let approach = if task == Task::Code {
                    "generated match"
                } else {
                    "binary search"
                };
                (src,format!("Use the {approach} for {n} distinct values after checking all 256 byte inputs"),"rustc --edition=2021 --crate-type=lib --emit=mir=- --crate-name local_check -")
            }
        };
        // Identical membership functions cannot earn twice through input permutations.
        let key = if task == Task::Research {
            format!("{n}/{total}")
        } else {
            list.join(",")
        };
        let id = digest(format!("{}:{key}", task.name()).as_bytes());
        Ok(Self {
            task,
            id,
            input,
            artifact,
            command,
            lesson,
        })
    }
    fn verify(&self, out: [Output; 2]) -> Result<String> {
        let [test, hash] = out;
        check(
            test.status == Some(0)
                && hash.status == Some(0)
                && test.stderr.is_empty()
                && hash.stderr.is_empty(),
        )?;
        check(hash.stdout == format!("{}  -\n", digest(self.artifact.as_bytes())).as_bytes())?;
        if self.task == Task::Research {
            check(test.stdout == self.artifact.as_bytes())?
        } else {
            check(test.stdout.windows(10).any(|s| s == b"fn member("))?
        }
        Ok(digest(&test.stdout))
    }
}

#[derive(Default)]
struct Output {
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    status: Option<i32>,
}
struct Group {
    children: Vec<Child>,
    pgid: i32,
}
impl Drop for Group {
    fn drop(&mut self) {
        // Until wait, at least one group member holds its ID. Never signal after reap.
        if !self.children.is_empty() {
            unsafe {
                killpg(self.pgid, 15);
                killpg(self.pgid, 9);
            }
            for child in &mut self.children {
                let _ = child.wait();
            }
        }
    }
}
fn nonblocking(fd: RawFd) -> Result<()> {
    // Linux F_GETFL / F_SETFL. These are parent pipe ends only.
    let flags = unsafe { fcntl(fd, 3) };
    check(flags >= 0 && unsafe { fcntl(fd, 4, flags | 0o4000) } == 0)
}
fn drain<R: Read>(source: &mut R, buf: &mut Vec<u8>, left: &mut usize) -> Result<bool> {
    let mut bytes = [0u8; 4096];
    match source.read(&mut bytes) {
        Ok(0) => Ok(true),
        Ok(n) => {
            check(n <= *left)?;
            *left -= n;
            buf.extend_from_slice(&bytes[..n]);
            Ok(false)
        }
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
            ) =>
        {
            Ok(false)
        }
        _ => Err(deny()),
    }
}
// Linux Landlock ABI 4. Allow ordinary temp files only in the new
// working directory. Deny links, devices and TCP bind/connect everywhere.
// Refuse kernels missing these rights.
#[cfg(not(target_os = "linux"))]
fn restrict_child(_work: i32) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "Linux Landlock/prctl isolation unavailable on this OS",
    ))
}

#[cfg(target_os = "linux")]
fn restrict_child(work: i32) -> io::Result<()> {
    const WRITE_RIGHTS: u64 = ((1 << 15) - 1) & !(1 | 4 | 8);
    let attr = [WRITE_RIGHTS, 3u64];
    // SAFETY: Linux 64-bit syscall ABI, immutable ruleset descriptor and
    // stack-local attribute buffer, called after fork before exec.
    unsafe {
        if prctl(38, 1usize, 0usize, 0usize, 0usize) != 0 {
            return Err(io::Error::last_os_error());
        }
        let fd = syscall(444, attr.as_ptr(), std::mem::size_of_val(&attr), 0usize);
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        #[repr(C, packed)]
        struct Beneath {
            rights: u64,
            fd: i32,
        }
        let allow = Beneath {
            rights: 2 | 16 | 32 | 128 | 256 | 16384,
            fd: work,
        };
        if syscall(445, fd, 1usize, &allow as *const Beneath, 0usize) != 0 {
            return Err(io::Error::last_os_error());
        }
        if syscall(446, fd, 0usize) != 0 {
            return Err(io::Error::last_os_error());
        }
        if close(fd as i32) != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}
impl Group {
    fn start(dir: &Dir, p: &Plan) -> Result<Self> {
        let mut group = Self {
            children: Vec::new(),
            pgid: 0,
        };
        for (program, args) in [
            (
                if p.task == Task::Research {
                    PathBuf::from(SORT)
                } else {
                    // Only the toolchain selected at build time, never a caller command or PATH.
                    let root = option_env!("RUSTUP_HOME").ok_or_else(deny)?;
                    let version = option_env!("RUSTUP_TOOLCHAIN").ok_or_else(deny)?;
                    Path::new(root)
                        .join("toolchains")
                        .join(version)
                        .join("bin/rustc")
                },
                p.command
                    .split_ascii_whitespace()
                    .skip(1)
                    .collect::<Vec<_>>(),
            ),
            (PathBuf::from(HASH), vec![]),
        ] {
            check(program.is_absolute() && program.canonicalize().is_ok_and(|v| v == program))?;
            let meta = program.metadata()?;
            check(
                meta.is_file()
                    && (meta.uid() == 0 || meta.uid() == unsafe { geteuid() })
                    && meta.mode() & 0o022 == 0,
            )?;
            let fd = dir.0.as_raw_fd();
            let mut cmd = Command::new(program);
            cmd.args(args)
                .env_clear()
                .env("LC_ALL", "C")
                .env("TMPDIR", ".")
                .process_group(group.pgid)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            // SAFETY: only async-signal-safe syscalls between fork and exec.
            unsafe {
                cmd.pre_exec(move || {
                    umask(0o077);
                    if fchdir(fd) != 0 {
                        return Err(io::Error::last_os_error());
                    }
                    #[cfg(target_os = "linux")]
                    for (resource, n) in [(0, 1), (1, 65536), (4, 0)] {
                        if setrlimit(resource, &Limit { soft: n, hard: n }) != 0 {
                            return Err(io::Error::last_os_error());
                        }
                    }
                    restrict_child(fd)
                });
            }
            let child = cmd.spawn().map_err(|_| deny())?;
            if group.children.is_empty() {
                group.pgid = child.id() as i32;
            }
            group.children.push(child);
            let c = group.children.last().ok_or_else(deny)?;
            nonblocking(c.stdin.as_ref().ok_or_else(deny)?.as_raw_fd())?;
            nonblocking(c.stdout.as_ref().ok_or_else(deny)?.as_raw_fd())?;
            nonblocking(c.stderr.as_ref().ok_or_else(deny)?.as_raw_fd())?;
        }
        Ok(group)
    }
    fn finish(
        &mut self,
        controller: &SeekingLoopController,
        status: &impl Fn() -> Option<Tick>,
        plan: &Plan,
    ) -> Result<Option<[Output; 2]>> {
        let mut output = [Output::default(), Output::default()];
        let source = if plan.task == Task::Research {
            &plan.input
        } else {
            &plan.artifact
        };
        let mut pending = [source.as_bytes(), plan.artifact.as_bytes()];
        let mut left = controller.policy.output_bytes;
        controller.group.store(self.pgid as u32, SeqCst);
        struct Clear<'a>(&'a AtomicU32);
        impl Drop for Clear<'_> {
            fn drop(&mut self) {
                self.0.store(0, SeqCst);
            }
        }
        let _guard = Clear(&controller.group);
        let mut ended = [false; 2];
        loop {
            if status().is_some() {
                return Ok(None);
            }
            for (i, c) in self.children.iter_mut().enumerate() {
                if let Some(stdin) = &mut c.stdin {
                    if !pending[i].is_empty() {
                        match stdin.write(pending[i]) {
                            Ok(n) => pending[i] = &pending[i][n..],
                            Err(e)
                                if matches!(
                                    e.kind(),
                                    io::ErrorKind::Interrupted | io::ErrorKind::WouldBlock
                                ) => {}
                            _ => return Err(deny()),
                        }
                    }
                    if pending[i].is_empty() && (i == 0 || ended[0]) {
                        c.stdin.take();
                    }
                }
                let out = &mut output[i];
                let a = drain(
                    c.stdout.as_mut().ok_or_else(deny)?,
                    &mut out.stdout,
                    &mut left,
                )?;
                let b = drain(
                    c.stderr.as_mut().ok_or_else(deny)?,
                    &mut out.stderr,
                    &mut left,
                )?;
                ended[i] = a && b;
            }
            if ended.iter().all(|x| *x) {
                // Both pipes must reach EOF. Retain every unreaped child on timeout.
                while let Some(c) = self.children.last_mut() {
                    let Some(exit) = c.try_wait()? else { break };
                    self.children.pop();
                    output[self.children.len()].status = exit.code();
                }
                if self.children.is_empty() {
                    return Ok(Some(output));
                }
            }
            std::thread::park_timeout(Duration::from_micros(400));
        }
    }
}
fn iso(ts: i64) -> Result<String> {
    check((0..253402300800).contains(&ts))?;
    let days = ts / 86400 + 719468;
    let era = days / 146097;
    let day = days % 146097;
    let year = (day - day / 1460 + day / 36524 - day / 146096) / 365;
    let doy = day - (365 * year + year / 4 - year / 100);
    let march = (5 * doy + 2) / 153;
    let d = doy - (153 * march + 2) / 5 + 1;
    let m = (march + 2) % 12 + 1;
    let y = era * 400 + year + i64::from(m <= 2);
    Ok(format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        ts / 3600 % 24,
        ts / 60 % 60,
        ts % 60
    ))
}

fn fingerprint(v: &str) -> bool {
    v.len() == 64
        && v.bytes()
            .all(|c| c.is_ascii_digit() || matches!(c, b'a'..=b'f'))
}
fn hash_object(m: &Map) -> String {
    digest(J::Object(m.clone()).to_json_string().as_bytes())
}
fn number(v: &J, key: &str) -> Result<i64> {
    v.get(key).and_then(J::as_i64).ok_or_else(deny)
}

/// Validate transport syntax independently of receipt binding. No public raw post API.
pub fn validate_proposal(v: &J) -> Result<()> {
    let mut m = v.as_obj().ok_or_else(deny)?.clone();
    check(
        m.len() == 9
            && field(v, "kind")? == "team_message"
            && field(v, "category")? == "proposal"
            && field(v, "sender")? == "augur-seeking"
            && field(v, "sender_role")? == "augur",
    )?;
    check(number(v, "seq")? > 0 && field(v, "ts_utc")? == iso(number(v, "ts_unix")?)?)?;
    let body = field(v, "body")?;
    check(
        allowed(body)
            && body.len() <= 2048
            && body.is_ascii()
            && body
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b" .".contains(&b)),
    )?;
    let (clean, secrets, network) = crate::bus_tap::scrub_bus_text(body);
    check(secrets == 0 && network == 0 && clean == body)?;
    crate::bus_tap::validate_clean_payload("proposal", body)?;
    let (lesson, id) = body.split_once(". Evidence ").ok_or_else(deny)?;
    let count = |s: &str| -> Result<u8> {
        let n = s.parse::<u8>().map_err(|_| deny())?;
        check((1..=64).contains(&n) && n.to_string() == s)?;
        Ok(n)
    };
    check(fingerprint(id))?;
    let fields = lesson.split(' ').collect::<Vec<_>>();
    match fields.as_slice() {
        ["Use", "the", "generated", "match", "for", n, "distinct", "values", "after", "checking", "all", "256", "byte", "inputs"]
        | ["Use", "the", "binary", "search", "for", n, "distinct", "values", "after", "checking", "all", "256", "byte", "inputs"] =>
        {
            count(n)?;
        }
        ["Remove", n, "duplicate", "entries", "from", total, "observations", "and", "retain", k, "distinct", "values"] => {
            check(count(n)? + count(k)? == count(total)?)?
        }
        _ => return Err(deny()),
    }
    let key = m.remove("event_id").ok_or_else(deny)?;
    check(key.as_str() == Some(&hash_object(&m)[..16]))
}

fn proposal(plan: &Plan, proof: &str, seq: i64, ts: i64) -> Result<J> {
    let mut map = Map::from([
        ("kind".into(), text("team_message")),
        ("sender".into(), text("augur-seeking")),
        ("sender_role".into(), text("augur")),
        ("category".into(), text("proposal")),
        (
            "body".into(),
            text(&format!("{}. Evidence {proof}", plan.lesson)),
        ),
        ("seq".into(), J::Int(seq)),
        ("ts_unix".into(), J::Int(ts)),
        ("ts_utc".into(), text(&iso(ts)?)),
    ]);
    map.insert("event_id".into(), text(&hash_object(&map)[..16]));
    let v = J::Object(map);
    validate_proposal(&v)?;
    Ok(v)
}

// The progression ledger is authoritative. The board is a deterministic,
// recoverable prefix projection with no independent caller-supplied messages.
#[derive(Default)]
struct History {
    ledger: String,
    board: String,
    published: usize,
    seen: BTreeSet<String>,
    times: Vec<u64>,
    head: Option<String>,
}
impl History {
    fn quota(&self, ts: u64) -> Result<()> {
        check(self.times.len() < 128 && self.times.last().is_none_or(|t| *t <= ts))?;
        check(self.times.iter().filter(|t| ts - **t < 60).count() < 5)
    }
    fn add(&mut self, plan: &Plan, output: &str, ts: u64) -> Result<J> {
        self.quota(ts)?;
        check(fingerprint(output) && self.seen.insert(plan.id.clone()))?;
        let seq = self.seen.len() as i64;
        let verifier = if plan.task == Task::Research {
            "local:sort-unique+sha256"
        } else {
            "local:rustc-const+sha256"
        };
        let receipt = Map::from([
            ("task".into(), text(plan.task.name())),
            ("input".into(), text(&plan.input)),
            ("artifact".into(), text(&plan.artifact)),
            (
                "artifact_sha256".into(),
                text(&digest(plan.artifact.as_bytes())),
            ),
            ("command".into(), text(plan.command)),
            ("exit_code".into(), J::Int(0)),
            ("stdout_sha256".into(), text(output)),
            ("stderr_sha256".into(), text(&digest(b""))),
            ("check_command".into(), text("sha256sum")),
            ("check_exit_code".into(), J::Int(0)),
            (
                "check_stdout_sha256".into(),
                text(&digest(
                    format!("{}  -\n", digest(plan.artifact.as_bytes())).as_bytes(),
                )),
            ),
        ]);
        let proof = hash_object(&receipt);
        let event = proposal(plan, &proof, seq, ts as i64)?;
        let details = J::Object(Map::from([
            ("domain".into(), text(plan.task.domain())),
            ("lesson".into(), text(&plan.lesson)),
            ("receipt".into(), J::Object(receipt)),
            ("ts_unix".into(), J::Int(ts as i64)),
        ]));
        let mut row = Map::from([
            ("schema_version".into(), text("augur.progression/1")),
            ("seq".into(), J::Int(seq)),
            (
                "prev_hash".into(),
                text(self.head.as_deref().unwrap_or(&"0".repeat(64))),
            ),
            ("event_type".into(), text("task_confirmed")),
            ("event_id".into(), text(&format!("seeking-{}", plan.id))),
            ("xp_awarded".into(), J::Int(25)),
            ("evidence_sha256".into(), text(&proof)),
            ("verifier_id".into(), text(verifier)),
            ("ts_utc".into(), text(&iso(ts as i64)?)),
            ("details".into(), details),
        ]);
        let head = hash_object(&row);
        row.insert("entry_hash".into(), text(&head));
        self.head = Some(head);
        self.times.push(ts);
        self.ledger.push_str(&J::Object(row).to_json_string());
        self.ledger.push('\n');
        self.board.push_str(&event.to_json_string());
        self.board.push('\n');
        Ok(event)
    }
    fn read(dir: &Dir, status: &impl Fn() -> Option<Tick>) -> Result<Option<Self>> {
        let mut h = Self::default();
        let raw = dir.read(LEDGER, MAX_LOG)?.unwrap_or_default();
        let ledger = std::str::from_utf8(&raw).map_err(|_| deny())?;
        for line in ledger.lines() {
            if status().is_some() {
                return Ok(None);
            }
            check(line.len() <= 16384)?;
            let j = strict_json_parse(line).map_err(|_| deny())?;
            let details = j.get("details").ok_or_else(deny)?;
            let receipt = details.get("receipt").ok_or_else(deny)?;
            let task = match field(receipt, "task")? {
                "lookup" => Task::Code,
                "membership" => Task::Test,
                "duplicates" => Task::Research,
                _ => return Err(deny()),
            };
            let p = Plan::make(task, field(receipt, "input")?.as_bytes())?;
            let ts = number(details, "ts_unix")?.try_into().map_err(|_| deny())?;
            h.add(&p, field(receipt, "stdout_sha256")?, ts)?;
        }
        check(h.ledger == ledger)?;
        let board = dir.read(OUTBOX, MAX_LOG)?.unwrap_or_default();
        check(
            (board.is_empty() || board.ends_with(b"\n")) && h.board.as_bytes().starts_with(&board),
        )?;
        h.published = board.len();
        Ok(Some(h))
    }
    fn flush_board(&self, dir: &Dir) -> Result<()> {
        if self.published != self.board.len() {
            dir.replace(OUTBOX, self.board.as_bytes(), self.published, &|| None)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn child_boundary() {
        let base = std::env::temp_dir().join(format!("seek-guard-{}", std::process::id()));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&base)
            .unwrap();
        let sandbox = Dir::private(&base).unwrap();
        let work = Workspace::new(&sandbox).unwrap();
        let fd = work.dir.0.as_raw_fd();
        let mut cmd = Command::new("/usr/bin/touch");
        cmd.env_clear()
            .arg(base.join("outside"))
            .stderr(Stdio::null());
        unsafe {
            cmd.pre_exec(move || restrict_child(fd));
        }
        assert!(!cmd.status().unwrap().success());
        assert!(!base.join("outside").exists());
        drop(work);
        std::fs::remove_dir(base).unwrap();
    }
    #[test]
    fn quota_boundary() {
        let h = History {
            times: vec![100; 5],
            ..History::default()
        };
        assert!(h.quota(99).is_err());
        assert!(h.quota(159).is_err());
        assert!(h.quota(160).is_ok());
    }
    #[test]
    fn unverified() {
        let plan = Plan::make(Task::Research, b"1 1 4").unwrap();
        let valid = || {
            [
                Output {
                    stdout: b"1\n4\n".to_vec(),
                    status: Some(0),
                    ..Output::default()
                },
                Output {
                    stdout: format!("{}  -\n", digest(b"1\n4\n")).into_bytes(),
                    status: Some(0),
                    ..Output::default()
                },
            ]
        };
        assert!(plan.verify(valid()).is_ok());
        let mut out = valid();
        out[0].status = Some(1);
        assert!(plan.verify(out).is_err());
        let mut out = valid();
        out[0].stdout.clear();
        assert!(plan.verify(out).is_err());
        let mut out = valid();
        out[1].stdout.clear();
        assert!(plan.verify(out).is_err());
        let mut out = valid();
        out[1].stderr.push(1);
        assert!(plan.verify(out).is_err());
    }
}

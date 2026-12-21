// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
//! Bounded, one-shot expert RPC. One authenticated branch per peer per layer.
use crate::{constant_time_eq, hmac_sha256_hex, multi_moe::*, sha256_hex, MoeMmapError};
use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    io::{self, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Mutex,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
type Io<T> = io::Result<T>;
fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "invalid mesh frame or configuration",
    )
}
fn require(ok: bool) -> Io<()> {
    if ok {
        Ok(())
    } else {
        Err(invalid())
    }
}
pub fn allowed(a: SocketAddr) -> bool {
    match a {
        SocketAddr::V4(v) => {
            let ip = v.ip().octets();
            ip == [127, 0, 0, 1]
                || (matches!(ip, [100, 64..=127, _, _])
                    && !matches!(ip, [100, 64, 0, 0] | [100, 127, 255, 255]))
        }
        _ => false,
    }
}
pub fn endpoint(raw: &str) -> Io<SocketAddr> {
    let a: SocketAddr = raw.parse().map_err(|_| invalid())?;
    require(allowed(a) && a.port() != 0)?;
    Ok(a)
}
fn key() -> Io<Vec<u8>> {
    let k = std::env::var("AUGUR_MESH_KEY")
        .map_err(|_| invalid())?
        .into_bytes();
    require((32..=256).contains(&k.len()))?;
    Ok(k)
}
pub fn bank(kind: &str, sums: &BTreeMap<String, String>) -> String {
    sha256_hex(format!("{kind}|{sums:?}").as_bytes())
}
const WIDTH: usize = 16384;
const K: usize = 16;
struct Wire(TcpStream, Instant);
impl Wire {
    fn remaining(&self) -> Io<Duration> {
        self.1
            .checked_duration_since(Instant::now())
            .filter(|t| !t.is_zero())
            .ok_or_else(|| io::ErrorKind::TimedOut.into())
    }
    fn read(&mut self, n: usize) -> Io<Vec<u8>> {
        let mut v = vec![0; n];
        let mut buf = &mut v[..];
        while !buf.is_empty() {
            self.0.set_read_timeout(Some(self.remaining()?))?;
            let got = self.0.read(buf)?;
            require(got > 0)?;
            buf = &mut buf[got..];
        }
        Ok(v)
    }
    fn write(&mut self, mut b: &[u8]) -> Io<()> {
        while !b.is_empty() {
            self.0.set_write_timeout(Some(self.remaining()?))?;
            let n = self.0.write(b)?;
            require(n > 0)?;
            b = &b[n..];
        }
        Ok(())
    }
    fn word(&mut self) -> Io<usize> {
        Ok(u32::from_le_bytes(self.read(4)?.try_into().unwrap()) as usize)
    }
    fn vector(&mut self, n: usize) -> Io<Vec<f32>> {
        require((1..=WIDTH).contains(&n))?;
        self.read(n * 4)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| {
                let v = f32::from_le_bytes(*c);
                require(v.is_finite())?;
                Ok(v)
            })
            .collect()
    }
}
fn encode(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
const MAGIC: &[u8; 4] = b"AM02";
const WINDOW: u64 = 30;
const REPLAY_CAP: usize = 65536;
const WORKERS: usize = 4;
type Stamp = [u8; 24];

fn now() -> Io<u64> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .map_err(|_| invalid())
}

// Wire v2 authenticates the timestamp, OS nonce and exact branch. The tag
// doubles as the request ID in each response signature.
fn mac(key: &[u8], bank: &str, l: usize, ids: &[usize], hash: &str, stamp: &Stamp) -> String {
    let mut payload = format!("augur.branch/2|{bank}|{l}|{ids:?}|{hash}|").into_bytes();
    payload.extend_from_slice(stamp);
    hmac_sha256_hex(key, &payload)
}

fn tag(key: &[u8], bank: &str, l: usize, ids: &[usize], hash: &str) -> Option<(Stamp, String)> {
    let mut stamp = [0; 24];
    stamp[..8].copy_from_slice(&now().ok()?.to_le_bytes());
    std::fs::File::open("/dev/urandom")
        .ok()?
        .read_exact(&mut stamp[8..])
        .ok()?;
    Some((stamp, mac(key, bank, l, ids, hash, &stamp)))
}

#[derive(Default)]
struct Replay {
    latest: u64,
    ordered: BTreeSet<(u64, [u8; 16])>,
    seen: HashSet<[u8; 16]>,
}

impl Replay {
    // Called only after HMAC verification. Never evict a still-valid nonce
    // under pressure or reopen an expired interval on a clock correction.
    fn admit(&mut self, stamp: &Stamp, current: u64) -> Io<()> {
        self.latest = self.latest.max(current);
        let ts = u64::from_le_bytes(stamp[..8].try_into().unwrap());
        require(ts.abs_diff(self.latest) <= WINDOW)?;
        let nonce: [u8; 16] = stamp[8..].try_into().unwrap();
        while let Some(&(t, old)) = self.ordered.first() {
            if t >= self.latest.saturating_sub(WINDOW) {
                break;
            }
            self.ordered.pop_first();
            self.seen.remove(&old);
        }
        require(self.seen.len() < REPLAY_CAP && self.seen.insert(nonce))?;
        self.ordered.insert((ts, nonce));
        Ok(())
    }
}

struct Branch<'a> {
    bank: &'a str,
    layer: usize,
    request_id: &'a str,
    input: &'a str,
}
impl Branch<'_> {
    fn response(&self, key: &[u8], id: usize, y: Vec<f32>, ms: u64) -> RemoteExpertResponse {
        RemoteExpertResponse::sign_for_peer(
            self.request_id,
            "node",
            "expert",
            self.bank,
            self.layer,
            id,
            1,
            1.,
            self.input,
            "mesh",
            key,
            y,
            ms,
        )
    }
}
pub struct Server {
    listener: TcpListener,
    replay: Mutex<Replay>,
    key: Vec<u8>,
    bank: String,
    width: usize,
    layers: usize,
    experts: usize,
}
impl Server {
    pub fn bind(
        addr: SocketAddr,
        bank: String,
        width: usize,
        layers: usize,
        experts: usize,
    ) -> Io<Self> {
        require(allowed(addr) && (1..=WIDTH).contains(&width))?;
        let key = key()?;
        Ok(Self {
            listener: TcpListener::bind(addr)?,
            replay: Mutex::default(),
            key,
            bank,
            width,
            layers,
            experts,
        })
    }
    pub fn address(&self) -> Io<SocketAddr> {
        self.listener.local_addr()
    }
    #[cfg(test)]
    fn handle(
        &self,
        s: TcpStream,
        compute: &mut impl FnMut(usize, usize, &[f32]) -> Io<Vec<f32>>,
    ) -> Io<()> {
        require(allowed(s.peer_addr()?))?;
        self.handle_wire(Wire(s, Instant::now() + Duration::from_secs(2)), compute)
    }
    fn handle_wire(
        &self,
        mut w: Wire,
        compute: &mut impl FnMut(usize, usize, &[f32]) -> Io<Vec<f32>>,
    ) -> Io<()> {
        require(w.read(4)? == MAGIC)?;
        let layer = w.word()?;
        let count = w.word()?;
        let width = w.word()?;
        require(layer < self.layers && (1..=K).contains(&count) && width == self.width)?;
        let mut ids = Vec::new();
        for _ in 0..count {
            let id = w.word()?;
            require(id < self.experts && !ids.contains(&id))?;
            ids.push(id);
        }
        let x = w.vector(width)?;
        let input = hash_f32_slice(&x);
        let stamp: Stamp = w.read(24)?.try_into().unwrap();
        let received = w.read(64)?;
        let expected = mac(&self.key, &self.bank, layer, &ids, &input, &stamp);
        require(constant_time_eq(
            &expected,
            std::str::from_utf8(&received).map_err(|_| invalid())?,
        ))?;
        self.replay
            .lock()
            .map_err(|_| invalid())?
            .admit(&stamp, now()?)?;
        let branch = Branch {
            bank: &self.bank,
            layer,
            request_id: &expected,
            input: &input,
        };
        for &id in &ids {
            w.remaining()?;
            let y = compute(layer, id, &x)?;
            require(y.len() == width && y.iter().all(|v| v.is_finite()))?;
            let r = branch.response(&self.key, id, y, 0);
            w.write(&[encode(&r.output), r.hmac_sha256_hex.into_bytes()].concat())?;
        }
        Ok(())
    }
    pub fn serve(
        &self,
        compute: impl FnMut(usize, usize, &[f32]) -> Io<Vec<f32>> + Send,
    ) -> Io<()> {
        self.serve_incoming(self.listener.incoming(), compute)
    }

    fn serve_incoming(
        &self,
        incoming: impl Iterator<Item = Io<TcpStream>>,
        compute: impl FnMut(usize, usize, &[f32]) -> Io<Vec<f32>> + Send,
    ) -> Io<()> {
        // Only computation holds this lock. The mmap admission check budgets
        // one active pack. Slow readers and writers never occupy that slot.
        let compute = Mutex::new(compute);
        let (tx, rx) = std::sync::mpsc::sync_channel::<Wire>(WORKERS);
        let rx = Mutex::new(rx);
        std::thread::scope(|scope| {
            for _ in 0..WORKERS {
                std::thread::Builder::new().spawn_scoped(scope, || loop {
                    let job = rx.lock().unwrap().recv();
                    let Ok(wire) = job else { break };
                    let deadline = wire.1;
                    let _ = self.handle_wire(wire, &mut |layer, id, x| {
                        let mut run = compute.lock().map_err(|_| invalid())?;
                        require(Instant::now() < deadline)?;
                        run(layer, id, x)
                    });
                })?;
            }
            for stream in incoming {
                let s = match stream {
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    result => result?,
                };
                if s.peer_addr().is_ok_and(allowed) {
                    // Saturation closes the excess socket for prompt fallback.
                    let _ = tx.try_send(Wire(s, Instant::now() + Duration::from_secs(2)));
                }
            }
            drop(tx);
            Ok(())
        })
    }
}
const COOLDOWN: Duration = Duration::from_secs(5);

#[derive(Debug, Default)]
struct PeerState {
    failed: Option<Instant>,
    hits: u64,
    misses: u64,
    skipped: u64,
    latency_us: u64,
}

impl PeerState {
    fn cooling(&self) -> bool {
        self.failed.is_some_and(|t| t.elapsed() < COOLDOWN)
    }
}

/// Ordered like the configured endpoints. Never exposes credentials or addresses.
#[derive(Debug, Clone)]
pub struct PeerHealth {
    pub healthy: bool,
    pub cooldown: bool,
    pub hits: u64,
    pub misses: u64,
    pub skipped: u64,
    pub latency_us: u64,
}

#[derive(Debug)]
pub struct Mesh {
    key: Secret,
    peers: Vec<PeerDeviceEndpoint>,
    states: Vec<Mutex<PeerState>>,
    next: AtomicUsize,
}
struct Secret(Vec<u8>);
impl std::fmt::Debug for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("[private]")
    }
}
impl Mesh {
    pub fn configured(
        kind: &str,
        sums: &BTreeMap<String, String>,
        layers: usize,
        experts: usize,
    ) -> Option<Self> {
        let raw = std::env::var(format!("AUGUR_{}_PEERS", kind.split('_').next()?)).ok()?;
        let ms = std::env::var("AUGUR_MAX_RTT_MS")
            .unwrap_or_else(|_| "20".into())
            .parse()
            .ok()?;
        if !(1..=250).contains(&ms) {
            return None;
        }
        let digest = bank(kind, sums);
        let mut peers = vec![];
        let mut addresses = HashSet::new();
        for addr in raw.split(',') {
            let addr = endpoint(addr).ok()?;
            if peers.len() >= K || !addresses.insert(addr) {
                return None;
            }
            peers.push(PeerDeviceEndpoint {
                peer_id: "node".into(),
                node_kind: PeerNodeKind::ServerHost,
                mesh_addr: addr.to_string(),
                bank_id: "expert".into(),
                family: if kind.starts_with("GEMMA") {
                    MoeModelFamily::Gemma4_26bA4b
                } else {
                    MoeModelFamily::CustomSpecialistLoraMoe
                },
                pinned_bank_sha256_hex: digest.clone(),
                expected_signer_key_id: "mesh".into(),
                max_rtt_ms: ms,
                layer_count: layers,
                expert_count: experts,
                routing_policy: RemoteRoutingPolicy::DeterministicFallback,
            });
        }
        Some(Self {
            key: Secret(key().ok()?),
            states: (0..peers.len()).map(|_| Mutex::default()).collect(),
            peers,
            next: AtomicUsize::new(0),
        })
    }
    pub fn health(&self) -> Vec<PeerHealth> {
        self.states
            .iter()
            .map(|state| {
                let s = state.lock().unwrap();
                PeerHealth {
                    healthy: s.hits > 0 && s.failed.is_none(),
                    cooldown: s.cooling(),
                    hits: s.hits,
                    misses: s.misses,
                    skipped: s.skipped,
                    latency_us: s.latency_us,
                }
            })
            .collect()
    }

    fn attempt(
        &self,
        index: usize,
        layer: usize,
        ids: &[usize],
        x: &[f32],
    ) -> Io<Vec<RemoteExpertResponse>> {
        let state = &self.states[index];
        {
            let mut s = state.lock().unwrap();
            if s.cooling() {
                s.skipped += ids.len() as u64;
                return Err(io::ErrorKind::WouldBlock.into());
            }
        }
        let start = Instant::now();
        let result = self.exchange(&self.peers[index], layer, ids, x);
        let mut s = state.lock().unwrap();
        s.latency_us = start.elapsed().as_micros() as u64;
        if result.is_ok() {
            s.hits += ids.len() as u64;
            s.failed = None;
        } else {
            s.misses += ids.len() as u64;
            s.failed = Some(Instant::now());
        }
        result
    }

    fn exchange(
        &self,
        p: &PeerDeviceEndpoint,
        l: usize,
        ids: &[usize],
        x: &[f32],
    ) -> Io<Vec<RemoteExpertResponse>> {
        let start = Instant::now();
        let limit = Duration::from_millis(p.max_rtt_ms);
        let addr = endpoint(&p.mesh_addr)?;
        let mut w = Wire(TcpStream::connect_timeout(&addr, limit)?, start + limit);
        w.0.set_nodelay(true)?;
        let input = hash_f32_slice(x);
        let (stamp, request_id) =
            tag(&self.key.0, &p.pinned_bank_sha256_hex, l, ids, &input).ok_or_else(invalid)?;
        let b = Branch {
            bank: &p.pinned_bank_sha256_hex,
            layer: l,
            request_id: &request_id,
            input: &input,
        };
        let mut data = MAGIC.to_vec();
        data.extend(
            [l, ids.len(), x.len()]
                .iter()
                .chain(ids)
                .flat_map(|&v| (v as u32).to_le_bytes()),
        );
        data.extend(encode(x));
        data.extend(stamp);
        data.extend(request_id.bytes());
        w.write(&data)?;
        let mut out = vec![];
        for &id in ids {
            let y = w.vector(x.len())?;
            let sig = w.read(64)?;
            let r = b.response(&self.key.0, id, y, start.elapsed().as_millis() as u64);
            require(constant_time_eq(
                &r.hmac_sha256_hex,
                std::str::from_utf8(&sig).map_err(|_| invalid())?,
            ))?;
            out.push(r);
        }
        require(start.elapsed() <= limit)?;
        Ok(out)
    }
    pub fn dispatch(&self, l: usize, sel: &[(usize, f32)], x: &[f32]) -> Vec<Option<Vec<f32>>> {
        let n = sel.len();
        if !(1..=K).contains(&n) || !(1..=WIDTH).contains(&x.len()) {
            return vec![];
        }
        let mut out = vec![None; n];
        if l >= self.peers[0].layer_count
            || l > u32::MAX as usize
            || sel.iter().enumerate().any(|(i, &(id, _))| {
                id >= self.peers[0].expert_count
                    || id > u32::MAX as usize
                    || sel[..i].iter().any(|s| s.0 == id)
            })
            || x.iter().any(|v| !v.is_finite())
        {
            return out;
        }
        // Batch by endpoint, preserving rank even if a whole branch fails.
        // Sleeping peers never extend the configured deadline for other peers.
        let first = self.next.fetch_add(1, Ordering::Relaxed) % self.peers.len();
        let stride = self.peers.len();
        std::thread::scope(|scope| {
            let mut jobs = Vec::new();
            for offset in 0..n.min(stride) {
                let index = (first + offset) % stride;
                {
                    let mut state = self.states[index].lock().unwrap();
                    if state.cooling() {
                        state.skipped += (n - offset).div_ceil(stride) as u64;
                        continue;
                    }
                }
                let run = move || {
                    let ids: Vec<_> = sel[offset..].iter().step_by(stride).map(|s| s.0).collect();
                    self.attempt(index, l, &ids, x)
                };
                if n.min(stride) == 1 {
                    if let Ok(branch) = run() {
                        for (slot, r) in out.iter_mut().zip(branch) {
                            *slot = Some(r.output);
                        }
                    }
                } else if let Ok(job) = std::thread::Builder::new().spawn_scoped(scope, run) {
                    jobs.push((offset, job));
                }
            }
            for (offset, job) in jobs {
                if let Ok(Ok(branch)) = job.join() {
                    for (slot, r) in out[offset..].iter_mut().step_by(stride).zip(branch) {
                        *slot = Some(r.output);
                    }
                }
            }
        });
        out
    }
}
impl RemoteMeshExpertClient for Mesh {
    fn dispatch_expert(
        &self,
        p: &PeerDeviceEndpoint,
        r: &RemoteExpertRequest,
    ) -> crate::Result<RemoteExpertResponse> {
        let err = || MoeMmapError::security("mesh_unavailable", "invalid or unavailable peer");
        let index = self
            .peers
            .iter()
            .position(|peer| peer == p)
            .ok_or_else(err)?;
        if r.hidden.is_empty()
            || r.hidden.iter().any(|v| !v.is_finite())
            || r.layer > u32::MAX as usize
            || r.expert_id > u32::MAX as usize
            || r.layer >= p.layer_count
            || r.expert_id >= p.expert_count
            || r.pinned_bank_sha256_hex != p.pinned_bank_sha256_hex
            || r.bank_id != p.bank_id
            || r.top_k != 1
            || r.weight != 1.
            || r.hidden.len() > WIDTH
            || hash_f32_slice(&r.hidden) != r.input_sha256_hex
        {
            return Err(err());
        }
        // Preserve the local trait's authenticated request ID. It never
        // crosses the socket: exchange signs and verifies a fresh wire ID.
        let local = hmac_sha256_hex(
            &self.key.0,
            format!(
                "augur.branch/1|{}|{}|[{}]|{}",
                r.pinned_bank_sha256_hex, r.layer, r.expert_id, r.input_sha256_hex
            )
            .as_bytes(),
        );
        if !constant_time_eq(&r.request_id, &local) {
            return Err(err());
        }
        let reply = self
            .attempt(index, r.layer, &[r.expert_id], &r.hidden)
            .map_err(|_| err())?
            .pop()
            .ok_or_else(err)?;
        Ok(Branch {
            bank: &p.pinned_bank_sha256_hex,
            layer: r.layer,
            request_id: &r.request_id,
            input: &r.input_sha256_hex,
        }
        .response(&self.key.0, r.expert_id, reply.output, reply.rtt_ms))
    }
}

/// Process-wide, irreversible limit for the dedicated peer process only.
pub fn peer_options() -> Io<(SocketAddr, std::path::PathBuf, usize)> {
    let args: Vec<_> = std::env::args().skip(2).collect();
    require(
        args.len() == 6
            && args[0] == "--bind"
            && args[2] == "--bundle"
            && args[4] == "--max-ram-mb",
    )?;
    let mb: usize = args[5].parse().map_err(|_| invalid())?;
    require((64..=32768).contains(&mb))?;
    let addr = endpoint(&args[1])?;
    key()?;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        unsafe extern "C" {
            fn setrlimit(resource: i32, limit: *const [usize; 2]) -> i32;
        }
        let bytes = mb.checked_mul(1 << 20).ok_or_else(invalid)?;
        // Linux RLIMIT_AS includes file-backed mappings, stacks and heap.
        if unsafe { setrlimit(9, &[bytes, bytes]) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok((addr, args[3].clone().into(), bytes))
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    Err(invalid())
}

/// Refuse the bank before accepting work if even one active pack plus
/// computation scratch cannot fit alongside already loaded metadata.
pub fn admit(limit: usize, pack: usize) -> Io<()> {
    let status = std::fs::read_to_string("/proc/self/status")?;
    let kb = status
        .lines()
        .find_map(|s| s.strip_prefix("VmSize:"))
        .and_then(|v| v.split_whitespace().next()?.parse::<usize>().ok())
        .ok_or_else(invalid)?;
    let needed = kb
        .saturating_mul(1024)
        .saturating_add(pack)
        .saturating_add(32 << 20);
    require(needed <= limit)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Server {
        Server {
            listener: TcpListener::bind("127.0.0.1:0").unwrap(),
            replay: Mutex::default(),
            bank: bank("GPT", &BTreeMap::new()),
            key: vec![7; 32],
            width: 2,
            layers: 3,
            experts: 4,
        }
    }

    fn signed_frame(s: &Server, x: &[f32]) -> Vec<u8> {
        let mut frame = MAGIC.to_vec();
        frame.extend([1u32, 1, 2, 1].iter().flat_map(|v| v.to_le_bytes()));
        frame.extend(encode(x));
        let (stamp, signature) = tag(&s.key, &s.bank, 1, &[1], &hash_f32_slice(x)).unwrap();
        frame.extend(stamp);
        frame.extend(signature.bytes());
        frame
    }

    #[test]
    fn fresh_request_reply_binding_and_replay_rejection() {
        let node = fixture();
        let a = signed_frame(&node, &[1., 2.]);
        let b = signed_frame(&node, &[1., 2.]);
        assert_ne!(&a[36..52], &b[36..52]);
        assert_ne!(&a[52..], &b[52..]);
        let mut replies = Vec::new();
        let mut calls = 0;
        for (frame, accepted) in [(&a, true), (&a, false), (&b, true)] {
            let mut socket = TcpStream::connect(node.address().unwrap()).unwrap();
            socket.write_all(frame).unwrap();
            let res = node.handle(node.listener.accept().unwrap().0, &mut |_, _, x| {
                calls += 1;
                Ok(x.to_vec())
            });
            assert_eq!(res.is_ok(), accepted);
            let mut reply = Vec::new();
            socket.read_to_end(&mut reply).unwrap();
            if accepted {
                assert_eq!(reply.len(), 72);
                replies.push(reply);
            } else {
                assert!(reply.is_empty());
            }
        }
        assert_eq!(calls, 2);
        assert_ne!(replies[0], replies[1]);
    }

    #[test]
    fn timestamp_window_and_cache_capacity() {
        let stamp = |t: u64, nonce: u128| {
            let mut bytes = [0; 24];
            bytes[..8].copy_from_slice(&t.to_le_bytes());
            bytes[8..].copy_from_slice(&nonce.to_le_bytes());
            bytes
        };
        let mut replay = Replay::default();
        assert!(replay.admit(&stamp(99 - WINDOW, 0), 100).is_err());
        assert!(replay.admit(&stamp(101 + WINDOW, 0), 100).is_err());
        replay.admit(&stamp(100 - WINDOW, 0), 100).unwrap();
        assert!(replay.admit(&stamp(100 + WINDOW, 0), 100).is_err());
        for i in 1..REPLAY_CAP {
            replay.admit(&stamp(100, i as u128), 100).unwrap();
        }
        assert!(replay.admit(&stamp(100, u128::MAX), 100).is_err());
        assert_eq!(replay.ordered.len(), REPLAY_CAP);
        replay
            .admit(&stamp(101 + WINDOW, u128::MAX), 101 + WINDOW)
            .unwrap();
        assert_eq!(replay.seen.len(), 1);
        assert!(replay.admit(&stamp(100, 1), 100).is_err());
    }

    #[test]
    fn stalled_connection_does_not_block_second_client() {
        let node = fixture();
        let addr = node.address().unwrap();
        let mut slow = TcpStream::connect(addr).unwrap();
        slow.write_all(b"A").unwrap();
        std::thread::scope(|scope| {
            let server = scope.spawn(|| {
                node.serve_incoming(node.listener.incoming().take(2), |_, _, x| Ok(x.to_vec()))
            });
            let mut fast = TcpStream::connect(addr).unwrap();
            fast.set_read_timeout(Some(Duration::from_secs(1))).unwrap();
            fast.write_all(&signed_frame(&node, &[1., 2.])).unwrap();
            fast.read_exact(&mut [0; 72]).unwrap();
            drop(slow);
            server.join().unwrap().unwrap();
        });
    }

    fn listener() -> Server {
        Server::bind(
            "127.0.0.1:0".parse().unwrap(),
            bank("GPT", &BTreeMap::new()),
            2,
            3,
            4,
        )
        .unwrap()
    }
    fn client(nodes: &[&Server], ms: u64) -> Mesh {
        std::env::set_var(
            "AUGUR_GPT_PEERS",
            nodes
                .iter()
                .map(|n| n.address().unwrap().to_string())
                .collect::<Vec<_>>()
                .join(","),
        );
        std::env::set_var("AUGUR_MAX_RTT_MS", ms.to_string());
        Mesh::configured("GPT", &BTreeMap::new(), 3, 4).unwrap()
    }
    #[test]
    fn real_wire() {
        std::env::set_var("AUGUR_MESH_KEY", "x".repeat(32));
        for bad in [
            "0.0.0.0:1",
            concat!("127.0", ".0.2:1"),
            concat!("100.63", ".255.255:1"),
            concat!("100.64", ".0.0:1"),
            concat!("100.127", ".255.255:1"),
            concat!("100.128", ".0.0:1"),
            "[::1]:1",
            concat!("8.8", ".8.8:1"),
        ] {
            assert!(endpoint(bad).is_err());
        }
        for good in [concat!("100.64", ".0.1:1"), concat!("100.127", ".255.254:1"), "127.0.0.1:1"] {
            endpoint(good).unwrap();
        }
        std::env::set_var("AUGUR_GPT_PEERS", "127.0.0.1:9000,127.0.0.1:09000");
        assert_eq!(
            endpoint("127.0.0.1:09000").unwrap(),
            endpoint("127.0.0.1:9000").unwrap()
        );
        assert!(Mesh::configured("GPT", &BTreeMap::new(), 3, 4).is_none());
        let a = listener();
        let b = listener();
        let mesh = client(&[&a, &b], 250);
        let sel = [(1, 0.3), (2, 0.7)];
        let x = [1., 2.];
        let expect = vec![Some(vec![2., 3.]), Some(vec![3., 4.])];
        let barrier = std::sync::Barrier::new(2);
        std::thread::scope(|s| {
            for node in [&a, &b] {
                let barrier = &barrier;
                s.spawn(move || {
                    node.handle(node.listener.accept().unwrap().0, &mut |l, id, x| {
                        assert_eq!(l, 2);
                        barrier.wait();
                        Ok(x.iter().map(|v| v + id as f32).collect())
                    })
                    .unwrap()
                });
            }
            assert_eq!(mesh.dispatch(2, &sel, &x), expect);
        });
        // Change one field at a time after signing a valid request.
        for index in [0, 4, 16, 20, 28, 36, 52] {
            let mut frame = signed_frame(&a, &x);
            frame[index] ^= 1;
            let mut s = TcpStream::connect(a.address().unwrap()).unwrap();
            s.write_all(&frame).unwrap();
            assert!(a
                .handle(a.listener.accept().unwrap().0, &mut |_, _, _| panic!(
                    "accepted tamper"
                ))
                .is_err());
        }
        let mesh = client(&[&a], 30);
        let ready = std::sync::Barrier::new(2);
        std::thread::scope(|s| {
            s.spawn(|| {
                let (mut con, _) = a.listener.accept().unwrap();
                let mut buf = [0; 116];
                con.read_exact(&mut buf).unwrap();
                std::thread::sleep(Duration::from_millis(55));
                drop(con);
                ready.wait();
                let mut seen = vec![];
                a.handle(a.listener.accept().unwrap().0, &mut |_, id, x| {
                    seen.push(id);
                    Ok(x.iter().map(|v| v + id as f32).collect())
                })
                .unwrap();
                assert_eq!(seen, [1, 2]);
            });
            assert_eq!(mesh.dispatch(2, &sel[..1], &x), [None]);
            assert_eq!(mesh.dispatch(2, &sel, &x), [None, None]);
            let h = &mesh.health()[0];
            assert!(h.cooldown && !h.healthy && h.latency_us > 0);
            assert_eq!((h.misses, h.skipped), (1, 2));
            ready.wait();
            mesh.states[0].lock().unwrap().failed = Some(Instant::now() - COOLDOWN);
            assert_eq!(mesh.dispatch(2, &sel, &x), expect);
            assert!(mesh.health()[0].healthy);
        });
        let mesh = client(&[&b], 250);
        std::thread::scope(|s| {
            s.spawn(|| {
                let (mut con, _) = b.listener.accept().unwrap();
                let mut buf = [0; 116];
                con.read_exact(&mut buf).unwrap();
                con.write_all(&[0; 72]).unwrap();
            });
            assert_eq!(mesh.dispatch(2, &sel[..1], &x), [None]);
        });
        assert_eq!(mesh.health()[0].misses, 1);
        let mesh = client(&[&a, &b], 250);
        mesh.states[0].lock().unwrap().failed = Some(Instant::now());
        std::thread::scope(|scope| {
            scope.spawn(|| {
                b.handle(b.listener.accept().unwrap().0, &mut |_, id, x| {
                    Ok(x.iter().map(|v| v + id as f32).collect())
                })
                .unwrap();
            });
            assert_eq!(mesh.dispatch(2, &sel, &x), [None, expect[1].clone()]);
        });
        assert_eq!(mesh.health()[1].hits, 1);
        assert!(mesh.health()[1].healthy);
    }

    #[test]
    fn known_hmac_and_expired_wire() {
        // RFC 4231 test case 1.
        assert_eq!(
            hmac_sha256_hex(&[0x0b; 20], b"Hi There"),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut wire = Wire(
            TcpStream::connect(listener.local_addr().unwrap()).unwrap(),
            Instant::now(),
        );
        assert_eq!(wire.read(1).unwrap_err().kind(), io::ErrorKind::TimedOut);
        assert_eq!(
            wire.write(&[1]).unwrap_err().kind(),
            io::ErrorKind::TimedOut
        );
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn eviction() {
        use crate::posix_mmap::{ExpertWindow, MmapRegion};
        let path = std::env::temp_dir().join(format!("augur-window-{}", std::process::id()));
        let mut f = std::fs::File::create_new(&path).unwrap();
        f.write_all(&vec![1; 2 << 20]).unwrap();
        drop(f);
        let m = MmapRegion::open_readonly(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let rss = || {
            let s = std::fs::read_to_string("/proc/self/smaps").unwrap();
            let prefix = format!("{:x}-", m.as_slice().as_ptr() as usize);
            s.lines()
                .skip_while(|l| !l.starts_with(&prefix))
                .find(|l| l.starts_with("Rss:"))
                .unwrap()
                .split_whitespace()
                .nth(1)
                .unwrap()
                .parse::<usize>()
                .unwrap()
        };
        assert!(admit(1 << 20, m.len()).is_err());
        let w = unsafe { ExpertWindow::enter(m.as_slice()).unwrap() };
        assert_eq!(
            m.as_slice().iter().map(|&v| v as usize).sum::<usize>(),
            2 << 20
        );
        assert_eq!(rss(), 2048);
        drop(w);
        assert_eq!(rss(), 0);
    }
}

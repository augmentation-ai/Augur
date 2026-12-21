// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Optional one-shot, mutually authenticated text inference over a private overlay.
//! No tool, state, file or endpoint arguments are accepted from the wire.
use super::MeshRole;
use crate::security::{
    assert_isolated_store_path, redact_secrets, strict_json_parse, JsonValue, O_NOFOLLOW_FLAG,
};
use crate::{MonolithError, Result};
use augur_mesh_bus::crypto::{ed25519_public_key_from_seed, sign_ed25519, verify_ed25519};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

fn denied() -> MonolithError {
    MonolithError::policy_blocked("invalid contributor configuration or frame")
}
fn valid_address(addr: SocketAddr) -> bool {
    match addr {
        SocketAddr::V4(v) if v.port() != 0 => {
            let oct = v.ip().octets();
            if oct == [127, 0, 0, 1] {
                return true;
            }
            // Permit usable mesh CGNAT host addresses; reject network
            // and broadcast addresses.
            if oct[0] == 100 && (64..=127).contains(&oct[1]) {
                return oct != [100, 64, 0, 0] && oct != [100, 127, 255, 255];
            }
            false
        }
        _ => false,
    }
}
pub fn endpoint(s: &str) -> Result<SocketAddr> {
    s.parse()
        .ok()
        .filter(|v| valid_address(*v))
        .ok_or_else(denied)
}
fn decode(s: &str) -> Result<[u8; 32]> {
    if s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(denied());
    }
    let mut result = [0; 32];
    for (i, b) in result.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).map_err(|_| denied())?;
    }
    Ok(result)
}
fn role(s: &str) -> Result<MeshRole> {
    match s {
        "contributor" => Ok(MeshRole::Contributor),
        "viewer_only" => Ok(MeshRole::ViewerOnly),
        _ => Err(denied()),
    }
}
struct Peer {
    addr: SocketAddr,
    key: [u8; 32],
    role: MeshRole,
}
pub struct Pool {
    seed: [u8; 32],
    peers: Vec<Peer>,
    role: MeshRole,
    next: AtomicUsize,
    listen: Option<SocketAddr>,
}
fn field<'a>(v: &'a JsonValue, k: &str) -> Result<&'a str> {
    v.get(k).and_then(JsonValue::as_str).ok_or_else(denied)
}
fn nonce() -> Result<[u8; 32]> {
    let mut value = [0; 32];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut value)?;
    Ok(value)
}
fn signed(tag: u8, transcript: &[u8], body: &[u8]) -> Vec<u8> {
    [b"augur/text/1".as_slice(), &[tag], transcript, body].concat()
}
fn send(s: &mut TcpStream, seed: &[u8; 32], tag: u8, context: &[u8], body: &[u8]) -> Result<()> {
    if body.is_empty() || body.len() > 8192 {
        return Err(denied());
    }
    let sig = sign_ed25519(seed, &signed(tag, context, body));
    s.write_all(&[&(body.len() as u16).to_be_bytes()[..], body, &sig].concat())?;
    Ok(())
}
fn exact(s: &mut TcpStream, mut buf: &mut [u8], deadline: Instant) -> Result<()> {
    while !buf.is_empty() {
        s.set_read_timeout(Some(
            deadline
                .checked_duration_since(Instant::now())
                .ok_or_else(denied)?,
        ))?;
        let n = s.read(buf)?;
        if n == 0 {
            return Err(denied());
        }
        buf = &mut buf[n..];
    }
    Ok(())
}
fn receive(
    s: &mut TcpStream,
    key: &[u8; 32],
    tag: u8,
    context: &[u8],
    timeout: Duration,
) -> Result<Vec<u8>> {
    let deadline = Instant::now() + timeout;
    let mut len = [0; 2];
    exact(s, &mut len, deadline)?;
    let len = u16::from_be_bytes(len) as usize;
    if !(1..=8192).contains(&len) {
        return Err(denied());
    }
    let mut body = vec![0; len];
    exact(s, &mut body, deadline)?;
    let mut sig = [0; 64];
    exact(s, &mut sig, deadline)?;
    verify_ed25519(key, &signed(tag, context, &body), &sig).map_err(|_| denied())?;
    Ok(body)
}
fn clean(s: &str) -> Result<()> {
    if s.trim().is_empty()
        || s.len() > 8192
        || redact_secrets(s).1 > 0
        || s.contains("<tool_call")
        || s.contains("```tool_call")
        || s.contains('\0')
    {
        Err(denied())
    } else {
        Ok(())
    }
}
const PING: Duration = Duration::from_millis(250);
impl Pool {
    pub fn configured() -> Result<Option<Self>> {
        let Some(path) = std::env::var_os("AUGUR_MESH_CONFIG") else {
            return Ok(None);
        };
        let path = std::path::Path::new(&path);
        if !path.is_absolute() || !std::fs::symlink_metadata(path)?.is_file() {
            return Err(denied());
        }
        assert_isolated_store_path(path)?;
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW_FLAG)
            .open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file()
            || meta.nlink() != 1
            || meta.mode() & 0o7777 != 0o600
            || meta.len() > 16384
        {
            return Err(denied());
        }
        let mut data = String::new();
        file.take(16385).read_to_string(&mut data)?;
        Self::parse(&data).map(Some)
    }
    pub fn parse(cfg: &str) -> Result<Self> {
        if cfg.len() > 16384 {
            return Err(denied());
        }
        let v = strict_json_parse(cfg).map_err(|_| denied())?;
        let seed = decode(field(&v, "seed")?)?;
        let local = role(field(&v, "role")?)?;
        let listen = v
            .get("listen")
            .map(|_| endpoint(field(&v, "listen")?))
            .transpose()?;
        if listen.is_some() && local != MeshRole::Contributor {
            return Err(denied());
        }
        let mut peers = Vec::<Peer>::new();
        for p in v
            .get("peers")
            .and_then(JsonValue::as_array)
            .ok_or_else(denied)?
        {
            let addr = endpoint(field(p, "address")?)?;
            let key = decode(field(p, "public")?)?;
            if peers.len() >= 8
                || peers.iter().any(|q| q.addr == addr || q.key == key)
                || key == ed25519_public_key_from_seed(&seed)
            {
                return Err(denied());
            }
            peers.push(Peer {
                addr,
                key,
                role: role(field(p, "role")?)?,
            });
        }
        Ok(Self {
            seed,
            peers,
            listen,
            role: local,
            next: AtomicUsize::new(0),
        })
    }
    pub fn listener(&self) -> Option<SocketAddr> {
        self.listen
    }
    fn ask(&self, p: &Peer, text: &str) -> Result<String> {
        let mut s = TcpStream::connect_timeout(&p.addr, Duration::from_millis(45))?;
        s.set_write_timeout(Some(PING))?;
        s.set_nodelay(true)?;
        let local = ed25519_public_key_from_seed(&self.seed);
        let hello = [local, nonce()?].concat();
        s.write_all(&hello)?;
        let challenge = receive(&mut s, &p.key, 1, &hello, PING)?;
        if challenge.len() != 32 {
            return Err(denied());
        }
        let ctx = [hello, challenge, p.key.to_vec()].concat();
        send(&mut s, &self.seed, 2, &ctx, text.as_bytes())?;
        let bound = [ctx, text.as_bytes().to_vec()].concat();
        let reply = String::from_utf8(receive(&mut s, &p.key, 3, &bound, Duration::from_secs(30))?)
            .map_err(|_| denied())?;
        clean(&reply)?;
        if crate::bridge::detect_output_identity_or_ip_leak(&reply).is_some() {
            return Err(denied());
        }
        Ok(reply)
    }
    pub fn dispatch(&self, text: &str) -> Option<String> {
        if self.role != MeshRole::Contributor || self.peers.is_empty() || clean(text).is_err() {
            return None;
        }
        let start = self.next.fetch_add(1, Ordering::Relaxed);
        for offset in 0..self.peers.len() {
            let p = &self.peers[start.wrapping_add(offset) % self.peers.len()];
            if p.role == MeshRole::Contributor {
                if let Ok(reply) = self.ask(p, text) {
                    return Some(reply);
                }
            }
        }
        None
    }
    pub fn accept_one(
        &self,
        mut s: TcpStream,
        compute: impl FnOnce(&str) -> Result<String>,
    ) -> Result<()> {
        if self.role != MeshRole::Contributor || !valid_address(s.peer_addr()?) {
            return Err(denied());
        }
        s.set_write_timeout(Some(PING))?;
        s.set_read_timeout(Some(PING))?;
        let mut hello = [0; 64];
        exact(&mut s, &mut hello, Instant::now() + PING)?;
        let ip = s.peer_addr()?.ip();
        let peer = self
            .peers
            .iter()
            .find(|p| p.role == MeshRole::Contributor && p.key == hello[..32] && p.addr.ip() == ip)
            .ok_or_else(denied)?;
        let challenge = nonce()?;
        send(&mut s, &self.seed, 1, &hello, &challenge)?;
        let ctx = [
            hello.to_vec(),
            challenge.to_vec(),
            ed25519_public_key_from_seed(&self.seed).to_vec(),
        ]
        .concat();
        let body = receive(&mut s, &peer.key, 2, &ctx, PING)?;
        let text = std::str::from_utf8(&body).map_err(|_| denied())?;
        clean(text)?;
        let reply = compute(text)?;
        clean(&reply)?;
        send(
            &mut s,
            &self.seed,
            3,
            &[ctx, body].concat(),
            reply.as_bytes(),
        )
    }
    pub fn serve(&self, compute: impl Fn(&str) -> Result<String> + Sync) -> Result<()> {
        const MAX_CONCURRENT_PEERS: usize = 8;
        let listener = TcpListener::bind(self.listen.ok_or_else(denied)?)?;
        let active = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for stream in listener.incoming() {
                let Ok(conn) = stream else {
                    std::thread::sleep(Duration::from_millis(1));
                    continue;
                };
                if active.fetch_add(1, Ordering::AcqRel) >= MAX_CONCURRENT_PEERS {
                    active.fetch_sub(1, Ordering::AcqRel);
                    drop(conn);
                    continue;
                }
                let compute_ref = &compute;
                let active_ref = &active;
                scope.spawn(move || {
                    let _ = self.accept_one(conn, compute_ref);
                    active_ref.fetch_sub(1, Ordering::AcqRel);
                });
            }
        });
        Ok(())
    }
}

// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use augur::mesh::peer::{endpoint, Pool};
use augur::security::{strict_json_parse, JsonValue};
use augur_mesh_bus::crypto::ed25519_public_key_from_seed;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::os::unix::{fs::PermissionsExt, net::UnixListener};
use std::process::{Command, Stdio};
use std::thread;

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn config(seed: u8, role: &str, peers: &[(u8, &str, u16)]) -> String {
    let nodes = peers
        .iter()
        .map(|(n, r, port)| {
            format!(
                r#"{{"role":"{r}","address":"127.0.0.1:{port}","public":"{}"}}"#,
                hex(&ed25519_public_key_from_seed(&[*n; 32]))
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    format!(
        r#"{{"role":"{role}","seed":"{}","peers":[{nodes}]}}"#,
        hex(&[seed; 32])
    )
}
fn listener() -> TcpListener {
    TcpListener::bind("127.0.0.1:0").unwrap()
}
#[test]
fn signed_contributors() {
    let mut joins = vec![];
    let mut peers = vec![];
    for i in [3u8, 4] {
        let socket = listener();
        peers.push((i, "contributor", socket.local_addr().unwrap().port()));
        let pool = Pool::parse(&config(i, "contributor", &[(2, "contributor", 1)])).unwrap();
        joins.push(thread::spawn(move || {
            let stream = socket.accept().unwrap().0;
            pool.accept_one(stream, |text| Ok(format!("result {i} {text}")))
                .unwrap();
        }));
    }
    let pool = Pool::parse(&config(2, "contributor", &peers)).unwrap();
    assert_eq!(pool.dispatch("first").as_deref(), Some("result 3 first"));
    assert_eq!(pool.dispatch("second").as_deref(), Some("result 4 second"));
    for j in joins {
        j.join().unwrap()
    }
    assert!(pool.dispatch("offline").is_none());
}
#[test]
fn viewer_isolation() {
    let socket = listener();
    let port = socket.local_addr().unwrap().port();
    for (local, remote) in [
        ("viewer_only", "contributor"),
        ("contributor", "viewer_only"),
    ] {
        let pool = Pool::parse(&config(2, local, &[(3, remote, port)])).unwrap();
        assert!(pool.dispatch("closed").is_none());
    }
    socket.set_nonblocking(true).unwrap();
    assert!(socket.accept().is_err());
}
#[test]
fn peer_authentication() {
    let socket = listener();
    let port = socket.local_addr().unwrap().port();
    let j = thread::spawn(move || {
        let server = Pool::parse(&config(9, "contributor", &[(2, "contributor", 1)])).unwrap();
        let mut ran = false;
        assert!(server
            .accept_one(socket.accept().unwrap().0, |_| {
                ran = true;
                Ok("wrong".to_owned())
            })
            .is_err());
        assert!(!ran);
    });
    let client = Pool::parse(&config(2, "contributor", &[(3, "contributor", port)])).unwrap();
    assert!(client.dispatch("closed").is_none());
    j.join().unwrap();
}
#[test]
fn endpoints() {
    for addr in ["127.0.0.1:1", concat!("100.64", ".0.1:1"), concat!("100.127", ".255.254:65535")] {
        assert!(endpoint(addr).is_ok(), "{addr}")
    }
    for addr in [
        concat!("100.64", ".0.0:1"),
        concat!("100.127", ".255.255:65535"),
        concat!("127.0", ".0.2:1"),
        concat!("100.63", ".255.255:1"),
        concat!("100.128", ".0.0:1"),
        concat!("169.254", ".169.254:80"),
        "localhost:8",
        "[::1]:1",
        "0.0.0.0:2",
        "127.0.0.1:0",
    ] {
        assert!(endpoint(addr).is_err(), "{addr}")
    }
}

struct Lab(std::path::PathBuf);
impl Lab {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("am-{}-{name}", std::process::id()));
        fs::create_dir(&path).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
        Self(path)
    }
    fn worker(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_augur"));
        cmd.env_clear()
            .env("HOME", &self.0)
            .env("PATH", "/usr/bin:/bin")
            .env("AUG_READONLY_GATE", "1")
            .arg("worker")
            .arg("--sandbox-dir")
            .arg(&self.0)
            .arg("--stream-events")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        cmd
    }
    fn unix(&self) -> (Command, UnixListener) {
        let file = self.0.join("s");
        let sock = UnixListener::bind(&file).unwrap();
        fs::set_permissions(&file, fs::Permissions::from_mode(0o600)).unwrap();
        let mut cmd = self.worker();
        cmd.arg("--inference-socket").arg(file);
        (cmd, sock)
    }
}
impl Drop for Lab {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn receive(socket: &UnixListener) -> (std::os::unix::net::UnixStream, String) {
    let conn = socket.accept().unwrap().0;
    let mut line = String::new();
    BufReader::new(&conn).read_line(&mut line).unwrap();
    (conn, line)
}
fn answer(mut stream: std::os::unix::net::UnixStream, line: &str, reply: &str) {
    let id = strict_json_parse(line)
        .unwrap()
        .get("id")
        .unwrap()
        .to_json_string();
    writeln!(
        stream,
        r#"{{"id":{id},"ok":true,"reply":{},"tokens_generated":4}}"#,
        JsonValue::Str(reply.into()).to_json_string()
    )
    .unwrap();
}
#[test]
fn rpc_local_stack() {
    let lab = Lab::new("stack");
    let (mut cmd, socket) = lab.unix();
    let pool = lab.0.join("peers");
    fs::write(
        &pool,
        config(
            2,
            "contributor",
            &[(3, "contributor", listener().local_addr().unwrap().port())],
        ),
    )
    .unwrap();
    fs::set_permissions(&pool, fs::Permissions::from_mode(0o600)).unwrap();
    let mut child = cmd.env("AUGUR_MESH_CONFIG", pool).spawn().unwrap();
    writeln!(
        child.stdin.take().unwrap(),
        r#"{{"id":4,"method":"task/stack","params":{{"text":"small task"}}}}"#
    )
    .unwrap();
    let (conn, line) = receive(&socket);
    assert!(line.contains("small task"));
    answer(conn, &line, "offline fallback");
    let out = String::from_utf8(child.wait_with_output().unwrap().stdout).unwrap();
    assert!(out.contains("local") && out.contains("offline fallback"));
}
#[test]
fn rpc_contributor_stack() {
    let lab = Lab::new("remote");
    let socket = listener();
    let pool = lab.0.join("peers");
    fs::write(
        &pool,
        config(
            2,
            "contributor",
            &[(3, "contributor", socket.local_addr().unwrap().port())],
        ),
    )
    .unwrap();
    fs::set_permissions(&pool, fs::Permissions::from_mode(0o600)).unwrap();
    let mut child = lab.worker().env("AUGUR_MESH_CONFIG", pool).spawn().unwrap();
    writeln!(
        child.stdin.take().unwrap(),
        r#"{{"id":4,"method":"task/stack","params":{{"text":"small task"}}}}"#
    )
    .unwrap();
    let server = Pool::parse(&config(3, "contributor", &[(2, "contributor", 1)])).unwrap();
    server
        .accept_one(socket.accept().unwrap().0, |text| {
            assert_eq!(text, "small task");
            Ok("remote answer".into())
        })
        .unwrap();
    let out = String::from_utf8(child.wait_with_output().unwrap().stdout).unwrap();
    assert!(out.contains("contributor") && out.contains("remote answer"));
}

#[test]
fn config_policy() {
    let lab = Lab::new("config");
    let file = lab.0.join("config");
    let link = lab.0.join("alias");
    let check = |p: &std::path::Path| {
        lab.worker()
            .arg("--check")
            .env("AUGUR_MESH_CONFIG", p)
            .output()
            .unwrap()
            .status
            .success()
    };
    fs::write(&file, config(1, "contributor", &[])).unwrap();
    fs::set_permissions(&file, fs::Permissions::from_mode(0o644)).unwrap();
    assert!(!check(&file));
    fs::set_permissions(&file, fs::Permissions::from_mode(0o600)).unwrap();
    assert!(check(&file));
    std::os::unix::fs::symlink(&file, &link).unwrap();
    assert!(!check(&link));
    fs::remove_file(&link).unwrap();
    fs::hard_link(&file, &link).unwrap();
    assert!(!check(&file));
    fs::remove_file(link).unwrap();
    fs::write(
        &file,
        format!("{}{}", config(1, "contributor", &[]), " ".repeat(16384)),
    )
    .unwrap();
    assert!(!check(&file));
}
#[test]
fn roster() {
    let valid = config(1, "contributor", &[]);
    let parsing = |s: &str| Pool::parse(s).is_ok();
    assert!(parsing(&valid));
    assert!(!parsing(&valid.replace("contributor", "unknown")));
    assert!(!parsing(&valid.replacen("0101", "+101", 1)));
    assert!(!parsing(&valid.replace(&"01".repeat(32), "01")));
    assert!(!parsing(
        &config(1, "viewer_only", &[]).replace('{', r#"{"listen":"127.0.0.1:42","#)
    ));
    for peers in [
        vec![(1, "contributor", 2)],
        vec![(2, "contributor", 1), (3, "contributor", 1)],
        vec![(2, "contributor", 1), (2, "contributor", 2)],
    ] {
        assert!(!parsing(&config(1, "contributor", &peers)));
    }
    let peers: Vec<_> = (2..=10).map(|k| (k, "contributor", k as u16)).collect();
    assert!(parsing(&config(1, "contributor", &peers[..8])));
    assert!(!parsing(&config(1, "contributor", &peers)));
}
#[test]
fn task_policy() {
    let server = augur::worker::WorkerServer::new(Default::default()).unwrap();
    let call = |args: &str| {
        server
            .handle_rpc_line(&format!(
                r#"{{"id":1,"method":"task/stack","params":{args}}}"#
            ))
            .join("")
    };
    for text in [" ".into(), "x".repeat(4097)] {
        assert!(call(&format!(r#"{{"text":"{text}"}}"#)).contains("-32602"));
    }
    for k in [
        "tools",
        "persist",
        "image",
        "endpoint",
        "sandbox_dir",
        "allow_paid_api",
    ] {
        assert!(call(&format!(r#"{{"text":"t","{k}":true}}"#)).contains("-32065"));
    }
}
#[test]
fn text_only() {
    let socket = listener();
    let pool = Pool::parse(&config(
        1,
        "contributor",
        &[(2, "contributor", socket.local_addr().unwrap().port())],
    ))
    .unwrap();
    for s in [
        " ",
        "<tool_call>",
        "\x60\x60\x60tool_call",
        "zero\0byte",
        &"x".repeat(8193),
        "api_key=syntheticfixtureonly",
    ] {
        assert!(pool.dispatch(s).is_none());
    }
    socket.set_nonblocking(true).unwrap();
    assert!(socket.accept().is_err());
}
#[test]
fn concurrent_stack() {
    let lab = Lab::new("pair");
    let sockets = [listener(), listener()];
    let peers: Vec<_> = sockets
        .iter()
        .enumerate()
        .map(|(i, s)| ((i + 3) as u8, "contributor", s.local_addr().unwrap().port()))
        .collect();
    let file = lab.0.join("config");
    fs::write(&file, config(2, "contributor", &peers)).unwrap();
    fs::set_permissions(&file, fs::Permissions::from_mode(0o600)).unwrap();
    let mut child = lab.worker().env("AUGUR_MESH_CONFIG", file).spawn().unwrap();
    let mut input = child.stdin.take().unwrap();
    for i in [1, 2] {
        writeln!(
            input,
            r#"{{"id":{i},"method":"task/stack","params":{{"text":"job{i}"}}}}"#
        )
        .unwrap();
    }
    drop(input);
    let (tx, rx) = std::sync::mpsc::channel();
    let mut joins = vec![];
    let mut releases = vec![];
    for (i, s) in sockets.into_iter().enumerate() {
        let tx = tx.clone();
        let (release, wait) = std::sync::mpsc::channel();
        releases.push(release);
        joins.push(thread::spawn(move || {
            let pool = Pool::parse(&config(
                (i + 3) as u8,
                "contributor",
                &[(2, "contributor", 1)],
            ))
            .unwrap();
            pool.accept_one(s.accept().unwrap().0, |t| {
                tx.send(t.to_owned()).unwrap();
                wait.recv_timeout(std::time::Duration::from_secs(8))
                    .unwrap();
                Ok(format!("result {t}"))
            })
            .unwrap()
        }));
    }
    let mut jobs: Vec<_> = (0..2)
        .map(|_| rx.recv_timeout(std::time::Duration::from_secs(6)).unwrap())
        .collect();
    jobs.sort();
    assert_eq!(jobs, ["job1", "job2"]);
    for r in releases {
        r.send(()).unwrap();
    }
    for j in joins {
        j.join().unwrap();
    }
    let out = String::from_utf8(child.wait_with_output().unwrap().stdout).unwrap();
    for i in [1, 2] {
        assert!(out
            .lines()
            .any(|l| l.contains(&format!("result job{i}")) && l.contains(&format!(r#""id":{i}"#))));
    }
}

#[test]
fn worker_responder() {
    struct Child(std::process::Child);
    impl Drop for Child {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let lab = Lab::new("responder");
    let (mut cmd, sock) = lab.unix();
    let port = listener().local_addr().unwrap().port();
    let cfg = config(3, "contributor", &[(2, "contributor", 1)]).replacen(
        '{',
        &format!(r#"{{"listen":"127.0.0.1:{port}","#),
        1,
    );
    let path = lab.0.join("config");
    fs::write(&path, cfg).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    let mut child = Child(cmd.env("AUGUR_MESH_CONFIG", path).spawn().unwrap());
    let client = Pool::parse(&config(2, "contributor", &[(3, "contributor", port)])).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while std::net::TcpStream::connect(("127.0.0.1", port)).is_err() {
        assert!(child.0.try_wait().unwrap().is_none() && std::time::Instant::now() < deadline);
        thread::sleep(std::time::Duration::from_millis(5));
    }
    let request = thread::spawn(move || client.dispatch("compute sample"));
    sock.set_nonblocking(true).unwrap();
    let conn = loop {
        if let Ok((conn, _)) = sock.accept() {
            break conn;
        }
        assert!(std::time::Instant::now() < deadline);
        thread::sleep(std::time::Duration::from_millis(5));
    };
    let mut line = String::new();
    BufReader::new(&conn).read_line(&mut line).unwrap();
    assert!(line.contains("compute sample") && !line.contains("sandbox_write {"));
    answer(conn, &line, "sample result");
    assert_eq!(request.join().unwrap().as_deref(), Some("sample result"));
}

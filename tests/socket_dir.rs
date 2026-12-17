// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::os::unix::fs::DirBuilderExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Reserve room for socket names under the Unix sun_path limit. Never reuse
/// or clean up an existing directory, even if a PID has been recycled.
pub struct SocketDir(pub PathBuf);

impl SocketDir {
    pub fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        for base in [
            std::env::temp_dir(),
            PathBuf::from("/dev/shm"),
            PathBuf::from("/var/tmp"),
        ] {
            if !base.is_absolute() || base.as_os_str().len() > 40 {
                continue;
            }
            for _ in 0..64 {
                let seq = NEXT.fetch_add(1, Ordering::Relaxed);
                let path = base.join(format!("au-{}-{seq}", std::process::id()));
                match fs::DirBuilder::new().mode(0o700).create(&path) {
                    Ok(()) => return Self(path),
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(_) => break,
                }
            }
        }
        panic!("no short writable directory for Unix socket tests");
    }
}
impl Drop for SocketDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

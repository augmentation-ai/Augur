// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use crate::{R, require};
use rustix::{fs::*, io::Errno};
use serde_json::Value;
use std::{
    fs::File,
    io::Write,
    os::unix::fs::MetadataExt,
    path::{Component, Path},
};
const FLAGS: OFlags = OFlags::NOFOLLOW
    .union(OFlags::CLOEXEC)
    .union(OFlags::NONBLOCK);
fn directory(path: &Path) -> R<File> {
    require(
        !path
            .components()
            .any(|part| matches!(part, Component::ParentDir)),
    )?;
    let mut dir = File::open(if path.is_absolute() { "/" } else { "." })?;
    for part in path.components() {
        let name = match part {
            Component::RootDir | Component::CurDir => continue,
            Component::Normal(n) => n,
            _ => return Err("path".into()),
        };
        let open = || {
            openat(
                &dir,
                name,
                FLAGS | OFlags::DIRECTORY | OFlags::RDONLY,
                Mode::empty(),
            )
        };
        dir = match open() {
            Err(Errno::NOENT) => {
                mkdirat(&dir, name, Mode::from_raw_mode(0o700))?;
                open()?
            }
            other => other?,
        }
        .into();
    }
    let m = dir.metadata()?;
    require(m.uid() == rustix::process::geteuid().as_raw() && m.mode() & 0o022 == 0)?;
    dir.try_lock().map_err(|_| "lock")?;
    Ok(dir)
}
pub fn publish(path: &Path, by_mode: bool, res: &Value) -> R<()> {
    let mut files = vec![];
    let dir = if by_mode {
        for (mode, receipt) in res.as_object().ok_or("results")? {
            files.push((format!("stage0_{mode}_receipt.json"), receipt));
        }
        directory(path)?
    } else {
        let name = path.file_name().and_then(|s| s.to_str()).ok_or("file")?;
        require(
            name.ends_with(".json")
                && !name.starts_with('.')
                && !name.to_ascii_lowercase().contains("deploy.lock"),
        )?;
        files.push((name.to_owned(), res));
        directory(path.parent().ok_or("parent")?)?
    };
    for (name, _) in &files {
        require(matches!(
            statat(&dir, name.as_str(), AtFlags::SYMLINK_NOFOLLOW),
            Err(Errno::NOENT)
        ))?;
    }
    for (name, doc) in files {
        let mut bytes = [0u8; 16];
        getrandom::getrandom(&mut bytes).map_err(|_| "entropy")?;
        let temp = format!(".oracle-{:032x}", u128::from_le_bytes(bytes));
        let mut f: File = openat(
            &dir,
            temp.as_str(),
            FLAGS | OFlags::CREATE | OFlags::EXCL | OFlags::WRONLY,
            Mode::from_raw_mode(0o600),
        )?
        .into();
        let result = (|| -> R<()> {
            fchmod(&f, Mode::from_raw_mode(0o600))?;
            writeln!(f, "{}", serde_json::to_string_pretty(doc)?)?;
            f.sync_all()?;
            require(f.metadata()?.nlink() == 1)?;
            renameat_with(
                &dir,
                temp.as_str(),
                &dir,
                name.as_str(),
                RenameFlags::NOREPLACE,
            )?;
            Ok(())
        })();
        if result.is_err() {
            let _ = unlinkat(&dir, temp.as_str(), AtFlags::empty());
        }
        result?;
        dir.sync_all()?;
    }
    Ok(())
}

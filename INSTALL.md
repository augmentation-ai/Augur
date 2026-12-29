# Installing Augur 0.5.0

Augur is an Apache-2.0 Rust worker and inference suite. The suite version
is 0.5.0. The worker prints its own version, `augur 0.1.0`. Checking the
version starts no model. Obtain model weights separately under their own
terms. Keep one installation first on PATH. Use `command -v augur` or
`Get-Command augur` to see which copy you are using.

| Channel | Availability |
| --- | --- |
| [GitHub Releases](https://github.com/augmentation-ai/Augur/releases/tag/v0.5.0) | Live Linux x86_64 binaries |
| [Source](https://github.com/augmentation-ai/Augur) and [Hugging Face](https://huggingface.co/AugmentationAI/augur) | Public project and model card |
| POSIX, PowerShell, PyPI, npm, Homebrew, Docker | Staged here. No registry publication or hosted installer is implied. |
| Windows native, macOS, Linux ARM64 | Future archives only. Wait for a listed asset and matching checksum. |

## Linux x86_64 now

In an empty directory with curl and sha256sum, download the five tools and
verify the pinned manifest before trusting its contents.

```sh
set -eu
base=https://github.com/augmentation-ai/Augur/releases/download/v0.5.0
curl -fsSLO "$base/SHA256SUMS"
echo 'af36c78692e6e753b11a1a5ea60f4b2d3afb925559155562a5beb7880577dd21  SHA256SUMS' | sha256sum -c -
for f in augur augur-gemma4-infer augur-gemma4-moe-infer augur-gpt-oss-moe augur-liquid-core; do
  curl -fsSLO "$base/$f"
done
sha256sum -c SHA256SUMS
chmod +x augur augur-gemma4-infer augur-gemma4-moe-infer augur-gpt-oss-moe augur-liquid-core
./augur --version
```

Keep these six files together for offline installation. Recheck the hashes
after copying them. The separate run-augur.sh helper is outside this manifest.
Use the README to choose an engine and a compatible model.

## POSIX installer from this candidate

Linux x64 needs sh, curl for downloads, awk, mktemp and sha256sum or shasum.
Use a dedicated user-owned prefix. Existing files of these names are replaced.
The script checks every binary before installing any. From this checkout run

```sh
sh scripts/install.sh --prefix "$HOME/.local"
export PATH="$HOME/.local/bin:$PATH"
augur --version
```

Offline, add `--local-dir /path/to/verified-release`. For a **future** archive
on macOS or Linux, use the matching source checkout with Python 3.9+ and
`sh scripts/install.sh --release 0.5.1 --prefix "$HOME/.local"` only after
that release is available. The archive helper lives in the same checkout.

After the scripts land on main, the Linux one-liner below downloads the
installer to a temporary file. Review the script first or use a reviewed
checkout for a pinned version. This URL is staged.

```sh
( set -eu; f=$(mktemp); trap 'rm -f "$f"' EXIT; curl -fsSL https://raw.githubusercontent.com/augmentation-ai/Augur/main/scripts/install.sh -o "$f"; sh "$f" )
```

## Windows x64 and source builds

Use WSL2 with a Linux x86_64 distribution today. Install Git, a C linker
and stable Rust with Cargo in Linux. Run these commands in the Linux shell.

```sh
git clone --branch v0.5.0 --depth 1 https://github.com/augmentation-ai/Augur.git
cd Augur
cargo build --release --locked --offline --manifest-path augur-monolith/Cargo.toml
./augur-monolith/target/release/augur --version
```

The same commands work on Linux x64. In this candidate checkout,
`python3 scripts/build-native-release.py` builds the five binaries together
in OUT/native. Native Windows compilation currently stops at Unix-specific
Rust APIs. No Windows executable is included in v0.5.0.

PowerShell 5.1 with current .NET Framework or PowerShell 7 can run the
staged installer. The default v0.5.0 invocation explains the WSL2 route.
After a native ZIP is published, substitute its actual version for the
example below. Run from a reviewed checkout.

```powershell
.\scripts\install.ps1 -Release 0.5.1 -Prefix "$HOME\.local"
$env:Path = "$HOME\.local\bin;$env:Path"
augur --version
```

Add `-LocalDir C:\Downloads\Augur` to use the ZIP and SHA256SUMS offline.
The installer uses TLS 1.2 and checks the archive before reading entries.

## Python and npm

**After publication only**, use the distribution name `augur-ai`. Packages
called `augur` belong to other projects. Python 3.9+ is required for both
launchers. npm also requires Node 18+. Use one channel at a time.

```sh
pip install augur-ai
augur --version
augur-ai --tool augur-liquid-core -- --help
uvx augur-ai --version
npx augur-ai --version
```

Both console names launch the same worker. Python and npm fetch all five
verified tools on first use into ~/.cache/augur-ai/VERSION/PLATFORM.
The v0.5.0 cache is checked against the pinned manifest on reuse. For later
ZIPs supply the archive each time offline. Set AUGUR_BIN to the absolute
path of a trusted executable to bypass acquisition and verification.
Pass `--` before worker arguments that overlap launcher flags.

Build and test locally without registry access from the candidate root on
Linux. Use a Python installation with venv and pip.

```sh
python3 scripts/build-python-release.py
sh scripts/verify-python-release.sh /path/to/verified-release
python3 -m venv .venv
.venv/bin/python -m pip install --no-index OUT/dist/augur_ai-0.5.0-py3-none-any.whl
.venv/bin/augur --local-dir /path/to/verified-release --version
node packaging/npm/augur-ai/bin/augur.js --local-dir /path/to/verified-release --version
```

The sdist is OUT/dist/augur_ai-0.5.0.tar.gz. Use the same pip command with
that filename and --no-build-isolation. Check each .sha256 file from OUT/dist.

## Homebrew, Docker and Hugging Face

The Linux x86_64 Homebrew formula installs just the worker. From the
candidate root, use a local tap with a supported Homebrew installation.

```sh
brew tap-new local/augur
cp packaging/homebrew/augur-ai.rb "$(brew --repository local/augur)/Formula/"
brew install local/augur/augur-ai
brew test local/augur/augur-ai
```

Build the staged Linux x64 image locally. The build downloads Debian
packages and release assets. The image starts as an unprivileged user.

```sh
docker build --platform linux/amd64 -t augur-ai:0.5.0 .
docker run --rm --network none augur-ai:0.5.0 --version
```

Visit [AugmentationAI/augur](https://huggingface.co/AugmentationAI/augur)
for the public project card and file listings. For executable downloads,
use the versioned GitHub release and pinned checksum procedure above.

## Archive contract, upgrades and removal

From 0.5.1 onward the planned ZIP name is augur-VERSION-PLATFORM.zip.
Platforms are linux-x86_64, linux-arm64, windows-x86_64, macos-arm64 and
macos-x86_64. ZIPs contain precisely the five flat names above, each with
.exe on Windows. The installer requires one matching SHA256SUMS entry.
A same-release checksum detects corruption. For later releases independently
authenticate the manifest before offline use. Stop on mismatch or a missing
platform. Never rename another platform's binary.

Before upgrading, keep the previous verified release and test the new one
under a fresh prefix. Switch PATH back to roll back. Remove only the five
installed files and the launcher's .augur-SHA256SUMS if present. For Python
use `pip uninstall augur-ai` in the same environment. For Homebrew use
`brew uninstall local/augur/augur-ai`. Remove unused version directories
in ~/.cache/augur-ai separately. Model files are managed independently.

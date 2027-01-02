# Reproduce the four episodes

Use the original Linux x86-64 ISA, GCC and stock AugLang 2.0.0 compiler (SHA-256 1b1b87c6fbb2fb0d7e205591f2afb0cb7a123c6bf59be36e20e1e7cdc4602f17). The native driver targets the host ISA and disables contraction. Inspect the sealed manifest digest against an independent handoff and run sha256sum --strict -c SHA256SUMS. Check the original immutable model against MODEL-PINS. Never use the model directory as scratch.

Run once under umask 022 and once under 077, each in a fresh private executable directory with only writable copies of the six .aug sources and simd.c. Set A to the absolute compiler path, M to the read-only model directory and R to the verified trainer-02 kit. These terminal commands include intentional scratch-only tampering. All harness logic lives in AugLang. The native driver edits only generated C declarations in scratch. The witness file is an AugLang tail for the control build.

```bash
set -eo pipefail
export AUG_READONLY_GATE=1 PYTHONDONTWRITEBYTECODE=1 BITNET_THREADS=8 TMPDIR=$PWD
"$A" build pin.aug --fn main -o pin
./pin "$A"
cp train.aug saved
sed 's/held==6/held==5/' saved >train.aug
rc=0
./pin "$A" || rc=$?
echo "AST_tamper_rc=$rc"
test "$rc" = 65
mv saved train.aug
./pin "$A"
"$A" build driver.aug --fn main --opt 3 -o driver
"$A" build "$PWD/extract.aug" --cc "$PWD/driver" --backend c11 --fn main --opt 3 -o "$PWD/extract" --extra-c "$PWD/simd.c"
"$A" build "$PWD/train.aug" --cc "$PWD/driver" --backend c11 --fn main --opt 3 -o "$PWD/train" --extra-c "$PWD/simd.c"
./extract "$M" >ex.log
sha256sum h[0-9] h1[0-4] >hidden.sha
sha256sum --strict --quiet -c "$R/OUT/hidden.sha"
mkdir -m 700 A B
./train "$M" >metrics
sha256sum active trial A/* B/* >slots
cmp trial active
cmp candidate3 B/weights
cmp candidate4 A/weights
b=$(cat B/manifest)
a=$(cat A/manifest)
./train audit "$b" "$a"
printf 'altered' >B/manifest
rc=0
./train audit "$b" "$a" || rc=$?
echo "manifest_tamper_rc=$rc"
test "$rc" = 65
printf %s "$b" >B/manifest
printf 'x' >>B/weights
rc=0
./train audit "$b" "$a" || rc=$?
echo "weight_tamper_rc=$rc"
test "$rc" = 65
cp candidate3 B/weights
./train audit "$b" "$a"
sha256sum --strict --quiet -c slots
grep -vE '_ns=|VmHWM_' metrics >stable
grep -vE '_ns=|VmHWM_' ex.log >ex.stable
mkdir clean
sed '/^fn main()/,$d' train.aug >checks.aug
cat witness.aug >>checks.aug
cp checks.aug clean/
"$A" build campaign.aug --fn main -o campaign
./campaign "$A" >mutations
cmp clean/checks.aug checks.aug
tail -1 mutations
sha256sum train extract driver pin campaign candidate[1-4] >digests
readelf -hdV train extract driver pin campaign | grep -E 'File:|Type:|NEEDED|Name: GLIBC' >elf
```

Compare digests, hidden.sha, ex.stable, stable, slots and mutations using cmp. Only clock and VmHWM lines are removed from the deterministic model receipts. The hash list uses h0 through h14 in numeric order. Recheck the three original model files after the runs against OUT/before.

## Packaged artifacts

Decode bin/extract.hex and bin/train.hex with basenc --base16 -d in private scratch. Compare against OUT/digests077 before setting executable permissions. Decode snapshot/B/weights.b64 with base64 -d for the raw accepted adapter. Check its digest against candidate3. The snapshot also saves the rejected manifest and its digest, never the rejected parameters. For a full local two-slot audit re-create the rejected bytes from the replay's candidate4 in A/weights, with B/weights decoded as above. Compare all files named in OUT/slots using sha256sum --strict -c from the reconstructed snapshot. Run the trainer's audit operation with the trusted episode 3 root followed by the episode 4 root, from the independently verified OUT/metrics077. A digest from an unverified directory cannot authenticate itself.

Use the native auglang-native-bundle-guard-05-20261229 devkit (manifest a8790ecf3875b201b3648e355b914546dc008746889aea94488d33ad39136248) in both modes, --bundle-dir DIR --require-verdict PASS --public-lint --public-lint-all and --public --bundle DIR. Its pre-existing OS adapter is separate from the model binaries.

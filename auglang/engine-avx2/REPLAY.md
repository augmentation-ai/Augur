# Offline replay

Verify the external manifest digest first. From this directory use Bash on the original build host.

    sha256sum --strict -c SHA256SUMS
    (umask 022; sed -n '/^set -euo pipefail$/,/^echo PASS$/p' REPLAY.md | nice -n 15 bash)
    (umask 077; sed -n '/^set -euo pipefail$/,/^echo PASS$/p' REPLAY.md | nice -n 15 bash)

```bash
set -euo pipefail
export AUG_READONLY_GATE=1 PYTHONDONTWRITEBYTECODE=1 GGUF_THREADS=4
ulimit -c 0
umask
V=$PWD
H=$(realpath ../..)
U=$H/work/auglang-v300-github-binary-release-03
G=$H/work/augur-gemma4-nemotron-gguf-auglang-01
L=$H/work/augur-lfm2moe-gguf-auglang-01
F=$H/models/gguf-vault-inventory-full/FULL-GGUF-INVENTORY.json
sha256sum --strict -c inputs
for base in "$G" "$L" "$U";do (cd "$base";sha256sum --strict --quiet -c SHA256SUMS);done
T=$(mktemp -d "$H/.unified.XXXXXXXX")
trap 'find "$T" -xdev -depth -delete' EXIT
export TMPDIR=$T
install -m700 "$U/bin/auglang" "$T/aug"
"$T/aug" build "$V/driver.aug" --fn main -o "$T/cc"
cd "$V";cat core.aug schema.inc tests.inc "$H/work/augur-gguf-avx2-unified-01/net.inc" app.inc > "$T/all.aug";ulimit -c 0;nice -n 15 "$T/aug" build "$T/all.aug" --fn main --cc "$T/cc" --extra-c "$V/pool.c" --opt 3 -o "$T/runtime"
cmp "$T/runtime" "$V/runtime.bin"
sha256sum "$T/runtime"
cd "$T"
readelf -h runtime|grep 'DYN'
test "$(readelf -d runtime|awk '/NEEDED/{print $NF}')" = '[libc.so.6]'
max=$(readelf -V runtime|grep -oE 'GLIBC_[0-9.]+'|sort -Vu|tail -1)
echo "$max"
printf '%s\n' "$max" GLIBC_2.34|sort -Vc
objdump -d runtime >assembly
grep -m1 'vfmadd.*pd' assembly
grep -m1 'vpsrlvd' assembly
./runtime inventory "$F"
http_test(){
 local model=$1 expected=$2 port pid line
 mkfifo port
 timeout 40 "$T/runtime" serve "$model" 0 6 2>port &
 pid=$!
 exec 6<port
 read -r port <&6
 [[ $port =~ ^[0-9]+$ ]]
 local base="http://127.0.0.1:$port" req='{"messages":[{"role":"user","content":"tok3"}],"max_tokens":3}'
 curl --noproxy '*' -fsS "$base/health" |grep -F '"ok"'
 local uri="$base/v1/chat/completions"
 curl --noproxy '*' -fsS -d "$req" "$uri" >reply
 grep -F "$expected" reply
 curl --noproxy '*' -fsS -d "${req%\}},\"stream\":true}" "$uri" >stream
 grep -F '[DONE]' stream
 test "$(grep -c '"content"' stream)" = 3
 test "$(curl --noproxy '*' -sS -d '{"messages":[]}' -o /dev/null -w '%{http_code}' "$uri")" = 400
 exec 7<>"/dev/tcp/127.0.0.1/$port"
 local body='{"messages":[{"role":"user","content":"tok3"}],"stream":true,"max_tokens":8}'
 printf 'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: %s\r\n\r\n%s' "${#body}" "$body" >&7
 IFS= read -r line <&7
 exec 7>&-
 grep -q '200' <<<"$line"
 read -r line <&6
 test "$line" = cancelled
 curl --noproxy '*' -fsS -d "$req" "$uri" |cmp reply -
 wait "$pid"
 exec 6<&-
 rm port
 echo 'health JSON SSE invalid cancellation recovery PASS'
}
refuse(){
 local rc=0
 "$T/runtime" inspect bad.gguf >/dev/null 2>reason || rc=$?
 test "$rc" = 65
 case "$1" in INT32*|et6) grep -Fx "schema refused" reason ;; esac
 echo "refused $1 rc=$rc"
}
for kind in l g;do
 mkdir "$T/$kind"
 cd "$T/$kind"
 base=$L steps=6 answer=tok11tok11tok11
 if [[ $kind = g ]];then base=$G steps=8 answer=tok6tok6tok6;fi
 gcc -std=c11 -O2 -ffp-contract=off "$base/oracle.c" -lm -o oracle
 ./oracle >positions 2>tokens
 sha256sum --strict -c "$base/fixture.sha256"
 "$T/runtime" inspect tiny.gguf
 "$T/runtime" trace tiny.gguf "$steps" 3 >got
 ./oracle logits.ref got
 GGUF_THREADS=1 "$T/runtime" trace tiny.gguf "$steps" 3 >serial
 cmp got serial
 if [[ $kind = l ]];then
   test "$(grep -aboF lfm2moe.attention.head_count_kv tiny.gguf | cut -d: -f1)" = 763
   echo 'et=4 unsigned PASS'
   cp tiny.gguf signed.gguf
   printf '\005'|dd of=signed.gguf bs=1 seek=798 conv=notrunc status=none
   install -m700 "$H/work/augur-gguf-avx2-unified-01/runtime" old
   rc=0
   ./old inspect signed.gguf || rc=$?
   test "$rc" = 65
   echo 'parent et=5 rc=65'
   "$T/runtime" inspect signed.gguf
   "$T/runtime" trace signed.gguf "$steps" 3 >signed.trace
   cmp got signed.trace
   echo 'et=5 signed PASS identical trace'
   cp signed.gguf bad.gguf
   printf '\200'|dd of=bad.gguf bs=1 seek=817 conv=notrunc status=none
   refuse INT32_MIN
   cp signed.gguf bad.gguf
   printf '\377\377\377\377'|dd of=bad.gguf bs=1 seek=818 conv=notrunc status=none
   refuse INT32_minus_one
   cp signed.gguf bad.gguf
   printf '\006'|dd of=bad.gguf bs=1 seek=798 conv=notrunc status=none
   refuse et6
 fi
 "$T/runtime" blocks blocks.bin >actual
 ./oracle blocks.ref actual
 http_test tiny.gguf "$answer"
 for bytes in 0 23 72 1024 -1; do head -c "$bytes" tiny.gguf >bad.gguf;refuse "length$bytes";done
 for pos in 0 4 8 16 24 52 $(cut -d= -f2 positions) "$(($(stat -c%s tiny.gguf)-1))";do
  cp tiny.gguf bad.gguf
  printf '\377'|dd of=bad.gguf bs=1 seek="$pos" conv=notrunc status=none
  refuse "byte$pos"
 done
done
cd "$T"
taskset -c 8-11 ./runtime bench 2048
taskset -c 8-11 ./runtime bench 2560
cd "$T"
flags=(-std=gnu11 -O2 -mavx2 -mfma -mf16c -pthread -ffp-contract=off -Wno-int-conversion)
gcc "${flags[@]}" -c runtime.aug.c -o host.o
i=0
while IFS= read -r expr; do
 sed "$expr" "$V/pool.c" >changed.c
 ! cmp -s changed.c "$V/pool.c" || exit 1
 gcc "${flags[@]}" host.o changed.c -o mutant
 killed=0
 for a in l g;do
   ./mutant blocks "$a/blocks.bin" >mutated
   rc=0
   "$a/oracle" "$a/blocks.ref" mutated >diagnostic 2>&1 || rc=$?
   test "$(stat -c%s mutated)" = "$(stat -c%s "$a/blocks.ref")"
   if [[ $rc == 3 ]];then echo "oracle refused nonfinite, full-length output" >diagnostic;killed=1;break;fi
   if [[ $rc == 4 ]];then killed=1;break;fi
   test "$rc" = 0
 done
 i=$((i+1))
 echo "$i killed=$killed $expr $(head -c100 diagnostic)"
 test "$killed" = 1
done <"$V/mutations"
test "$i" = 24
echo PASS
```

## Scope of the signed-array replay

The pinned three-layer oracle writes the unsigned fixture. The replay changes the type byte at offset 798, confirms the predecessor refuses it and compares the two traces. Offsets 817 and 818 target the middle sign byte and final element respectively. A schema diagnostic is required to distinguish parser refusal from a later file digest failure. The two full Liquid projections also test a sign bit in the last element directly at l_metadata.

OUT/liquid-keys lists the 39 and 47 inventory names in source order. The projection preserves key names and shapes. It uses synthetic content for the general.name padding, tag and language lists, token types, vocabulary and merges. Raw scalar type tags are absent from the JSON export. Their encodings are inferred. Inspect both immutable GGUFs after independent review before making a full-weight compatibility claim.

The two offline public checks use the native AugLang guard. With e set to this kit and t set to private scratch, run

    g="$HOME/work/auglang-native-bundle-guard-05-20261229"
    nice -n15 "$HOME/swk-devkit/bin/auglang" build "$g/src/aug_bundle_guard.aug" --backend c11 --fn main --opt 3 --extra-c "$g/src/os_shim.c" -o "$t/guard"
    "$t/guard" --bundle-dir "$e" --require-verdict PASS --public-lint --public-lint-all
    "$t/guard" --public --bundle "$e"

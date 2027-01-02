# Offline reproduction

Use the original Linux x86-64 build machine with an executable private temporary directory. CPU defaults to 10. Set CPU to another allowed core if needed. No model files or network access are required. The kit files are sealed, so the script rebuilds executable copies in scratch.

```bash
set -eu
export AUG_READONLY_GATE=1 PYTHONDONTWRITEBYTECODE=1
export AUGLANG=/path/to/auglang
export TMPDIR=$(mktemp -d "$(realpath ../..)/.wh.XXXXXX")
sha256sum --strict -c --quiet SHA256SUMS
sha256sum --strict -c compiler.sha256
shellcheck -x -S style verify.sh
(umask 022 && bash verify.sh)
(umask 077 && bash verify.sh)
rmdir "$TMPDIR"
```

The check rebuilds the C ABI, compares the source shared between study.aug and abi.aug, checks the study AST, flips a single bit of a four-byte 2-bit word and requires rejection before use. It bypasses the AST guard only for the separately compiled test mutations so each must also fail a functional assertion. Benchmark clocks vary. Weights must reproduce OUT/weights.log exactly. Scratch under 100 MB is a filesystem bound, not a process memory measurement.

## ABI

libkv.a and abi.h are stock compiler outputs. Check return status before using the output. Use bounded signed 64-bit inputs, valid dimension indices 0 through 15, positive scales and code digits 0 through 3. No saturating arithmetic or untrusted input validation is implied. aug_had16 returns one selected unnormalized coefficient. The vector implementation in study.aug computes all sixteen together. aug_tern returns a base-three digit with zero weight at digit one. aug_corrected applies one rank contribution. aug_q2 and aug_decode2 use four signed levels. aug_dot2 consumes a nonnegative word with 16 little-endian pairs of bits and 16 transformed query lanes preweighted by the channel scales. Apply the saved norm correction and divide by 16 for a physical dot. The caller owns accumulation, calibration, retention, integrity checks and lifetime.

## Construction and proofs

The four-stage 16-lane transform is a block of the radix-two recursion H(2n) = [[H(n),H(n)],[H(n),-H(n)]]. A stage has n/2 butterflies, each one sum and one difference. Thus a length n power-of-two transform takes n log2(n) additions or subtractions. The shipped fixed width takes 64. By induction H transpose times H equals n I. For width 16 the orthonormal factor is 1/4 per operand. Scaling and reconstruction are separate from the butterfly. Whole weight rows are 200 independent blocks, not one 3200-point transform.

For a sparse spike matrix E with r nonzero columns, let A contain those r columns and B contain the corresponding unit coordinate rows. Then E = AB exactly. With alpha one, ternarize the rotated W minus E and add A(Bx) in output space. The code evaluates the unit selectors directly. This proves cancellation of the selected spikes only. Dot error is bounded by the norm of the remaining reconstruction error times the input norm. It need not vanish. Top-1 is protected when the reference margin exceeds twice the largest absolute logit perturbation.

K codes use channel-specific steps calibrated on 128 early observations per head. V steps are per token. Both round to levels -3, -1, 1, 3 times the step. The low 32 bits of each key hold the codes. Two 15-bit fields store the original and decoded rotated L1 norms. Their ratio scales the decoded dot. For a transformed query of constant absolute magnitude with signs matching the key and its reconstruction, this restores the exact dot because the dot is proportional to the L1 norm. The compressed needle has this property by construction. The general case has no such identity. Negative words point to retained keys and values. The test checksum includes every score in a scan. The reported peaks are raw dot products before softmax, multiplied by 16 to avoid intermediate fractions.

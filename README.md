# OpalRig

> **Experimental.** OpalRig has been validated against reference test
> vectors and mock pools on a CPU OpenCL runtime, but it has **not yet been
> tested on real GPUs or live pools**. Run `opalrig --self-test` on your rig
> first, and watch for rejected shares before relying on it. No dev fee is
> charged.

A multi-algorithm OpenCL GPU miner in the spirit of WildRig-Multi: one binary,
one command-line, many algorithms. Each algorithm is a plug-in, so adding
another one does not touch the core.

| `-a`         | Coin | Algorithm                                  | Talks to                      |
|--------------|------|--------------------------------------------|-------------------------------|
| `pearl`      | PRL  | Pearl proof-of-useful-work (noisy int7 GEMM) | local `pearl-gateway`        |
| `hns`        | HNS  | Handshake BLAKE2b-512 + SHA3-256           | stratum pools                 |
| `autolykos2` | ERG  | Ergo Autolykos v2                          | stratum pools                 |
| `quantus`    | QTC  | Quantus QPoW (Poseidon2 / Goldilocks)      | XMRig-style JSON pools        |

Kernels are OpenCL 1.2 C, compiled at runtime for the card that is present.
That covers AMD and NVIDIA, as well as Intel GPUs and CPU runtimes such as
PoCL. The kernels are embedded in the binary.

## Build

```
sudo apt install build-essential cmake ocl-icd-opencl-dev opencl-headers libssl-dev
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

OpenSSL is optional; without it `stratum+ssl://` is disabled. On Windows, build
with MSVC or MinGW against the Khronos OpenCL ICD loader.

## Usage

```
# Handshake
opalrig -a hns -o stratum+tcp://pool.example:3008 -u hs1q...wallet.rig1

# Ergo (table = N x 32 bytes: ~5.5 GiB of VRAM at current heights, growing 5% every 51200 blocks)
opalrig -a autolykos2 -o stratum+tcp://pool.example:3052 -u 9f...wallet.rig1

# Quantus
opalrig -a quantus -o stratum+tcp://pool.example:3333 -u qz...wallet -p x

# Pearl, through a locally running pearl-gateway (solo or the gateway's pool mode)
opalrig -a pearl -o pearl+tcp://127.0.0.1:8337
opalrig -a pearl -o pearl+unix:///tmp/pearlgw.sock

# failover: repeat -o/-u/-p ; select GPUs ; tune
opalrig -a hns -o A -u W -o B -u W -d 0,2 -i 24,23
```

Other modes: `--benchmark [s]`, `--self-test`, `--list-devices`, `--list-algos`,
and `--api-port 4068`, which serves JSON stats on 127.0.0.1. Run `opalrig --help`
for the full list.

`-i` sets the global work size to `2^i` work items per kernel launch. For
Pearl it is the number of tiles per launch × 8.

### HiveOS

OpalRig ships as a HiveOS **custom miner** package, `opalrig-<version>.tar.gz`.
It contains the binary and the `h-manifest.conf`, `h-config.sh`, `h-run.sh` and
`h-stats.sh` scripts from `hiveos/`.

* **Get the package.**
  * Push a tag (`git tag v0.1.0 && git push --tags`). The `release` GitHub
    Actions workflow builds it inside Ubuntu 20.04 and attaches it to a GitHub
    release.
  * Or run `tools/package-hiveos.sh` on a machine whose glibc is no newer than
    the rig's. Ubuntu 20.04 has glibc 2.31; the script refuses to package a
    binary that needs a newer one.
* **The download URL must be public.** HiveOS downloads `install_url` without
  credentials, so the release must be in a public repo or hosted somewhere
  public.
* **Flight sheet.** Choose miner *Custom*, then set:
  * Installation URL: the release asset URL.
  * Hash algorithm: `hns`, `autolykos2`, `quantus` or `pearl`.
  * Wallet and worker template: `%WAL%.%WORKER_NAME%`.
  * Pool URL: `host:port` or a full `stratum+tcp://` URL. List several,
    separated by spaces, for failover.
  * Extra config arguments: any OpalRig options, e.g. `-i 24 -d 0,1`.
* **Import instead.** `hiveos/flightsheets.json` has copy-paste examples for
  each algorithm. Replace `POOL_HOST:PORT` and the `install_url`.
* **Stats.** The dashboard shows per-GPU hashrate, accepted/rejected shares,
  and temperature and fan speed matched by PCI bus. They come from OpalRig's
  API on port 4068.
* **Pearl** needs `pearl-gateway` running on the rig (`pearl+tcp://127.0.0.1:8337`).
  Direct connections to Pearl pools are not supported yet.

### Algorithm parameters (`--algo-param key=value`)

| Key                | Default        | Meaning |
|--------------------|----------------|---------|
| `pearl.m` / `pearl.n` / `pearl.k` | 8192 / 8192 / 4096 | Matrix sizes Pearl mines with (m multiple of 16, n of 256, k of 128 in [2048, 65536]). Larger k means fewer, more expensive attempts; the jackpot bound scales with k, so the expected work per block is the same. |
| `ergo.diff-mode`   | `notify`       | `multiply`: share target = notify `b` × `set_difficulty` (for pools that send diff separately) |
| `ergo.height`, `ergo.n` | –         | Benchmark height / table size override (`ergo.n` is for testing only) |

## How each algorithm works

All four follow the same rule: **every candidate the GPU reports is
recomputed on the CPU before it is submitted.**

* **HNS**: the GPU varies the 4-byte nonce over the 128-byte preheader.
  When the nonce space is exhausted, the host rolls extranonce2.
* **Ergo**: the per-height element table is built on the GPU (it changes with
  every block). The search kernel then evaluates `hit = blake2b(sum of 32 table
  elements)` for each nonce. Nonce = extranonce1 ‖ extranonce2.
* **Quantus**: the host absorbs the mining hash and the high half of the nonce
  (2 Poseidon2 permutations). The GPU finishes the remaining 3 permutations per nonce.
* **Pearl**: the miner generates random int8 matrices A (m×k) and Bᵀ (n×k) and
  commits to them with keyed-BLAKE3 Merkle roots. With certificate v3 it also
  salts each root with its dimension. It then derives the rank-128 noise from
  those commitments and uploads the noised matrices. Each GPU work-group
  computes a 16×256 output block, which holds 32 jackpot tiles (2 rows × 64
  columns, the production pattern). After every 128-wide slice of k it folds
  the running int32 dot products into a 16-word transcript, then hashes the
  transcript with keyed BLAKE3. A tile wins when `hash ≤ target·128·k`. For a
  winning tile the host builds the `PlainProof`: Merkle multi-leaf proofs of
  the tile's rows and columns, bincode, base64. It then re-verifies the proof
  with an independent verifier and sends it with `submitPlainProof`. The
  gateway builds the ZK certificate and submits the block, or forwards the
  share to a pool. Matrices are regenerated once every tile has been tried.

## Testing

```
build/opalrig_tests            # crypto vectors + every algorithm's self test (GPU if present)
build/opalrig --self-test      # same algorithm checks on your real GPUs
tests/e2e.sh build/opalrig     # real miner vs. mock pools for all 4 algorithms
```

Reference vectors used:

* BLAKE2b, SHA3 and BLAKE3: standard vectors.
* Poseidon2: Plonky3 vectors. QPoW: the `quantus-miner` golden nonce hashes.
* Ergo: `calcN` and the hit vector from ergo-core.
* HNS: three shares that live pools accepted (HandshakeStratum captures).
* Pearl: the reference repository's mined `v2_plain_proof.bin` fixture. It is
  fully verified here (format, Merkle roots, seeds, noise, jackpot, bound).

Each kernel has a debug variant, so tests compare GPU and CPU output bit for bit.
`tests/mock_pools.py` independently re-hashes HNS and Ergo shares in Python and
checks the structure of Quantus and Pearl submissions.

## Adding an algorithm

1. `kernels/myalgo.cl`. It is embedded automatically, and `#include "x.h"`
   works for headers in `kernels/`. Write a search kernel that appends
   candidates to a `results` buffer, plus a `*_dbg` kernel that writes raw hashes.
2. `src/algos/myalgo.cpp`, which provides:
   * `struct MyWork : Work`: what a job means.
   * `class MyWorker : DeviceWorker`: `set_work()` uploads the job;
     `run_batch()` launches one batch, re-verifies the hits on the CPU,
     appends `Share`s, and returns the number of hashes done.
   * A `Protocol`, usually a subclass of `StratumSession` (`net/stratum.h`)
     that only implements `on_connected`, `on_notification` and `submit`.
     It handles classic stratum, XMRig-style login/job, and plain
     JSON-RPC 2.0 to a local node.
   * `self_test(dev, report)`: known-answer vectors plus GPU-vs-CPU parity.
   * `AlgorithmInfo* make_myalgo()` followed by
     `OPAL_REGISTER_ALGORITHM(make_myalgo);`
3. Rebuild. CMake globs `src/algos/*.cpp`, so the algorithm shows up in
   `--list-algos`, `--benchmark`, `--self-test` and the test binary.
4. Add a mock to `tests/mock_pools.py` and a line to `tests/e2e.sh`.

## Status and limitations

* **Performance is not tuned yet.** This was built and validated without a
  discrete GPU: the kernels were run on the PoCL CPU runtime, so correctness is
  tested but nothing has been profiled. Expect large gains from per-vendor
  tuning:
  * Pearl: tensor-core or `dp4a` paths, and a subgroup reduction in place of
    local atomics.
  * Ergo: a better table layout.
  * HNS: removing the first BLAKE2b block's work from the per-nonce loop.
* **Pearl**:
  * Works through `pearl-gateway`, either solo or in the gateway's own pool
    mode.
  * Supports certificate versions 2 and 3 (int7 PlainProof). Version 4
    (PlainFp8) is refused with a clear message.
  * Third-party Pearl pools that require their own undocumented challenge
    handshake (e.g. AlphaPool's `pearl.challenge_response`) are not supported.
  * The host prepares a new matrix round (commitment + noise) on the mining
    thread, which pauses the GPU briefly for each round.
* **Ergo**: the table needs `N × 32` bytes of VRAM (~2 GiB at N = 2^26, more at
  later heights). It is split across up to 4 buffers, to respect the
  device's max-alloc limit.
* TLS connections do not verify server certificates.

Algorithm sources: pearl-research-labs/pearl (ISC; the fixture in
`src/algos/pearl_fixture.h` comes from it), handshake-org/hsd,
ergoplatform/ergo, Quantus-Network/chain and qp-poseidon.

## Disclaimer

OpalRig is experimental software provided "as is", without warranty of any
kind (see `LICENSE`). Use it at your own risk. The authors are not responsible
for:

- damage to hardware, including from overclocking, heat or continuous operation;
- lost earnings, rejected or invalid shares, missed blocks, or pool penalties;
- electricity costs, or mining that turns out to be unprofitable;
- compliance with local laws, tax obligations, or electricity and hosting rules
  where you run it.

Nothing in this project is financial or investment advice. Mining software is
often flagged by antivirus tools; only download OpalRig from this repository's
official releases.

## License

MIT, see `LICENSE`. `src/algos/pearl_fixture.h` is test data from
pearl-research-labs/pearl (ISC).

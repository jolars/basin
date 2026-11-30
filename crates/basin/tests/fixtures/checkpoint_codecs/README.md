# Checkpoint codec experiment

Run from this directory with Rust 1.90 or newer. Bincode-next 3.2 requires
Rust 1.90. The fixture has its own workspace so the experiment does not raise
Basin's MSRV, change the default features, or add dependencies to published
packages.

```sh
cargo test
cargo test --no-default-features
cargo bench --features bench --bench payload
```

The first command compares Postcard, MessagePack tuple and named-field modes,
bincode-next, and wincode through Serde. It saves `f64` ndarray BFGS with a
constant line search after eight steps with inverse-Hessian updates. It saves
seeded ndarray CMA-ES after eight generations.
CMA-ES refreshes its eigenbasis every three generations, so the split exercises
a saved eigenbasis between refreshes. A fresh executor resumes at the saved
boundary. Every subsequent step compares the serialized solver and state fields
byte for byte, plus the authoritative counts and step outcome. The tests also
check truncation and trailing bytes.

The second command uses rkyv, wincode, and native bincode-next to encode the
same explicit wire type and resume an application-owned solver. The test
reconstructs a Basin checkpoint from the solver, progress, and eight raw counters.
Serde is absent from this build's dependency graph.

All eight codec paths preserve the tested `f32` and `f64` bit patterns,
including both signs of zero and infinity and NaNs with distinct payloads.

## Wincode through Serde

The fixture uses wincode 0.6.3 with its default configuration (little-endian,
fixed-width integers) and the `serde-wincode` 0.1.2 adapter. It resumes
ndarray BFGS with identical subsequent steps, termination, and evaluation
counts, and rejects truncated checkpoints and extra bytes. The adapter's
serializer lacks `serialize_u128`, so it rejects the ChaCha stream position
stored by CMA-ES with
`u128 is not supported`. The fixture checks this error on a live checkpoint.
[serde-wincode serializer source](https://docs.rs/serde-wincode/0.1.2/src/serde_wincode/ser.rs.html)

## What the fingerprint covers

In bincode-next 3.2.0, the Serde entry point produces the same bytes when
`with_fingerprint()` is set. The test runs a real BFGS checkpoint through
native `Encode` and `Decode` with a Serde field adapter. A manual
`Fingerprint` implementation checks an explicit layout revision and rejects a
different revision before decoding. The test uses the same inner payload type
for both revisions. The native derive requires `Fingerprint` on its field
types and cannot infer the Serde layout from them. Fully native fingerprinting
would require native traits throughout the stored type graph or a native
wire type with its own layout.
[Bincode-next 3.2.0 API](https://docs.rs/bincode-next/3.2.0/bincode_next/)

## Basin 4 design

- `Checkpoint` holds the solver, state, and authoritative evaluation counts.
  `resume_from_checkpoint` and `CheckpointSink` work independently of codecs.
  `StateSnapshotWriter` writes progress for warm starts. A borrowed checkpoint
  view could give multiple writers a common entry point for saving without
  cloning.
- Keep direct Serde serialization for same-build continuation. Applications
  should check codec and settings, a format revision, the Basin version, the
  solver and state types, and the dependency builds that determine their
  layout. An exact package version and matching Rust type names can miss
  changes in dependencies, features, or source revisions. Applications also
  supply the same problem and reattach execution policy. Named MessagePack
  fields can help a migration, but their presence alone gives no
  compatibility guarantee.
- Additional Serde codecs can use the existing checkpoint and sink APIs.
  If a native codec needs access to a built-in solver's saved state, try one
  private BFGS wire record first. Measure the conversion and maintenance costs
  before extending coverage. Encode only the state required for exact
  continuation, including the BFGS model and scaling status and the history
  used by stopping rules. Use explicit
  scalar widths and dimensions for numerical data. Check dimensions, counter
  layout, backend reconstruction, and solver invariants before handing the
  restored checkpoint to the executor. Keep codec-specific traits on these
  records. The fixture's native test exercises the resume boundary without
  Serde. Validate native restoration of each built-in solver on each
  supported numerical backend. Resuming a checkpoint into a different
  numerical backend would need a separate trajectory guarantee.
- If Basin supplies file I/O for several codecs, use a shared versioned
  envelope with a codec and configuration identifier, a solver schema
  identifier, and an explicit payload length. Check the envelope and use
  decoder size limits before allocating from payload lengths. Treat a
  fingerprint as a schema check. Use codec-specific byte validation and
  solver-level validation as separate steps. Reject unsupported layout
  revisions unless a migration is available. For rkyv, include alignment and
  archive format settings in the contract and use checked decoding when
  materializing a live solver.
  [rkyv checked decoding](https://docs.rs/rkyv/0.8.18/rkyv/fn.from_bytes.html)

## Payload benchmark

Criterion times allocation and encoding into memory and decoding into an
owned checkpoint. Solver initialization, iterations, and file I/O are outside
the timed loops. The benchmark reports raw payload sizes, with the same
checkpoint passed to each codec that supports it. The wincode adapter writes
directly into a growable buffer. The native codec tests use an
application-owned solver.
[Rust serialization benchmark](https://github.com/djkoloski/rust_serialization_benchmark)

The table records one run on an AMD Ryzen 9 7900, pinned to logical CPU 6,
using Rust 1.94.1, Criterion 0.8.2, and ndarray 0.17.2. Times are Criterion
median estimates per operation. Postcard used 1.1.3, rmp-serde used 1.3.1,
and bincode-next used 3.2.0 with its standard configuration.

| Solver | Dimension | Codec | Bytes | Encode (µs) | Decode (µs) |
| --- | ---: | --- | ---: | ---: | ---: |
| BFGS | 8 | Postcard | 779 | 0.358 | 0.308 |
| BFGS | 8 | MessagePack tuple | 889 | 0.615 | 0.76 |
| BFGS | 8 | MessagePack named | 1,552 | 0.913 | 1.52 |
| BFGS | 8 | bincode-next Serde | 779 | 0.334 | 0.351 |
| BFGS | 8 | wincode Serde | 1,024 | 0.358 | 0.436 |
| CMA-ES | 8 | Postcard | 2,530 | 0.728 | 1.37 |
| CMA-ES | 8 | MessagePack tuple | 2,926 | 1.89 | 2.72 |
| CMA-ES | 8 | MessagePack named | 4,018 | 2.45 | 4.52 |
| CMA-ES | 8 | bincode-next Serde | 2,532 | 0.601 | 1.36 |
| BFGS | 32 | Postcard | 9,036 | 1.36 | 1.19 |
| BFGS | 32 | MessagePack tuple | 10,183 | 3.85 | 4.09 |
| BFGS | 32 | MessagePack named | 10,846 | 4.11 | 5.05 |
| BFGS | 32 | bincode-next Serde | 9,037 | 1.31 | 1.38 |
| BFGS | 32 | wincode Serde | 9,280 | 1.42 | 1.69 |
| CMA-ES | 32 | Postcard | 22,259 | 2.93 | 3.66 |
| CMA-ES | 32 | MessagePack tuple | 25,167 | 9.24 | 10.9 |
| CMA-ES | 32 | MessagePack named | 26,303 | 9.8 | 13 |
| CMA-ES | 32 | bincode-next Serde | 22,260 | 2.8 | 4.05 |
| BFGS | 128 | Postcard | 134,229 | 16.3 | 13.8 |
| BFGS | 128 | MessagePack tuple | 151,020 | 54.1 | 53.7 |
| BFGS | 128 | MessagePack named | 151,683 | 54.5 | 54.5 |
| BFGS | 128 | bincode-next Serde | 134,221 | 16.5 | 16.9 |
| BFGS | 128 | wincode Serde | 134,464 | 15.9 | 19.9 |
| CMA-ES | 128 | Postcard | 288,377 | 31.9 | 31.6 |
| CMA-ES | 128 | MessagePack tuple | 324,535 | 110 | 117 |
| CMA-ES | 128 | MessagePack named | 325,715 | 114 | 127 |
| CMA-ES | 128 | bincode-next Serde | 288,320 | 32 | 38.4 |

Wincode encoded BFGS about as fast as Postcard, with about 3% lower encode
time at dimension 128. Its decode time was 41–44% higher at all three sizes.
Its payload was 31% larger at dimension 8 and within 3% at dimensions 32
and 128. Keep Postcard as the built-in opt-in codec.

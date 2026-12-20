# Aux device: a second card of another architecture (fork-only)

This fork ([asf0/radiance-strix-egpu](https://github.com/asf0/radiance-strix-egpu)) tracks upstream
[StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance). Upstream radiance runs a model on
one or more *ranks*, cards of the same family that split the model by tensor parallelism. This fork adds
an **aux device**: a second card of a *different* architecture, with its own kernel library, beside the
rank's card. The rank's card runs the model. The aux device runs some of its work on its own stream.

> **Status of the 2.9.0 port (2026-12-14): built and host-tested only, not yet run on a GPU.** The fork
> was merged onto upstream 2.9.0, and the MoE aux path was re-done on 2.9's per-cohort expert GEMMs
> and upstream's expert relabelling. It builds for `gfx1201;gfx1151`, and the host test suite passes,
> except for tests that need a gfx12 card to be present. Nobody has run it on an R9700 + 8060S yet.
> The last GPU-validated fork build is tag `v2.3.0` (github `main` up to `cae3d6e7`). Check these
> first, against a 2.3.0 build:
>
> 1. KLD against R9700-alone. 2.3.0 gave 0.0367 on the docs corpus with `kld-top 256`.
> 2. Greedy output with `RADIANCE_AUX_PERM`, then a fleet park/restore of Flash-Next, then the same
>    prompt again.
> 3. Prefill at 3K / 15K / 60K and decode, with `aux-split: 180`.
> 4. Prompt lengths just past the 64-row cuts, and a prefill step with a prefix-cache checkpoint
>    inside it.
> 5. `halo_selftest` (now `r4d_selftest` run against libhalo) and the start-up fault rate below.

> **Status of the 2.11.0 port (2026-12-20): run on an R9700 + 8060S with Mistral 5 Nano
> (`mistrallarge5`).** Branch `aux-egpu-2.11` is the NemoChonk aux split merged onto upstream
> 2.11.0, which serves the model itself. See "Mistral 5 Nano on upstream 2.11.0" below. The
> Flash-Next (`qwen4exp`) path was not re-run on this branch.

The setup this was built for is a Strix Halo machine with an external GPU:

| role | card | arch | kernels | memory |
|---|---|---|---|---|
| rank (device 0) | Radeon AI PRO R9700, external over OCuLink | `gfx1201` | `libr4d` | 32 GB VRAM |
| aux (device 1) | Radeon 8060S, the Strix Halo iGPU | `gfx1151` | `libhalo` | unified with the 128 GB system RAM |

What runs on the aux device:

- **Qwen3.8-Flash-Next (`qwen4exp`)**: the routed experts are split. The R9700 holds N experts per
  layer (`aux-split`, the hottest ones with `RADIANCE_AUX_PERM`). The 8060S runs the rest straight from
  pinned host memory. A 113 GiB model can then run with every weight resident on a 32 GB card plus the
  iGPU, without streaming experts over the link per token.

Qwen3.8-27B runs on the R9700 alone. A dense feed-forward split onto the iGPU (`RADIANCE_AUX_FF`) cost
7-15% prefill for under 2% decode and was dropped at the 2.3.0 merge.

Everything else (attention, delta-net, shared experts, the head, MTP, KV cache) stays on the rank's
card.

## Mistral 5 Nano on upstream 2.11.0

Upstream 2.11.0 carries the `mistrallarge5` plugin, an int8 trunk and head (the IQ8R recipes) and
fused MoE ops. It is not a superset of the constantix fork this split was first written on:

- The `draft-vocab` plugin option and the draft sidecar are gone. The draft head is a weight of the
  container (`mtp.draft_head.weight`, 2-bit), which `draft-coupling: on` needs.
- The MTP weights are named `mtp.blk.72.*`. A container written by the constantix build serves on
  2.11 only with `num-speculative-tokens: 0`, and an int8 trunk needs int8 MTP linears. Convert
  again from Mistral's release.
- `relu2_clamped` and `quant_act_fp8` lost their `live` operand; the fused
  `relu2_clamped_quant_fp8` has `active_rows` instead.
- Outputs are not bit-identical to the constantix build, on the R9700 alone as well: the kernels
  changed upstream.

Convert with the head recipe, from the repository root, on the host backend (about 15 minutes,
59 GB written; `tools/tekken_to_hf.py` makes the tokenizer, see `docs/ARCHITECTURES.md`):

```sh
rad-convert <NemoChonk-Nano-95B-A7B-Preview release> -o nemochonk-nano-iq8r-head.rad \
    --recipe data/recipes/nemochonk-nano-iq8r-head.recipe \
    --tokenizer <hf-tok>/tokenizer.json --chat-template deploy/chat-templates/mistrallarge5.jinja \
    --set quantization_config.quant_method=w8a8 --set quantization_config.fmt=fwht128 \
    --cpu --kernels libref
```

The model entry, beside the keys of "Configure" (`RADIANCE_AUX_PERM`, `RADIANCE_AUX_ADAPT=1` and
`RADIANCE_AUX_TILED=1` in the environment, no `RADIANCE_PLUGIN_OPTIONS`):

```yaml
    model: /models/nemochonk-nano-iq8r-head.rad
    kv-cache-dtype: fp8
    placement: expert_tiered
    aux-device: 1
    aux-kernels: libhalo
    aux-split: 166                  # 164 of 512 experts a layer on the R9700, the MTP head's beside them
    vision-tower-placement: ram
    num-speculative-tokens: 4
    draft-coupling: on
    draft-depth: adaptive
```

How the split sits on upstream's code:

- Without an aux device the layer is upstream's: the fused gate_up (`moe_gemm_q_relu2_fp8`), the
  shared routing-count table, `moe_scatter_inv`.
- The aux arm and its partner on the rank's card keep plain routed planes (no route table, no
  `inv`), the `w_tiled` operand of `moe_gemm_q` and the tagged MTP wire. The aux arm's gate_up is
  `moe_gemm_q`, then `relu2_clamped_quant_fp8`, then the down `moe_gemm_q`, over the live rows
  the pass reads; it binds no `active_rows` and zero-fills as before (`no_zero_tail` is the rank
  card's).
- `libhalo` has `relu2_clamped_quant_fp8_g32` (`halo_quant_act_fp8.hip`): the clamp and the MXFP8
  quantiser on one pass, eight columns a lane at 16-byte input pitches, a flat grid over
  (row, group). Its codes and scales are libref's to the bit. The bf16 plane between the two ops
  is no longer declared on the aux arm. Measured against the two separate ops: 16.6 against
  16.8 ms a decode step, 5.17K against 5.15K t/s prefill, inside the run-to-run noise.

Measured on the R9700 + 8060S, cold start with adaptive placement, 4 x 262144 tokens, KV fp8:

| | constantix build, native container | constantix build, IQ8R trunk | 2.11.0, IQ8R trunk + int8 head |
|---|---|---|---|
| best decode step | 26.7 ms | 22.0 ms | 16.6 ms |
| decode, 500 tokens | 55-69 t/s | 68-81 t/s | 93-107 t/s |
| prefill, 35K of documentation and code, sixth prompt | 3.39K t/s | 4.12K t/s | 5.17K t/s |
| a 33.8K-token context, three facts asked | 13.8 s | 11.8 s | 9.3 s |

## Build

Build both architectures and install:

```sh
cmake -S . -B build -G Ninja -DRAD_GPU_TARGETS="gfx1201;gfx1151" \
      -DCMAKE_INSTALL_PREFIX=$PWD/install
ninja -C build && cmake --install build
```

`libr4d` (gfx1201) and `libhalo` (gfx1151) both land in `install/share/radiance`.

## Configure

Three model keys, each also a command-line flag (`radiance --help` lists them under "local:"):

| key / flag | value | meaning |
|---|---|---|
| `aux-device` / `--aux-device` | `N` (HIP device index), default none | The aux card. It must be visible (`HIP_VISIBLE_DEVICES`) and must not be a rank's device. |
| `aux-kernels` / `--aux-kernels` | list, e.g. `libhalo` | Kernel libraries for the aux card, loaded into their own registry. Required with `aux-device`. |
| `aux-split` / `--aux-split` | `auto` (default), `0`, or `N` | Routed experts per layer that stay on the rank's card. `auto` takes what VRAM holds beside the KV cache, minus 512 MiB, rounded down to a multiple of 4. `0` puts every routed expert on the aux card. |

One server key:

| key / flag | meaning |
|---|---|
| `api-key-remote-only` / `--api-key-remote-only` | With `api-key` set, callers on loopback need no key. Every other address must send it. This lets a local proxy such as llama-swap reach the server keyless while the LAN still needs the key. A loopback caller that carries `X-Forwarded-For` / `Forwarded` / `X-Real-IP` (a local reverse proxy or tunnel) or a foreign `Origin` (a browser page) counts as remote and needs the key; refused together with `--trusted-proxy`. Keyless loopback callers still go through the local-operator checks (loopback socket, local Host, no foreign Origin) on the admin routes. |

A Flash-Next entry, as the R9700 + 8060S fleet runs it (see `docs/MULTIMODEL.md` for fleets):

```yaml
server:
  kernels: libr4d,libavx,libref     # the rank card's libraries; libhalo goes in aux-kernels
memory:
  host-mib: 114688                  # pinned host memory: the aux experts live here
models:
  qwen3.8-flash-next-iqr:
    model: /models/qwen3.8-next-flash-iqr-v4.rad
    placement: expert_tiered
    host-pool-mib: 45056
    aux-device: 1
    aux-kernels: libhalo
    aux-split: 180                  # 180 of 512 experts a layer on the R9700
    max-num-seqs: 4
    max-model-len: 65536
    max-num-batched-tokens: 8192    # the aux pipe's MoE pass is half of this (4096 rows)
    checkpoint-interval: 4096
    num-speculative-tokens: 3
```

Run with both cards visible, the rank's first:

```sh
HIP_VISIBLE_DEVICES=0,1 \
RADIANCE_AUX_PERM=/models/aux-perm.txt \
install/bin/radiance --config flash-next.yaml
```

The startup log should show `aux device: 1 (gfx1151), 1 kernel library` and, with `auto`,
`aux split: auto picks N routed experts a layer`.

The memory goes to three places:

- **The R9700** holds the trunk, the KV cache and `aux-split` experts per layer.
- **Pinned host memory** (`host-mib`) holds the remaining experts, which the iGPU reads.
- **Fleet expert loans** are off beside an aux device. The R9700's expert slab doesn't grow into
  freed fleet memory.

### Hot-first placement (`RADIANCE_AUX_PERM`)

Upstream's expert ids say nothing about how hot each expert is. `RADIANCE_AUX_PERM` names a text file
with one line per trunk layer, a permutation of the layer's experts from coldest to hottest. The
last `aux-split` entries go to the rank's card. On Flash-Next this raised the R9700's share of routed
decode rows from 34% to 57%, and decode with MTP from 106 to 116 t/s.

To make the file:

1. Record routing statistics with every expert on one card, over prompts that look like your
   traffic. Add `--expert-stats stats.json` to a run (an iGPU-only run works, see below), send
   requests, then stop the server. The file is rewritten every 30 s and at shutdown.
2. `python3 tools/aux_perm.py aux-perm.txt stats.json[,more.json] [held-out.json ...]`. The
   script prints the rank card's share of routed rows before and after. It is written for
   Flash-Next's 48 layers × 512 experts. `R` at its top only changes the report, not the file.

The order reaches the engine through upstream's own relabelling (2.9's `MoeQ::Config::expert_ids`
and `rad_weight_row_order`), the mechanism ERNIE-5.5 uses for its expert order. The loader reads each
trunk router's rows in slot order at load and on every page-in after a fleet park, so nothing
reorders them at run time. The file must give every layer a permutation of all its experts. A
malformed file is ignored with a message, and the engine runs in checkpoint order. Layers with
plain bf16 experts (Flash-Next IQR-V4 keeps a few in layers 34, 44, 46 and 47) are fine. A container
whose experts are at mixed rates also needs each side of the split to keep each rate in one run of
the order, or the layer is refused by name.

### Adaptive placement (`RADIANCE_AUX_ADAPT=1`, `mistrallarge5`)

A static order only helps as far as the traffic looks like the statistics it was made from. On
NemoChonk-Nano a 152-expert order made from mixed prompts held 71% of the routed decode rows on its
own sample and about 50% on a new prompt, while the best 152 experts *of that prompt* hold 90-100%
in most layers. With `RADIANCE_AUX_ADAPT=1` the split follows the traffic:

- The core keeps a decayed count of the rows each expert slot of a split layer was routed, from the
  routing counts the heat engine already drains.
- Ahead of a trunk pass it proposes exchanges: a hot slot of the aux card against a cold slot of the
  rank's card. The plugin trades the two experts' planes (the bytes as they are: MXFP4 experts are
  stored in their source layout on both cards) and the two router rows, so "slots below the split
  run on the aux card" stays true and nothing else in the graph changes.
- An exchange is two link transfers of one expert (about 1.3 ms on OCuLink x4), made between two
  passes with both cards idle. They are budgeted: 6% of the time that passes, saved up to a
  one-second burst, so a new prompt's hot experts cross at once and an alternating workload pays the
  share and no more.

The results are those of a server loaded with the same placement, bit for bit:
`RADIANCE_AUX_ADAPT_DUMP=file` writes the current placement as a `RADIANCE_AUX_PERM` file after every
round, and `RADIANCE_AUX_ADAPT_MAX=N` freezes it after N exchanges, which is how to check it. (Two
*different* placements differ in the last bits: each card rounds its own partial sum.)

Requirements, checked at run time (the exchanges turn themselves off with a warning otherwise):
the rank card's routed experts are declared as fixed residents rather than movement units -- an
exchange rewrites an expert where it is, and a unit the mover relocates has copies it would miss --
so they must all fit beside the KV cache and the draft head's experts. `aux-split: auto` does not
account for that yet; set it explicitly (140 on a 32 GB card at 4 x 262144 tokens of fp8 KV).

Measured on NemoChonk-Nano-95B-A7B, R9700 + 8060S, 4 x 262144, fp8 KV, 4 draft tokens:

| | static order, `aux-split` 152 | adaptive, `aux-split` 140 |
|---|---|---|
| decode | 53.9 t/s | 57-62 t/s once it has followed the prompt |
| prefill, 35K of repetitive text | 1.78K t/s | 4.3K t/s |
| prefill, 35K of documentation and code, alternating | 1.97K t/s | 2.3K rising to 3.3K t/s |

### Live rows only on the aux card

Independently of the placement, a pass of 256 tokens or more issues the aux card's chain over its
live rows alone: the host waits for the rank card's scatter (`rad_lane_host_mark` /
`rad_lane_host_wait`), reads the aux instance's row count, and sizes the two GEMMs and the gated
quantiser to it. The rows the other card serves were a workgroup each to skip on gfx1151 (17 of the
gate_up GEMM's 28 ms at 4096 tokens). Same results; prefill went from 1.78K to 2.12K t/s on the
static order. `RADIANCE_AUX_LIVE_ROWS=N` moves the threshold, `0` turns it off.

### The tiled order (`RADIANCE_AUX_TILED=1`, `mistrallarge5`)

The aux card reads its experts from memory it shares with the CPU, in the container's order: a row
a weight column. NemoChonk-Nano's down projection is 768 rows of 2048 bytes, so the sixteen columns
of a WMMA tile are sixteen cache lines exactly 2048 bytes apart -- one cache set, eight pages -- at
every 128 of K. With `RADIANCE_AUX_TILED=1` the aux card's down planes are rewritten once, before
the first pass, in the tiled order: sixteen rows interleaved a 128 of K at a time (64 bytes of codes,
4 of exponents), so a tile's 128 is one contiguous kilobyte. The plugin asks for it
(`rad_aux_tile`, about 15 ms a layer on sixteen threads), the down GEMM is declared with
`w_tiled: 1`, and an adaptive exchange translates the plane on its way to and from the rank's card,
where the container's order stays (about 1.35 ms an exchange, as before). Same results, bit for
bit: the answers of a static server without it and of an adaptive one with it are the same
characters.

It is worth 20% of the aux card's down GEMM at a real-text prefill pass's share (8.5 to 6.8 ms for
12000 rows of 370 experts), a third at half that share. The decode kernel reads the same bytes at
other addresses, 17% slower on its own (151 to 177 us for 14 rows); a converged adaptive placement
leaves the aux card so few rows that a decode step does not move (26.6 against 26.6 ms), an
unadapted one loses 3%. The gate_up planes stay as they are: their rows are 384 bytes and gain
nothing.

### The aux card's expert GEMM on gfx1151

What bounds `moe_gemm_mxfp4a8` at prefill heights on the 8060S is the number of distinct pages and
cache sets a wave touches, not its arithmetic and not its bytes (`halo_moe_mxfp4.hip` has the
measurements). A real-text pass hands the aux card about 12000 of its 40960 routed rows, over 310
experts and 920 sixteen-row tiles, very unevenly (`RADIANCE_AUX_LIVE_LOG=1` prints it a pass;
`HALO_PERF_ZIPF=8` deals the isolated bench the same way, and the bench's exponents are the
checkpoint's 119..122, where no group takes the software fold). The kernel therefore holds a ROW
of the tile in a lane -- the weights are the WMMA's A operand -- and four column tiles in a wave:
one gather of the sixteen activation rows serves 64 columns, and a row's sums are stored 128
contiguous bytes at a time. 9.7 + 10.3 ms a pass for the two projections became 7.0 + 6.8.

Things that did not help, so they need not be tried again: more rows of a run a wave (the weights
read once for two tiles), LDS as a staging area for the rows (slower than the gather it saves),
loads issued a 64 of K ahead of their use, huge-page host memory for the planes, and a 128 of K
split in smaller loads (a wave must compute at least eight WMMA steps between two waits).

## Environment variables

All of these are fork-only. Defaults are what the fleet runs.

| variable | default | effect |
|---|---|---|
| `RADIANCE_AUX_PERM` | unset | Hot-first expert permutation file (above). |
| `RADIANCE_WARMUP` | on | Before the server listens, run one synthetic prompt of a whole step plus one of 600 tokens, so the first request isn't cold (+3 s of startup). `0` skips it. |
| `RADIANCE_MOE_PASS_ROWS` | `max-num-batched-tokens / 2` | Rows per MoE pass in the aux pipe (a multiple of 64). Wider passes read the aux experts less often per token. |
| `RADIANCE_AUX_DMA_ROWS` | `64` | From this many rows up, the aux card's expert output is copied into VRAM by DMA on a separate lane instead of read over the link. `0` turns it off. |
| `RADIANCE_AUX_R_EXPERTS` | unset | Older override for `aux-split` on `qwen4exp`. |
| `RADIANCE_AUX_ADAPT` | unset | `1`: adaptive placement (above). `_HALF` (40960 selections), `_DECODE` (8), `_RATIO` (1.5), `_MIN` (64), `_MS` (400), `_SHARE` (0.06), `_BURST` (1000 ms) tune it; `_MAX` and `_DUMP` are for checking it. |
| `RADIANCE_AUX_ADAPT_WANT` / `_URGENT` | `0.85` / `3` | The exchange budget's share grows by a tenth of itself for each point the rank card's recent share of routed rows is under `_WANT`, up to `_URGENT` times: generation after a change of workload recovers in two replies instead of four. |
| `RADIANCE_AUX_ADAPT_VERBOSE` | unset | Logs, every 10 s, the rank card's share of routed rows a split layer and how many slots hold 90% of each layer's recent routing. |
| `RADIANCE_AUX_SPLIT_LAYERS` | unset | `mistrallarge5`: the split a MoE layer (comma separated, multiples of 4, at most layers x `aux-split` in all). NemoChonk-Nano's first six MoE layers route far more widely than the rest (90% of the rows need about 300 slots there, 50-150 further on); a split that follows it evens the shares (83-95% everywhere instead of 63-98%) but measured no faster, generation being bound by the rank's card. |
| `RADIANCE_AUX_LIVE_ROWS` | `256` | Tokens from which a pass issues the aux chain over its live rows only. `0` turns it off. |
| `RADIANCE_AUX_TILED` | unset | `mistrallarge5`: `1` puts the aux card's down experts in the tiled order (above). Needs an aux kernel library whose `moe_gemm_q` takes `w_tiled` (libhalo). |
| `RADIANCE_AUX_LIVE_LOG` | unset | Logs, for every pass that reads its live count, what the aux card's GEMMs are handed: live rows, experts touched, sixteen-row tiles, the longest run. |
| `RADIANCE_AUXPIPE_OFF` | unset | Turns off the pipelined prefill (two pieces per step, so the cards overlap). For debugging. |
| `RADIANCE_AUXPIPE_NOQP` / `RADIANCE_AUXPIPE_NOPRE` | unset | Turn off per-piece attention, or the early projections, in the aux pipe. For debugging. |
| `RADIANCE_AUX_MOE_OFF` | unset | Keeps the aux device loaded but runs the MoE on the rank's card. For debugging. |
| `RADIANCE_AUX_NOCHAIN` | unset | Turns off chained launches beside an aux device. |
| `HALO_MOE_I8` | `1` | `libhalo`: the w4nl expert down projection against an int8 activation runs on int8 WMMA, with the codebook at libr4d's int8 levels. That is 17-22% faster than f16 at the kernel. `0` selects the exact f16 levels and upstream's T ≤ 4 decode GEMV. Upstream's own int8-*expert* path (`W4 5`, IQ8R experts) is separate, and the toggle does not change it. |

## The iGPU alone

Flash-Next also runs on the 8060S by itself (`HIP_VISIBLE_DEVICES=1`, `kernels: libhalo,libavx,libref`,
no aux keys). Measured 2026-11-21, int8 vs `HALO_MOE_I8=0`:

| | int8 (default) | exact f16 + GEMV |
|---|---|---|
| decode, no MTP | 34.3 t/s | 34.4 t/s |
| decode, MTP 3, one stream | 51.9 t/s (acceptance 0.477) | 54.8 t/s (0.499) |
| 4 streams, MTP 3 | 113.5 t/s | 111.5 t/s |
| prefill 3K / 15K | 1356 / 1490 t/s | 1323 / 1451 t/s |

With every expert at int8 levels, draft acceptance drops about 4.5%. For a single-stream iGPU-only server,
`HALO_MOE_I8=0` is the better choice. In the split, where only the aux part runs int8, the two are equal.

## Performance (R9700 + 8060S)

Qwen3.8-Flash-Next IQR-V4 in the fleet (`aux-split: 180`, hot-first, MTP 3 with suffix drafting):

- prefill: about 4.9K / 4.8K / 4.7K t/s at 3K / 15K / 60K tokens
- decode: about 117 t/s for one stream; about 223 t/s aggregate at 4 and 8 streams
- back on the card in about 6 s after a 27B in the same fleet; a cold load takes 29 s

For comparison, Flash-Next on the R9700 alone streams its experts over the link: about 22 t/s decode
and 370 t/s prefill. Against that run as the reference, the split's KLD is about 0.008 on the short
and long corpora.

## Known issues

- **A GPU memory fault at startup, about 1 start in 14.** It happens in `r4dchain_copy16` on device
  0, during the warm-up's 8192-token prompt. It is most likely the lane-1 DMA of the aux experts'
  output (`MoeQ::pass_aux`). Restarting fixes it. Not yet fixed.
- Only `qwen4exp` (routed experts, with shared experts and rotated experts) has an aux path. Other models ignore `aux-device`.
- The aux card serves a layer's experts the way the rank's card does since 2.9: one grouped GEMM
  per projection for each rate cohort. A layer with experts at mixed rates works with
  `aux-split: 0`. Under a split, each side's experts must keep each rate in one run of the expert
  order. If they don't, the layer is refused by name.
- Per-expert biases (`experts_gate_up_bias` / `experts_down_bias`) aren't served beside an aux
  device. Such a layer is refused at load with a message naming it. Flash-Next has none. Use
  `RADIANCE_AUX_MOE_OFF=1` to run such a model.
- A prefill step with a prefix-cache checkpoint inside it runs the aux layer's MoE as two passes
  split at the checkpoint, because the aux card can't read the routed GEMMs' `split` operand. This
  matches the rank card's arithmetic for a step that ends at the checkpoint.
- One aux card per process. A fleet can hold several models, but only those that set `aux-device`
  use the card. Since 2.9 upstream's fleet also lists the iGPU as a card. The fork refuses a model
  whose `cards:` names another model's aux card, and leaves the aux card out of the pool that
  unpinned models are placed on.
- 2.9 port, `libhalo`: upstream's int8-expert gate_up kernel for long K (`W4 5`, used by IQ8R
  containers) is built in the fork's form, where the kernel is the body. It takes 208 VGPRs where
  upstream's takes 182 (occupancy 7 instead of 8). This matters only for int8-expert models on the
  8060S, and has not been measured.

## For plugin authors

The fork adds these functions to the plugin ABI (`abi/rad_builder.h`, `abi/rad_runtime.h`), on top
of upstream's ABI 50. It adds no struct fields, so the layout fingerprint is upstream's. The arch
plugins here need this fork's core:

- `rad_aux_device`, `rad_aux_split`, `rad_aux_window`
- `rad_buf_aux_local`
- `rad_lane_mark`, `rad_lane_wait_mark`, `rad_lane_stream`

(`rad_weights_epoch` is gone since the 2.9 port. Hot-first uses upstream's `expert_ids` and
`rad_weight_row_order`.)

An aux op is issued on lane 2, the aux card's stream. Buffers the aux card reads must be in the host
domain, because it never reads the rank's VRAM.

## Kernel checks

The aux card's expert GEMM alone, as a split layer's pass deals it (rows, live rows, experts):

```sh
HALO_PERF_ZIPF=8 build/bin/halo_selftest kernels/libhalo.so --perfmxmoe 370 12000 12000 30   # a prefill pass's share
build/bin/halo_selftest kernels/libhalo.so --perfmxmoe 360 50 14 200                        # a decode step's
```

`HALO_PERF_WTILED=1` hands it the experts in the tiled order, `HALO_PERF_PAD[_A|_Y|_W]=bytes` spaces
the rows of the activation, output and weight planes, `HALO_PERF_E8M0=base,span` moves the exponent
bytes (`122,8` reaches past 1, where every partial tile folds in software: three times slower, and
not what the checkpoint holds), `HALO_PERF_HUGE=1` puts the planes in huge-page host memory.

Upstream folded libhalo's selftest into `r4d_selftest` (`bin/halo_selftest` is a symlink to it). The
fork's old `--moetp1 --perfmoeiqr` shape, Flash-Next's whole-expert gate_up as the aux card runs it,
is now an environment choice:

```sh
R4D_PERF_IQR_SHAPE=flashtp1 build/bin/halo_selftest --perfmoeiqr 4096 20 320 5 0 8
```

The fused clamp and quantiser of the aux arm, against libref (seven cases, to the bit):

```sh
build/bin/halo_selftest kernels/libhalo.so --case relu2_clamped_quant_fp8_g32
```

## Keeping up with upstream

`main` here is upstream plus the fork's commits, kept by merging (not rebasing) upstream's `main`:

```sh
git remote add upstream https://codeberg.org/StillDeadcode/radiance.git
git fetch upstream && git merge upstream/main
```

Upstream changes to `libhalo/halo_moe_gemm_q.hip`, `arch/common/rad_block_moe_q.h`,
`arch/qwen4exp_fp8/`, `core/engine_bringup.cpp`, `core/engine_load.cpp` and `core/config.cpp` (the
option table) are where conflicts usually show up. Before merging, run a trial merge:
`git merge-tree --write-tree --name-only HEAD upstream/main`.

Upstream's releases are single squashed commits, so a plain `git merge` of a release tag takes the
previous release as the base and conflicts on every file the fork's base changed (51 files for
2.11.0). Name the base the branch was actually written on:

```sh
T=$(git merge-tree --write-tree --merge-base=<the branch's upstream base> HEAD v2.11.0)
git read-tree -m -u HEAD "$T"     # then resolve what merge-tree listed, and commit with both parents
```

The 2.11.0 merge conflicted in `abi/rad_op_schemas.h`, `arch/common/rad_block_moe_q.h`,
`arch/mistrallarge5/`, `core/engine.cpp`, `docs/OPS.md` and `tests/mistrallarge5_moe_test.cpp`;
upstream also removed shape functions `libhalo` named (`rad_gpu_shapes.h`), which only the link
shows.

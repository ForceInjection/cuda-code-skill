# PTX ISA 9.3 → 9.4 Delta (CUDA 13.4)

What changed in PTX ISA 9.4, distilled for kernel generation decisions.
Source of truth: `../cuda-knowledge/references/ptx-docs/13-release-notes/13.1-changes-in-ptx-isa-version-9.4.md`.
Semantic changes vs 9.3: **none** — everything below is additive.

**Applicability before you generate**: most 9.4 additions target newer
architectures. `tcgen05.*` needs Blackwell+ Tensor Core Gen5; `fabric.*`
needs CFT-capable hardware; packed FP8/FP6/FP4 scalar math needs the
target's support matrix. Always grep the linked local doc for the
instruction's *Target ISA Notes* before emitting — never rely on this
summary alone for arch eligibility.

## 1. New architectures

`sm_107`, `sm_107f` (family-specific), `sm_107a` (arch-specific) added
as `.target` values. Details: `ptx-docs/11-directives/11.1.2-ptx-module-directives.target.md`.

## 2. New instruction families

| Family | Instructions | What it's for |
|---|---|---|
| Sparse compression | `spcompress`, `spdecompress` | compress/decompress sparse metadata+data in shared/global. Docs: `ptx-docs/9-instruction-set/9.7.10.30-data-movement-and-conversion-instructionsspcompress.md`, `...31-...spdecompress.md` |
| Cache priority | `applypriority.async.bulk[.tensor]` | set eviction priority on bulk data. Doc: `9-instruction-set/9.7.10.17-*` … `9.7.10.19-*` |
| Fabric (CFT) | `fabric.try_get/try_put/try_red.async.tensor`, `fabric.try_atom`, `createpolicy.range.fabric` | compute-fabric transport ops. Chapter: `ptx-docs/9-instruction-set/9.7.11-fabric-instructions.md` |

## 3. Scalar packed math (broad interest)

`add`, `sub`, `mul`, `fma` now accept `.f16x2` / `.bf16x2` / `.f32x2`
and FP8/FP6/FP4 x4 packed types — 2-way/4-way SIMD arithmetic without
tensor cores. Docs:
`9-instruction-set/9.7.5.1-...add.md`, `9.7.5.2-...sub.md`,
`9.7.5.3-...fma.md`, `9.7.5.4-...mul.md` (mixed-precision chapter).
Pair with the new `cvt` types below for FP8 elementwise pipelines.

## 4. `cvt` conversions — new types and qualifiers

- `.ue5m3x2` destination type (pairs with `__nv_fp8_ue5m3` in
  cuda-math-docs — new UE5M3 format)
- `.rz` rounding for `.e4m3x2`, `.e5m2x2`, `.e2m3x2`, `.e3m2x2`, `.e2m1x2`
- `.pzo` qualifier (preserve-subnormal-to-zero behavior — check
  semantics in the cvt doc)
- `.scaled::n1::ue8m0` for block-scaled conversion (MX formats)

Doc: `ptx-docs/9-instruction-set/9.7.10.24-data-movement-and-conversion-instructionscvt.md`

## 5. Comparison / selection

`set` gains `.u8x4`, `.s8x4`, `.u16x2`, `.s16x2` packed types.
Docs: `9-instruction-set/9.7.7.1-*set.md`, `9.7.8.1-*set.md`.

## 6. mbarrier / TMA multicast

`.multicast::cluster::32b` qualifier added to `mbarrier.expect_tx`,
`mbarrier.complete_tx`, `mbarrier.arrive`, `mbarrier.arrive_drop`,
`cp.async.bulk`, `cp.async.bulk.tensor`, `tcgen05.commit` — 32-byte
granularity cluster multicast for TMA loads.
Doc: `9-instruction-set/9.7.15.16-...mbarrier.md` and the
`cp.async.bulk` sections under `9.7.10.28-*`.

## 7. tcgen05 (Tensor Core Gen5) extensions

`.spcompress` on `tcgen05.ld[.red]`; `UE5M3` scale type and
`.kind::ti16` on `tcgen05.mma[.sp|.ws|.ws.sp]`; `.exclusive` on
`tcgen05.alloc/dealloc`; `.decompress::lut::b` and `.collector::b::*`
on `tcgen05.mma`; `.sync_restrict::shared::read::mma::a` on
`tcgen05.commit`. Chapter:
`ptx-docs/9-instruction-set/9.7.18-tensorcore-5th-generation-family-instructions.md`.

## 8. Memory system

- `ld` gains `.proxy::readonly`; `prefetch` gains `.valid_addr` and
  `.L1::32B`; `cp.async.bulk.prefetch[.tensor]` gains
  `.level::eviction_priority`
- `.override::global_address` / `.override_attribute` on
  `cp.async.bulk.tensor` / `cp.reduce.async.bulk.tensor` /
  `cp.async.bulk.prefetch.tensor`
- `.im2col_no_offs::w` on `cp.async.bulk.tensor` /
  `cp.reduce.async.bulk.tensor` (see
  `5-state-spaces-types-and-variables/5.5.5-im2colwim2col_no_offswandim2colw128modes.md`)
- `atom`, `red`, `cp.reduce.async.bulk`, `multimem.cp.reduce.async.bulk`
  gain `.noftz` with `.f32`
- `ldmatrix` gains `.s8.s4` for `.m8n16`
- `fence.proxy.async::generic` gains `.sync_restrict::shared::cluster::read`;
  `fence.proxy` gains `.acquire`/`.release` with `.alias`

## 9. Per-CTA global memory

New directive `.minperctamemory` plus special registers
`%perctamemoryoffset`, `%perctamemorysize`. Docs:
`ptx-docs/10-special-registers/10.34-special-registersperctamemoryoffset.md`,
`10.35-...perctamemorysize.md`, `11-directives/11.4.10-*minperctamemory.md`.

## 10. Debug / source mapping

`.loc_intermediate` directive and `.nv_intermediate_source_section`
construct for intermediate-IR source location mapping. Docs:
`ptx-docs/11-directives/11.5.5-*loc_intermediate.md`, `11.5.6-*nv_intermediate_source_section.md`.

---

## Generation checklist

1. Is the feature arch-eligible for the requested `-arch`? Grep the
   instruction doc's *Target ISA Notes* (e.g.
   `grep -A3 "Target ISA Notes" ptx-docs/9-instruction-set/<file>`).
2. FP8 elementwise: prefer `add/sub/mul/fma` packed forms + `cvt.ue5m3x2`
   over round-trips through f32 where the target allows.
3. TMA multicast paths: `.multicast::cluster::32b` changes mbarrier
   transaction accounting — re-read
   `9-instruction-set/9.7.15.16-...mbarrier.md` before combining with
   `expect_tx`.
4. Cross-check toolchain: nvcc must be CUDA 13.4+ to accept 9.4 features
   (a 13.3 toolchain rejects them; PTX 9.4 features also require
   sm_100a/sm_103a/sm_107-class targets for the Blackwell-specific
   groups above).

# DyadLang Verification & Causal Graph (`8b-is/kolibry`)

Formal `.dyad` model (`KolibryTieredMoE`), bipartite causal topology graph, and `DyadZeroToHero v0.2.1` verification receipt for `kolibry`.

## Verified Invariants

- **`kolibry_mtk_trajectory`**: `13`-point `ModelingToolkit` `Tsit5()` trajectory over `hit_gpu`, `miss_cold`, and `tok_per_sec` (`PASS`).
- **`cache_residency_partition`**: Exact partition conservation `hit_gpu + miss_cold == 1.0` across `HotGpu`, `WarmRam`, and `ColdStorage` (`PASS`).
- **`kolibry_steady_throughput`**: Steady Apple Silicon Metal ALU `pack5` equilibrium throughput verified >= `185 tok/s` (observed `188.87 tok/s`, `PASS`).
- **`constellation_percolation_supercritical`**: `13`-repo `8b-is` / `peterlodri-sec` hypergraph exact `Rational{BigInt}` Molloy-Reed percolation ratio `kappa > 2.0` (`PASS`).

## Artifacts

- [kolibry_tiered_moe.dyad](./kolibry_tiered_moe.dyad): Differential + algebraic `.dyad` specification
- [kolibry_tiered_moe_graph.svg](./kolibry_tiered_moe_graph.svg) / [kolibry_tiered_moe_graph.json](./kolibry_tiered_moe_graph.json): Bipartite causal graph & SCC audit
- [verification_receipt.json](./verification_receipt.json): Machine-readable verification receipt

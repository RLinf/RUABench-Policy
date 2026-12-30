# RUABench Policy source snapshots

Keep this branch to make the pinned sources available. Its parent commits hold the individual checkouts used by `python -m infra.sources`. Each snapshot contains one source tree with its original notices. The default branch and recipe code have separate histories.

| Source | Snapshot | Original repository | Original revision |
| --- | --- | --- | --- |
| `openpi` | [`eb693e2cbf14`](https://github.com/RLinf/RUABench-Policy/tree/eb693e2cbf14cc2a214a919b38bfaaed383a091e) | `Iron-Wph/openpi` | `b1d72f6c071a2451f182e465dd5bc635821e64fb` |
| `gr00t` | [`efaa178437f4`](https://github.com/RLinf/RUABench-Policy/tree/efaa178437f4f6e20783f48e18cf1a15911bd734) | `Iron-Wph/Gr00t` | `441d02d2b740647c104081b7d65cd921b0df1175` |
| `fastwam` | [`bda2d1f8c99c`](https://github.com/RLinf/RUABench-Policy/tree/bda2d1f8c99c4d2ca4210a26fcceb6d64e23f060) | `Iron-Wph/FastWAM` | `27c4fed1f590a44c25de07bced3f343670a416f8` |
| `rlinf` | [`c7e79f0dddb4`](https://github.com/RLinf/RUABench-Policy/tree/c7e79f0dddb43b250e32eec45a265b1e037f5de7) | `Iron-Wph/RLinf_v0.4` | `a7604ecad48877d2cfe0e296455eec87202475f9` |
| `dexhand` | [`9ab60d5dfc09`](https://github.com/RLinf/RUABench-Policy/tree/9ab60d5dfc09b188494b1095ba51177c0bfb2828) | `Iron-Wph/RUABench-DexHand` | `46568680ad6da895bdaad339cbd0a76720a88988` |
| `dexjoco` | [`946c426a9c7f`](https://github.com/RLinf/RUABench-Policy/tree/946c426a9c7ffedeb376d1cd7fc997db2f079e42) | `dexjoco-x/DexJoCo-X-public` | `47f2c990cd06a9e45743121b5c4dd86e5f9ff0b2` |
| `wave_gr00t` | [`e1bb3b6fbd36`](https://github.com/RLinf/RUABench-Policy/tree/e1bb3b6fbd362a8406b81d47853d08dd2fd00b22) | `NVIDIA/Isaac-GR00T` | `708617f5716c63fc0a327391492ea2b91977ae90` |

The DexJoCo-X snapshot includes the Wave01 π0.5 training and adapter files, supporting metadata and license notices. It omits simulator assets and data. All other snapshots preserve the original Git trees. Git LFS payloads and submodule checkouts are outside this source archive. The recipes use the tracked source code only.

All source rights remain with the respective authors. Consult the license and notice files in each snapshot. This index grants no additional permissions.

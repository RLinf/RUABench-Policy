# Being-H training adaptations

Upstream: https://github.com/BeingBeyond/Being-H

Pinned revision: `27ec67b84ac6c8e55f95408205e1ad7ba8bec253`.

The following files derive from Being-H and retain Apache-2.0, with the full license in [LICENSE](LICENSE):

- `training/beingh/train_native_loop.py`: based on `Being-H05/BeingH/train/train.py`. DexJoCo-X changes resumed update numbering, checkpoint intervals, schedule length and RNG restoration. Existing upstream copyright headers are retained.
- `training/beingh/dense_beingh_methods.py`: adapted `BeingH` forward/action methods with dense packed attention and valid-action masking.
- `training/beingh/dense_qwen_methods.py`: adapted Qwen attention methods with the MUSA dense attention implementation.

Copyright (c) 2025 Bytedance Ltd. and/or its affiliates.
Copyright (c) 2026 BeingBeyond Ltd. and/or its affiliates.
Modifications for DexJoCo-X, 2026.

Other adapter files are original DexJoCo-X code under the repository's MIT license. The upstream model package is fetched separately by `training/bootstrap.py`. This release does not include pretrained or fine-tuned weights.

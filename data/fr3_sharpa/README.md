# FR3 recordings

Use the [single-arm-sharpa release](https://huggingface.co/datasets/RLinf/RUABench/tree/9ce114c78024c1b47702dbff50fa52e2c0382135/data/single-arm-sharpa) under `$RUA_DATA/data/`. Each episode needs `trajectory.hdf5`, `external.mp4` and `wrist.mp4`. To fetch the 401-frame episode used by the smoke check, follow the [download setup](../README.md#download-only-what-you-need) and run

```bash
python -m rua_policy.download fr3_sharpa --smoke
```

Look for `W-U08/warehouse/episode_000001_seed_000000`. The selector records the original episode and seed digits in `episodes.jsonl` and checks all three files against the download manifest.

## Recording checks

The adapter reads the instruction and success outcome directly from HDF5 attributes. The task, scene and seed must match the selected episode. It checks the SharpaDex joint layout, radians, 20 Hz frame times, terminal frame and both videos.

| HDF5 dataset | Meaning |
| --- | --- |
| `observations/qpos` | Measured 65-column joint state |
| `action` | Applied 65-column absolute joint setpoints |
| `observations/qpos_valid`, `action_valid` | Per-frame masks marking the 29 active columns |
| `timestamp`, `done` | Sample time in seconds and terminal flag |

The right arm uses columns `29:36` and the hand uses `36:58`. The 29 active values must be finite and their names must match the [DexHand joint order](https://github.com/Iron-Wph/RUABench-DexHand/blob/b9a5d9a5ff5ed9570bc7f3895a7032001e1e51ee/rbench_cuda/joints.json).

## Preparation outputs

Each model gets its own workspace. The adapter translates the HDF5 attributes into DexHand metadata, creates a frame index from the timestamps and links the source datasets under the names required by the [upstream loader](https://github.com/Iron-Wph/RUABench-DexHand/blob/b9a5d9a5ff5ed9570bc7f3895a7032001e1e51ee/rbench_cuda/data.py#L40-L86). It links the two videos and saves the first observation for inference. Keep the downloaded files in place.

- π0.5 uses DexHand's RGB and joint cache with training-set normalization and a masked left wrist.
- GR00T uses DexHand's LeRobot v2.1 converter, linked videos and native statistics. Each episode needs at least 25 frames.

See [the model recipes](../../fr3_sharpa/README.md) for dependencies and commands.

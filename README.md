# CoMem-Fine reproducibility package

CoMem-Fine registers a current LiDAR submap to a fixed map reference. CoMem-Fine A1 fuses up to three earlier submaps. CoMem-Fine A2 additionally calibrates fine matching scores. All three methods in the core comparison share the HOTFLoc++ encoder, original Top-20 retrieval and MSGV reference selection.

## 3D registration examples

![Oblique views of the same reference map and current LiDAR submap under HOTFLoc++, A1 and A2, in CS-Karawatha, Riverside and DCC](results/registration-gallery/highlights.webp)

Blue-gray points are the reference map. Orange points show the current submap at the predicted pose. Each row uses the same input points, camera and scale across methods. Numbers above the panels show translation and rotation error. A1 and A2 both recover the CS-Karawatha example. In the Riverside and DCC examples, A2 is the only method to meet the registration success threshold.

[All 12 examples from the paper and case metadata](results/registration-gallery/README.md)

![Paired registration gains](results/paired-registration-gains.png)

## 1. Audit the reported results with Python 3

Run from the repository root. This step works without Docker, a GPU or a dataset download.

```bash
sha256sum -c weights/sha256.txt
python3 scripts/verify-review-results.py
python3 paper/build-experiment-tables.py
python3 paper/build-runtime-table.py
```

- `records/*.jsonl.gz` contains 66,897 stored query/reference records, of which 62,026 enter the main cohorts after the suite-specific coverage filters. Each record identifies the query, history, Top-20 references, MSGV order and selected reference. It contains the predicted source-to-reference poses and their translation and rotation errors for HOTFLoc++, A1 and A2. Failed registrations are included.
- The verifier recomputes the standard (<2 m and <5°) and strict (<1 m and <2°) success counts, checks the stored reference identities and reproduces the Wild-Places sequence-pair averages before and after the training-overlap filter.
- `records/splits.json` records the training and validation IDs, reference and history IDs, and the saved training draw order. A1 used 346 distinct training submaps with history. A2 used 462 distinct training submaps, including the A1 training set. QCAT (753) and the Samford validation split (208) participated in A2 checkpoint selection. Full Samford and CS-Karawatha include overlapping observations. Riverside and DCC were held out from training and model selection for the added modules.
- `docs/results/comem-fine-paper-followup-v1/` contains the archived aggregates for the common-subset CS comparisons, reference-selection audit and external methods. `records/runtime/` contains the per-query timing and peak CUDA-memory measurements used for the runtime table. The two table builders regenerate these LaTeX table entries from the archived results.

## 2. Re-run the fixed-reference backend on a Riverside example

The test loads the original stage-2 MulRan HOTFLoc++ checkpoint and the supplied CoMem-Fine additions. It encodes the current, history and reference point clouds, estimates the history-to-current transforms, then runs HOTFLoc++, A1 and A2. It compares all three output pose matrices against the archive.

1. Obtain the Ouster scans from [MulRan Riverside 01 and 02](https://sites.google.com/view/mulran-pr/download). The required file names are in [the example record](records/riverside-smoke.json). Set `MULRAN_ROOT` to the parent directory of `Riverside` (so that the full path reads `${MULRAN_ROOT}/Riverside/Riverside_02/Ouster/…`).
2. Obtain `hotfloc++_mulran_stage2_e60.ckpt` from [HOTFLoc++ pre-trained weights](https://github.com/csiro-robotics/HOTFLoc#pre-trained-weights) and place it in `third_party/HOTFLoc/weights/`. The upstream checkpoint hash is in [weights/upstream.sha256](weights/upstream.sha256). A1 contains only the learned additions. The official pretrained weights are kept in the official distribution.
3. Use Docker with NVIDIA GPU access. The original environment used CUDA 12.1, PyTorch 2.1.1 and an RTX 3070. Build the image and run the recorded example.

```bash
docker build -f docker/hotfloc/Dockerfile -t comem-fine:cu121 .
docker run --rm --gpus all --shm-size 4g --network none \
  -e CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  -e PYTHONPATH=/workspace/Multi-Agent-SLAM:/workspace/Multi-Agent-SLAM/third_party/HOTFLoc \
  -v "$PWD:/workspace/Multi-Agent-SLAM:ro" \
  -v "${MULRAN_ROOT:?Set MULRAN_ROOT}:/datasets/hotfloc/MulRan:ro" \
  comem-fine:cu121 python /workspace/Multi-Agent-SLAM/scripts/replay-fixed-reference.py \
  --mulran-root /datasets/hotfloc/MulRan
```

The sample was chosen as the first eligible archived Riverside query with three history submaps in sorted order. On the reference hardware the replay matched all three archived matrices exactly. The script allows an absolute tolerance of 0.0005 per matrix entry.

## 3. Data sources and scope

- [CS-Wild-Places](https://data.csiro.au/collection/csiro:64896), [Wild-Places](https://doi.org/10.25919/jm05-g895) and [MulRan](https://sites.google.com/view/mulran-pr/download) are downloaded from their maintainers. See [the HOTFLoc++ setup and evaluation instructions](third_party/HOTFLoc/README.md) for upstream preprocessing and protocol weights. The reference-selection records identify the exact files used in the paper runs.
- The CPU audit re-aggregates archived errors and the GPU example re-runs fixed-reference registration. Full raw-data preprocessing, retrieval, ablations and retraining use additional dataset-specific archives and research scripts. Those workflows have not been revalidated from a fresh clone of this package.
- The original frozen benchmark and training scripts included here document the numerical protocol and its dependencies. They expect the original archive layout. Figure and table generators operate on the compact archives described above.

HOTFLoc++ is based on the pinned upstream commit `6153927e634bf22c5d0355a626806565ce52bd2c`. See [third_party/HOTFLoc/LICENSE](third_party/HOTFLoc/LICENSE) and [NOTICE](NOTICE.md).

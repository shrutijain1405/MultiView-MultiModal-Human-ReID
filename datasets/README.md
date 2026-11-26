# Video datasets

| Directory | Video | Annotations |
| --- | --- | --- |
| [drone-thermal-clipped-v1](drone-thermal-clipped-v1/manifest.json) | 20:35 downward-looking thermal clip, 640 × 512, 30,874 frames | User-accepted ground truth, 22 identities, 72,410 enabled rows |
| [ground-robot-near-ir-v1](ground-robot-near-ir-v1/manifest.json) | Full RealSense near-IR recording, 848 × 480, 30 fps, 22,544 frames | Unreviewed Label Studio annotation export, 15 identities, 28,644 enabled rows |

Each directory contains `ground_truth.json` in the evaluator's shared schema. Use one-based presentation frame numbers, decoded presentation timestamps, and native pixel `[left, top, width, height]` boxes. The robot annotations were converted from percentages with their original identity and enabled flags preserved.

## Get the video files

Install [Git LFS](https://git-lfs.com/) before cloning. In an existing checkout with an LFS remote, run this from the repository root.

```bash
git lfs install --local
git lfs pull
git lfs fsck --objects --pointers
```

The full robot MP4 is at `datasets/ground-robot-near-ir-v1/source_video.mp4`. The working drone MP4 exceeds GitHub's 2 GB per-object limit on Free and Pro. It is stored as two byte ranges, with their order, sizes and SHA-256 hashes in its manifest. Run this once to assemble the unchanged MP4 from the repository root. [GitHub LFS file limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage)

```bash
drone=datasets/drone-thermal-clipped-v1
cat "$drone/source_video.mp4.part01" "$drone/source_video.mp4.part02" > "$drone/source_video.mp4"
printf '%s  %s\n' \
  12fb4614615808f33b7efbc390a967091da4ae4eaca3aa6ba658ff2bdf8094f2 \
  "$drone/source_video.mp4" | sha256sum --check
```

The drone JSON preserves the original accepted release byte for byte. Its embedded video hash refers to the longer takeoff-trimmed source. The stored 20:35 video is a verified stream-copy prefix with identical decoded pixels and timestamps for every retained frame. All annotation rows fit that prefix, with both frame and time offsets equal to zero. Refer to the dataset manifest for both source hashes.

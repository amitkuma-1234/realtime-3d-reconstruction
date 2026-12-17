# Real-time 3D Reconstruction from a Single Video (SLAM + AI depth)

[![tests](https://github.com/amitkuma-1234/realtime-3d-reconstruction/actions/workflows/ci.yml/badge.svg)](https://github.com/amitkuma-1234/realtime-3d-reconstruction/actions/workflows/ci.yml)

**Interactive 3D results (orbit, zoom, view in AR on a phone): <https://amitkuma-1234.github.io/realtime-3d-reconstruction/>**

This project turns an **ordinary RGB video**, such as a phone recording, into a **coloured 3D mesh while the
video streams**. It does not need a depth sensor. Camera poses come from my
[monocular visual SLAM](https://github.com/amitkuma-1234/monocular-visual-slam). Dense geometry comes from the
**Depth Anything V2** network (PyTorch, HuggingFace Transformers) running on the GPU. Each AI depth map is aligned
to the SLAM map, filtered for multi-view consistency, and fused into a TSDF volume. The result is a mesh in glTF
format that opens in any browser or in AR.

<p align="center"><img src="docs/preview_fr1_xyz.gif" width="760" alt="left: tracked camera, right: AI depth of the latest keyframe"></p>

| Reconstruction of TUM `fr1_xyz` (desk) | Reconstruction of TUM `fr1_desk` (two desks, fast motion) |
|---|---|
| ![](docs/fr1_xyz_mesh.gif) | ![](docs/fr1_desk_mesh.png) |

## Pipeline

```mermaid
flowchart LR
    subgraph tracking thread
      A[video frame] --> B[monocular SLAM<br/>pose + sparse map]
    end
    B -- keyframe --> C
    subgraph mapping thread
      C[Depth Anything V2<br/>relative depth, fp16 GPU] --> D[robust scale + shift fit<br/>to SLAM map points]
      D --> E[smooth local scale<br/>correction 4x3 grid]
      E --> F[edge filter +<br/>multi-view consistency]
      F --> G[TSDF fusion<br/>Open3D]
    end
    G --> H[mesh: clean, level,<br/>decimate, glTF]
```

1. **Camera tracking**: keyframe SLAM (ORB, PnP-RANSAC, local bundle adjustment) gives each keyframe a pose and a
   few hundred triangulated 3D points.
2. **AI depth**: Depth Anything V2 predicts *relative* inverse depth, correct only up to an unknown scale and shift
   that differ from frame to frame.
3. **Alignment**: the SLAM points visible in a keyframe are pixels with known depth. A RANSAC + Huber-IRLS fit
   of `1/z = s·d + b` makes the network output agree with the SLAM map. A smooth 4×3 grid of log-scale corrections
   then removes low-frequency shape errors (a flat desk that the network bends slightly). After this, every keyframe
   is in the same units.
4. **Filtering**: pixels on depth discontinuities and outside the undistorted image are dropped, and so are pixels
   whose depth is **not confirmed by the neighbouring keyframes** (each pixel is re-projected into ±2 keyframes and
   must agree within 5 %).
5. **Fusion**: TSDF integration (Open3D, voxel = scene depth / 200) and marching cubes. Small fragments are
   removed, the dominant horizontal plane is levelled (so the model stands upright in viewers and AR), the mesh
   is decimated, and it is exported as `.ply` and `.glb`.

**Two threads.** Tracking must not wait for the GPU. Keyframes go to a mapping thread that runs the network and the
fusion. The threads share only immutable snapshots: a keyframe's pose, its neighbours' poses and the sparse
depths, copied when the job is queued. Streaming speed went from 8.1 to 10–13 FPS on fr1_xyz with identical
accuracy. At the end, global bundle adjustment refines all poses and the volume is re-fused once (8–30 s).

## Results on TUM RGB-D (ground truth: Kinect depth + motion capture)

The pipeline only ever sees the RGB video. The TUM benchmark also provides Kinect depth and motion-capture poses,
which are used here **only for evaluation** ([`scripts/eval_tum.py`](scripts/eval_tum.py)). Monocular video has no
absolute scale, so one Sim(3) per sequence (from the SLAM trajectory) brings the result into metres, which is
standard practice. Reconstruction metrics compare surfaces sampled from each mesh with the reference
(Kinect depth fused with ground-truth poses, same voxel size and depth range).

| | fr1_xyz | fr1_desk |
|---|---|---|
| Depth AbsRel / δ<1.25 (keyframes) | **3.9 % / 98.9 %** | 5.4 % / 97.3 % |
| Mesh accuracy (median distance to reference) | **3.4 cm** | 4.5 cm |
| Mesh completeness (median) | 2.5 cm | 3.4 cm |
| F-score @ 5 cm / @ 10 cm | 0.63 / 0.76 | 0.58 / 0.78 |
| Camera ATE (SLAM, keyframes) | 1.2 cm | 6.6 cm |
| Streaming speed (whole pipeline) | 10–13 FPS | 8.4–9.5 FPS |
| Depth network / fusion per keyframe | 102–108 ms / 56–60 ms | 86–87 ms / 63 ms |

Measured on a laptop: Intel i5-13450HX, RTX 3050 6 GB Laptop GPU, Depth Anything V2 Base in fp16.
Speed varies by about ±15 % between runs, so ranges are shown.

**Where does the error come from?** An ablation swaps each part with ground truth:

| fr1_xyz mesh | accuracy | F@5cm |
|---|---|---|
| AI depth + SLAM poses (this pipeline) | 3.4 cm | 0.63 |
| AI depth + ground-truth poses | 4.1 cm | 0.59 |
| Kinect depth + SLAM poses | 1.1 cm | 0.92 |

Perfect poses do **not** help (depth and poses were aligned to each other in the SLAM frame), while perfect depth
does. **The depth network is the limiting factor, not the camera tracking.**

**What each step contributes** (fr1_xyz, same protocol):

| Variant | depth AbsRel | mesh accuracy | F@5cm |
|---|---|---|---|
| Depth Anything V2 **Small**, global scale/shift only | 4.1 % | 6.1 cm | 0.52 |
| **Base**, global scale/shift only | 4.1 % | 5.1 cm | 0.56 |
| Base + local scale correction | 3.9 % | 5.0 cm | 0.57 |
| Base + local correction + multi-view consistency (default) | 3.9 % | **3.4 cm** | **0.63** |
| Small + local correction + multi-view consistency | 4.0 % | 4.6 cm | 0.55 |

I also tried the *metric* indoor versions of Depth Anything V2 with a single scale factor. They were clearly
worse here (AbsRel 4.8–7.9 %, F@5cm 0.31–0.42), so the relative model plus SLAM alignment is the default.

## Quick start

```bash
pip install -r requirements.txt        # PyTorch (CUDA build recommended), transformers, open3d, vslam
python -m recon3d video my_room.mp4 --hfov 68 --out results/room --video
#   -> results/room/mesh.glb (open in a browser / Blender), mesh.ply, preview.mp4, summary.json
python -m recon3d tum data/rgbd_dataset_freiburg1_xyz --out results/fr1_xyz
python scripts/eval_tum.py data/rgbd_dataset_freiburg1_xyz --out results/eval_xyz     # the benchmark above
```

Tips for your own video: move sideways, not only rotate (SLAM needs parallax); 20–60 s at walking speed; avoid
blank walls. `--model small` runs faster and has an Apache-2.0 licence (see below).

### Web viewer + API

```bash
uvicorn recon3d.api:app --host 0.0.0.0 --port 8000
# open http://<pc-ip>:8000 on a phone: upload a video, watch progress, orbit the mesh, "View in your space" (AR)
curl -F "video=@room.mp4" -F "hfov=68" http://localhost:8000/reconstruct   # -> {"id": ...}
curl http://localhost:8000/jobs/<id>                                       # progress / result
```

One worker thread owns the GPU and loads the network once; jobs wait in a queue.
Docker: `docker build -t recon3d .` (CPU), or `--build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu121`
and `docker run --gpus all -p 8000:8000 recon3d` for CUDA.

## Tests

```bash
pip install -r requirements-dev.txt && pytest -q
```

21 tests, and CI needs no GPU or network weights. They cover the robust scale/shift fit (15 % outliers), the
local correction, depth→mesh fusion of a known wall, the consistency filter, levelling, mesh metrics, Sim(3) pose
conversion, the API, and an **end-to-end run on a ray-traced room** in both threaded and single-threaded mode, with a
stand-in depth network that has the same scale/shift ambiguity as the real one. The mesh must lie on the true walls.

## What I learned

* **Measure first, then improve.** The first version produced a nice-looking mesh with 6 cm median error. The
  ablation table showed that the depth network, not the poses, was the bottleneck. The improvements that mattered
  (larger model, multi-view consistency) came from that, not from tuning SLAM.
* **Use the right reference.** Comparing against a reference fused to 3 m when my pipeline stops at 2.6 m
  penalised completeness unfairly, so every variant now uses the same depth range and voxel size.
* **Concurrency with snapshots.** Sharing the live SLAM map between threads would need locks everywhere. Copying
  the few hundred values a fusion job needs, when it is queued, made the mapping thread purely functional.
* **Small things leak into geometry.** The undistorted TUM images have black borders. The network predicts "near"
  depth there, which would add a rim to the mesh, so those pixels are now masked. The first-difference regulariser
  in the local scale fit beat a "smarter" curvature penalty on real data, because sparse SLAM depth is noisy.

## Limitations

* Monocular: the scale of the mesh is arbitrary (correct up to one factor). The viewer shows 1 unit ≈ the median
  scene depth.
* Accuracy is bounded by single-image depth (about 4 % relative error), so thin structures and far walls are smoothed.
* No loop closing in the SLAM, so long trajectories drift.

## Credits and licence

Code: MIT. **Depth Anything V2** (Yang et al., 2024) weights are downloaded from HuggingFace at runtime:
*Small* is Apache-2.0, *Base* (the default) and *Large* are **CC-BY-NC-4.0 (non-commercial)**. Use
`--model small` for commercial use. TUM RGB-D benchmark: Sturm et al., IROS 2012 (CC BY 4.0); demo meshes and
images in this repo are made from its sequences. Open3D (MIT), trimesh (MIT), `<model-viewer>` (Apache-2.0).

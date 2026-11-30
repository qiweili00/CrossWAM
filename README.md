# CrossWAM: Imagine, Execute, Refine for Zero-Shot Cross-Embodiment Manipulation

<p align="center">
  Qiwei Li<sup>1,2</sup>&emsp;
  Jun Guo<sup>2,3</sup>&emsp;
  Xicheng Gong<sup>1</sup>&emsp;
  Nan Sun<sup>2,3</sup>&emsp;
  Peiyan Li<sup>4</sup>
  <br>
  <b>Xinghang Li</b><sup>2</sup>&emsp;
  <b>Tao Kong</b><sup>2</sup>&emsp;
  <b>Hangjun Ye</b><sup>2</sup>&emsp;
  <b>Yadong Mu</b><sup>1*</sup>&emsp;
  <b>Jiahuan Zhou</b><sup>1*</sup>
  <br><br>
  <sup>1</sup>Wangxuan Institute of Computer Technology, Peking University
  <br>
  <sup>2</sup>Xiaomi Robotics&emsp;<sup>3</sup>Tsinghua University&emsp;<sup>4</sup>CASIA
  <br>
  <sup>*</sup>Corresponding authors
</p>

<p align="center">
  <a href="https://qiweili00.github.io/CrossWAM-Page/"><img src="https://img.shields.io/badge/Project-Page-blue" alt="Project Page"></a>
  <a href="TODO"><img src="https://img.shields.io/badge/arXiv-TODO-b31b1b.svg" alt="arXiv"></a>
  <a href="TODO"><img src="https://img.shields.io/badge/🤗-Checkpoints-yellow" alt="Checkpoints"></a>
  <a href="TODO"><img src="https://img.shields.io/badge/🤗-Dataset-orange" alt="Dataset"></a>
</p>

![CrossWAM vs. VLA and WAM policies](assets/motivation.png)

*Left: VLA and WAM policies execute a predicted action chunk open loop. Right: CrossWAM also predicts
the video of the chunk, and the refiner uses it to correct the actions while the chunk is executed.*

CrossWAM trains a policy on a single source robot and camera and deploys it zero-shot on unseen
robots and camera poses. It has two models:

- **World-action model (WAM).** A Wan2.2-TI2V-5B video DiT and an ActionDiT action expert joined by
  mixture-of-transformers attention. It imagines the future of the head camera and predicts an action
  chunk. The imagined future is *embodiment-agnostic*: during training the robot is inpainted out of the
  target video and only end-effector keypoints are drawn, so the model does not learn the source robot's
  appearance. Asynchronous denoising lets the video run ahead of the actions to cut latency.
- **Refiner.** A two-frame latent inverse-dynamics model that compares the observation (with the
  end-effector keypoints drawn) to the imagined future frame and predicts a correction of the
  end-effector motion. Its strength scales with how far the test camera is from the training camera.

This repository contains training for both models on RoboTwin 2.0 and the RoboTwin evaluation across
embodiments (Aloha-AgileX, ARX, Franka) and head-camera heights.

## Installation

Tested with Python 3.10, PyTorch 2.7.1 + CUDA 12.8.

```bash
conda create -n crosswam python=3.10 -y && conda activate crosswam
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[eval]"
```

The Wan2.2-TI2V-5B weights and the Wan2.1 T5 text encoder are downloaded into `./checkpoints/` on first
use (ModelScope by default; set `DIFFSYNTH_DOWNLOAD_SOURCE=huggingface` to use Hugging Face, or
`DIFFSYNTH_MODEL_BASE_PATH` to point at an existing copy).

## Checkpoints

Put the released weights under `./checkpoints/crosswam/`:

| File | Model |
|---|---|
| `wam.pt` | world-action model (paper checkpoint, step 23622) |
| `refiner.pt` | refiner (step 22500) |
| `wam_pretrain.pt` | WAM initialization for training (pretrained on cross-embodiment robot data) |

For training from scratch you also need the ActionDiT backbone initialized from Wan2.2:

```bash
python scripts/preprocess_action_dit_backbone.py   # writes ./checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt
```

## Data

Both models train on RoboTwin 2.0 Aloha-AgileX demonstrations (50 tasks, clean and randomized scenes,
27,500 episodes) in LeRobot v2.1 format. Download the dataset to `./data/robotwin2.0_crosswam` (or pass
`paths.dataset=<dir>`). Besides the three camera streams it contains two head-camera videos per episode:

| Video key | Content | Used by |
|---|---|---|
| `observation.images.cam_{high,left_wrist,right_wrist}` | camera images | WAM input |
| `observation.inpaint_keypoint.cam_high` | robot inpainted out, end-effector keypoints drawn | WAM future target; refiner frame t+k |
| `observation.images_keypoint.cam_high` | observation with end-effector keypoints drawn | refiner frame t |

Prompts are encoded once with T5 and cached:

```bash
torchrun --standalone --nproc_per_node=8 scripts/precompute_text_embeds.py task=crosswam_wam
python scripts/precompute_text_embeds.py task=crosswam_refiner   # the refiner uses one fixed prompt
```

## Training

```bash
# World-action model (paper: 128 GPUs, global batch 512, 2 epochs; initialized from wam_pretrain.pt)
RESOURCE_GPU=8 bash scripts/train.sh crosswam_wam
# Refiner (paper: global batch 448, checkpoint at step 22500)
RESOURCE_GPU=8 bash scripts/train.sh crosswam_refiner
```

Multi-node: set `WORLD_SIZE`, `RANK`, `MASTER_ADDR`, `MASTER_PORT` on every node. Hydra overrides go
after the task name, e.g. `batch_size=2 paths.dataset=/data/robotwin2.0_crosswam wandb.enabled=true`.
Outputs go to `runs/<task>/<timestamp>/` (weights in `checkpoints/weights/step_XXXXXX.pt`). To compare a run's
loss with the paper run: `python reproduce/compare_curves.py reproduce/reference_curves/wam.csv <train.log>`.

## RoboTwin evaluation

### 1. Set up RoboTwin

The evaluation uses RoboTwin 2.0 at commit `bf44be5` with a small config/asset patch (see the header of
`experiments/robotwin/robotwin_setup/robotwin.patch` for what it changes and why):

```bash
git clone https://github.com/RoboTwin-Platform/RoboTwin.git && cd RoboTwin
git checkout bf44be51cf5717a5595ce59447f2cf5263d2aa95
bash script/_install.sh
bash script/_download_assets.sh
cp -r assets/embodiments/aloha-agilex assets/embodiments/aloha-agilex-mast-back
patch -p1 < <CrossWAM>/experiments/robotwin/robotwin_setup/robotwin.patch
python script/update_embodiment_config_path.py
cp <CrossWAM>/experiments/robotwin/robotwin_setup/task_config/*.yml task_config/
export ROBOTWIN_ROOT=$PWD
```

The patch adds one embodiment, `aloha-agilex-mast-back`: the stock `aloha-agilex` with its head-camera
mast moved 0.1 m back, so the robot's own mast does not block the head image when the eval raises,
lowers or pulls back the camera. The task configs pick the embodiment per robot and scene:

| Task config | Embodiment |
|---|---|
| `demo_{clean,randomized}_aloha` | `aloha-agilex-mast-back` (training robot, every camera height) |
| `demo_{clean,randomized}_arx` | `ARX-X5` (both arms) |
| `demo_{clean,randomized}_franka` | `franka-panda` (both arms) |

The head-camera height is not part of the task config; the client sets it for each run.

`_install.sh` installs the latest cuRobo; the paper evaluation used cuRobo commit `d64c4b0`
(`cd envs/curobo && git checkout d64c4b005459db10c5dd867d8b30a87d5bda9bdb && pip install -e . --no-build-isolation`).
Rendering needs a GPU with Vulkan support (SAPIEN).

### 2. Start the inference servers

One eval config describes the servers and the evaluation runs. `experiments/robotwin/configs/` has one
config per embodiment and scene, with the refiner (`<robot>_<scene>.yaml`) and without it
(`<robot>_<scene>_wam_only.yaml`). Each has three runs of 100 episodes per task:

| Run | Head camera |
|---|---|
| `z1.35` | default height, z = 1.35 m |
| `z1.20_from1.35` | lowered: the height steps from 1.35 m down to 1.20 m over the episodes |
| `z1.50_from1.35` | raised: the height steps from 1.35 m up to 1.50 m over the episodes |

The client flag defaults (`experiments/robotwin/eval_policy_client.py`) hold the remaining evaluation
settings: how the head camera is re-aimed and pulled back at other heights, and the refiner's correction
gates and camera-adaptive strength.

```bash
# GPU machine: one WAM and one refiner replica per GPU (gpu_ids in the config)
python experiments/robotwin/run_server.py experiments/robotwin/configs/aloha_clean.yaml
```

The server writes its address into the config (`server.host`), so the clients can run on another machine
that shares the file. The servers are plain HTTP without
authentication; run them on a trusted network.

### 3. Run the simulation clients

```bash
# Rendering machine(s) with RoboTwin installed; ROBOTWIN_ROOT must point at the RoboTwin checkout
python experiments/robotwin/run_client.py experiments/robotwin/configs/aloha_clean.yaml [num_gpus] [tasks_per_gpu]
```

Results go to the config's `output_root` (`evaluate_results/<config name>/<run>/<task>/`), with a video per
episode. To use fewer episodes or other checkpoint paths, regenerate the configs, e.g.
`python reproduce/make_eval_configs.py --episodes_default 50 --episodes_shifted 50`.

### 4. Summarize

```bash
python reproduce/eval_progress.py experiments/robotwin/configs/*.yaml           # episodes left
python reproduce/summarize.py refiner=evaluate_results/aloha_clean \
    wam_only=evaluate_results/aloha_clean_wam_only                               # success rate per run
python reproduce/paper_compare.py evaluate_results                              # default / raised / lowered vs. the paper
```

As in the paper, success rates are averaged over tasks, and tasks that RoboTwin cannot run on an
embodiment (4 for Franka, 2 for ARX in randomized scenes) count as failures.

## Results

Success rate (%) on RoboTwin 2.0. "Retrained" is this code base retrained from the same initialization
and evaluated with 50 episodes per task at the default height and 50 per task in each of the raised and
lowered sweeps.

Both rows were evaluated with each sweep split into five runs of 20 (paper) or 10 (retrained) episodes:
1.35 → 1.32 m, 1.32 → 1.29 m, and so on. Each of these runs started from the same episode seed, so the
same scenes repeat at every height. The single-run sweeps in the current configs put every episode at
the same height as before, but each episode gets its own scene, so results agree statistically, not
episode for episode.

| | Aloha clean (D / R / L) | Aloha random | ARX clean | ARX random | Franka clean | Franka random |
|---|---|---|---|---|---|---|
| Paper | 92.0 / 81.4 / 68.3 | 91.5 / 81.1 / 72.0 | 73.4 / 62.2 / 53.7 | 71.2 / 60.7 / 56.7 | 32.5 / 26.9 / 28.1 | 33.0 / 26.4 / 28.5 |
| Retrained | 91.5 / 82.7 / 68.8 | 91.4 / 80.8 / 72.1 | 75.7 / 64.3 / 54.8 | 71.5 / 63.1 / 55.9 | 35.2 / 25.6 / 27.4 | 32.6 / 26.0 / 26.4 |

D / R / L: default, raised and lowered head camera.

## Repository layout

```
configs/                hydra configs: train.yaml, inference.yaml, data/, model/, task/, stats/
src/crosswam/           models (models/wan22), data loading (datasets/), trainer, runtime
scripts/                training launcher (train.sh), text-embedding cache, ActionDiT backbone init
experiments/robotwin/   inference servers (policy/), simulation client, eval configs, RoboTwin patch
reproduce/              eval config generation, progress, summaries, paper comparison, reference loss curves
```

## Acknowledgements

CrossWAM builds on [Fast-WAM](https://yuantianyuan01.github.io/FastWAM/),
[LeRobot](https://github.com/huggingface/lerobot) and [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin).

## Citation

```bibtex
@inproceedings{crosswam2027,
  title     = {CrossWAM: Imagine, Execute, Refine for Zero-Shot Cross-Embodiment Manipulation},
  author    = {TODO},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License

Apache-2.0, see [LICENSE](LICENSE). Third-party code keeps its original license.

"""Generate the RoboTwin eval configs in experiments/robotwin/configs/.

One config per scene (embodiment x clean/randomized), each with the WAM + refiner and with
the WAM alone:
  {aloha,arx,franka}_{clean,random}.yaml           WAM + refiner (action correction on)
  {aloha,arx,franka}_{clean,random}_wam_only.yaml  WAM only (no refiner server, no correction)

Protocol: RoboTwin task configs demo_clean_aloha / demo_randomized_aloha (Aloha),
demo_clean_arx / demo_randomized_arx, demo_clean_franka / demo_randomized_franka. Three runs
per config:
  z1.35            default head camera, --episodes_default episodes per task
  z1.20_from1.35   lowered: the height is swept over the --episodes_shifted episodes from
                   1.35 to 1.20 (episode i of N at 1.35 - 0.15 * (i + 1) / N)
  z1.50_from1.35   raised: the same sweep from 1.35 to 1.50
The paper ran each sweep as five runs of 20 episodes (1.35 -> 1.32, 1.32 -> 1.29, ...), each
starting from the same episode seed. Every episode gets the same height in both, but here
the 100 episodes use 100 different scenes instead of 20 scenes repeated at five heights.
Tasks RoboTwin can't run for an embodiment are dropped (tasks_for). Results go to
./evaluate_results/<config name>/<run name>/<task>/.

Usage:
  python reproduce/make_eval_configs.py [--episodes_default 100] [--episodes_shifted 100]
      [--num_gpus 8] [--wam_ckpt PATH] [--refiner_ckpt PATH] [--out_dir DIR]
The "Retrained" numbers in the README used 50 episodes per task at the default height and 50
per sweep (as five runs of 10).
"""

import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

TASKS = [
    "adjust_bottle", "beat_block_hammer", "blocks_ranking_rgb", "blocks_ranking_size",
    "click_alarmclock", "click_bell", "grab_roller", "handover_block", "handover_mic",
    "hanging_mug", "lift_pot", "put_object_cabinet", "dump_bin_bigbin",
    "shake_bottle_horizontally", "shake_bottle", "stack_blocks_three", "stack_blocks_two",
    "stack_bowls_three", "stack_bowls_two", "put_bottles_dustbin", "move_can_pot",
    "move_pillbottle_pad", "move_playingcard_away", "move_stapler_pad", "open_laptop",
    "open_microwave", "pick_diverse_bottles", "pick_dual_bottles", "place_a2b_left",
    "place_a2b_right", "place_bread_basket", "place_bread_skillet", "place_burger_fries",
    "place_can_basket", "place_cans_plasticbox", "place_container_plate", "place_dual_shoes",
    "place_empty_cup", "place_fan", "place_mouse_pad", "place_object_basket",
    "place_object_scale", "place_object_stand", "place_phone_stand", "place_shoe",
    "press_stapler", "rotate_qrcode", "scan_object", "stamp_seal", "turn_switch",
]


# Same rules as runnable_tasks() in experiments/robotwin/run_client.py.
def tasks_for(task_config: str) -> list:
    """Tasks RoboTwin can run for the embodiment of task_config."""
    tc = task_config.lower()
    drop = set()
    if "arx" in tc and "random" in tc:
        drop |= {"turn_switch", "put_bottles_dustbin"}
    if "franka" in tc:
        drop |= {"handover_block", "put_bottles_dustbin", "pick_diverse_bottles", "pick_dual_bottles"}
    return [t for t in TASKS if t not in drop]


# Config name -> RoboTwin task config (experiments/robotwin/robotwin_setup/task_config/).
SCENES = {
    "aloha_clean": "demo_clean_aloha",
    "aloha_random": "demo_randomized_aloha",
    "arx_clean": "demo_clean_arx",
    "arx_random": "demo_randomized_arx",
    "franka_clean": "demo_clean_franka",
    "franka_random": "demo_randomized_franka",
}

DEFAULT_Z = 1.35
LOWERED_Z, RAISED_Z = 1.20, 1.50
# (head_camera_z, head_camera_z_begin) of the runs: the default view, then the lowered and
# raised sweeps, each from the default view out to LOWERED_Z / RAISED_Z.
HEIGHTS = [(DEFAULT_Z, DEFAULT_Z), (LOWERED_Z, DEFAULT_Z), (RAISED_Z, DEFAULT_Z)]

def run_name(z: float, z_begin: float) -> str:
    """z1.35 for the default view, z1.20_from1.35 for a sweep from 1.35 to 1.20."""
    return f"z{z:.2f}" if abs(z - z_begin) < 1e-9 else f"z{z:.2f}_from{z_begin:.2f}"


# eval_policy_client.py flags shared by all configs. The camera framing (pull-back, visible
# margin) and the refiner's correction gates / camera-adaptive strength use the client's
# defaults, which are the paper settings.
DEFAULTS = {
    "tasks_per_gpu": 3,  # client-side scheduling, not a client flag
    "instruction_type": "unseen",
    "num_inference_steps": 10,
}


class _FlowList(list):
    """Written in YAML flow style: [0, 1, ...]."""


class _FlowDict(dict):
    """Written in YAML flow style: {a: 1, ...}."""


class _Dumper(yaml.SafeDumper):
    def ignore_aliases(self, data):
        return True


_Dumper.add_representer(_FlowList, lambda d, v: d.represent_sequence("tag:yaml.org,2002:seq", v, flow_style=True))
_Dumper.add_representer(_FlowDict, lambda d, v: d.represent_mapping("tag:yaml.org,2002:map", v, flow_style=True))


def servers(wam_ckpt: str, refiner_ckpt, num_gpus: int) -> dict:
    gpus = _FlowList(range(num_gpus))
    cfg = {
        "server": {
            "host": None,  # written by run_server.py
            "port": 8150,
            "gpu_ids": gpus,
            "ckpt": wam_ckpt,
            "dataset_stats_path": "configs/stats/wam.json",
            "sim_task": "crosswam_wam",
            "model_overrides": [
                "model.inpaint_new_first=false",
                "model.action_cond_first_frame_only=false",
                "model.asynchronous_denoise=true",
            ],
            "compile": True,
        },
    }
    if refiner_ckpt is not None:
        cfg["idm_server"] = {
            "port": 8170,
            "gpu_ids": gpus,
            "ckpt": refiner_ckpt,
            "dataset_stats_path": "configs/stats/refiner.json",
            "sim_task": "crosswam_refiner",
            "num_inference_steps": 10,
            "compile": True,
            "use_default_prompt_format": True,
        }
    return cfg


def make_config(name: str, task_config: str, refiner: bool, args) -> dict:
    defaults = {**DEFAULTS, "task_config": task_config, "tasks": tasks_for(task_config)}
    defaults["action_correction"] = refiner
    runs = []
    for z, z_begin in HEIGHTS:
        episodes = args.episodes_default if z == DEFAULT_Z else args.episodes_shifted
        runs.append({"name": run_name(z, z_begin),
                     "params": _FlowDict(head_camera_z=z, head_camera_z_begin=z_begin,
                                         eval_num_episodes=episodes)})
    return {
        **servers(args.wam_ckpt, args.refiner_ckpt if refiner else None, args.num_gpus),
        "defaults": defaults,
        "eval_runs": runs,
        "output_root": f"./evaluate_results/{name}",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes_default", type=int, default=100, help="episodes per task at z=1.35")
    ap.add_argument("--episodes_shifted", type=int, default=100,
                    help="episodes per task in each of the lowered / raised sweeps")
    ap.add_argument("--num_gpus", type=int, default=8, help="server replicas per model (gpu_ids 0..N-1)")
    ap.add_argument("--wam_ckpt", default="./checkpoints/crosswam/wam.pt")
    ap.add_argument("--refiner_ckpt", default="./checkpoints/crosswam/refiner.pt")
    ap.add_argument("--out_dir", default=str(ROOT / "experiments/robotwin/configs"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for scene, task_config in SCENES.items():
        for refiner in (True, False):
            name = scene if refiner else f"{scene}_wam_only"
            cfg = make_config(name, task_config, refiner, args)
            header = (f"# RoboTwin eval of CrossWAM ({'WAM + refiner' if refiner else 'WAM only'}), "
                      f"task_config {task_config}.\n"
                      f"# Generated by reproduce/make_eval_configs.py. Start the servers with\n"
                      f"#   python experiments/robotwin/run_server.py <this file>\n"
                      f"# then run the evaluation with\n"
                      f"#   python experiments/robotwin/run_client.py <this file> [num_gpus] [tasks_per_gpu]\n")
            path = out_dir / f"{name}.yaml"
            with open(path, "w") as f:
                f.write(header)
                yaml.dump(cfg, f, Dumper=_Dumper, sort_keys=False, default_flow_style=False)
            n_tasks = len(cfg["defaults"]["tasks"])
            episodes = sum(r["params"]["eval_num_episodes"] for r in cfg["eval_runs"]) * n_tasks
            print(f"{path}: {len(cfg['eval_runs'])} runs x {n_tasks} tasks, {episodes} episodes")


if __name__ == "__main__":
    main()

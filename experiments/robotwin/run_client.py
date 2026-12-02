"""Run the RoboTwin evaluation of an eval config: every (eval_run, task) pair is one
eval_policy_client.py worker; workers run in parallel, tasks_per_gpu of them per GPU.

Each worker gets the config's `defaults` merged with the run's `params` as --key value flags,
all WAM server replicas (server.host, ports server.port + gpu id) and, if the config has an
idm_server section, all refiner replicas. Results go to <output_root>/<run name>/<task>/
(with the worker output in eval.log); relative paths are resolved against the repository root.
The servers must be running (run_server.py writes server.host into the config), and the
RoboTwin checkout is taken from $ROBOTWIN_ROOT or `defaults.robotwin_root`.

Usage:
    python experiments/robotwin/run_client.py <eval_config.yaml> [num_gpus] [tasks_per_gpu]
num_gpus defaults to the number of GPUs listed by nvidia-smi (at least 1); tasks_per_gpu
defaults to `defaults.tasks_per_gpu` of the config, else 1.
"""

import fcntl
import os
import select
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLIENT_SCRIPT = Path(__file__).resolve().parent / "eval_policy_client.py"

# Tasks evaluated when the config lists none
DEFAULT_TASKS = [
    "adjust_bottle",
    "beat_block_hammer",
    "blocks_ranking_rgb",
    "blocks_ranking_size",
    "click_alarmclock",
    "click_bell",
    "grab_roller",
    "handover_block",
    "handover_mic",
    "hanging_mug",
    "lift_pot",
    "put_object_cabinet",
    "dump_bin_bigbin",
    "shake_bottle_horizontally",
    "shake_bottle",
    "stack_blocks_three",
    "stack_blocks_two",
    "stack_bowls_three",
    "stack_bowls_two",
    "put_bottles_dustbin",
    "move_can_pot",
    "move_pillbottle_pad",
    "move_playingcard_away",
    "move_stapler_pad",
    "open_laptop",
    "open_microwave",
    "pick_diverse_bottles",
    "pick_dual_bottles",
    "place_a2b_left",
    "place_a2b_right",
    "place_bread_basket",
    "place_bread_skillet",
    "place_burger_fries",
    "place_can_basket",
    "place_cans_plasticbox",
    "place_container_plate",
    "place_dual_shoes",
    "place_empty_cup",
    "place_fan",
    "place_mouse_pad",
    "place_object_basket",
    "place_object_scale",
    "place_object_stand",
    "place_phone_stand",
    "place_shoe",
    "press_stapler",
    "rotate_qrcode",
    "scan_object",
    "stamp_seal",
    "turn_switch",
]


def skipped_tasks(task_config: str) -> set:
    """Tasks that are not evaluated for the embodiment / scene of task_config.

    RoboTwin only evaluates a seed after its scripted expert demo passes the task's success
    check. For these task / embodiment pairs the expert's success check fails, so RoboTwin
    cannot produce evaluation episodes and the tasks are skipped. summarize.py counts them as
    0% success, so the success rate stays an average over all tasks of the config.
    """
    tc = str(task_config).lower()
    skipped = set()
    if "arx" in tc and "random" in tc:  # ARX, randomized scenes
        skipped |= {"turn_switch", "put_bottles_dustbin"}
    if "franka" in tc:  # Franka, clean and randomized scenes
        skipped |= {"handover_block", "put_bottles_dustbin", "pick_diverse_bottles", "pick_dual_bottles"}
    return skipped


def runnable_tasks(tasks: list, task_config: str) -> list:
    """`tasks` without the skipped ones (see skipped_tasks)."""
    skipped = skipped_tasks(task_config)
    return [t for t in tasks if t not in skipped]


def gpu_ids_of(section: dict) -> list:
    """GPU ids of a server section: `gpu_ids`, else range(`gpu_num`)."""
    return list(section.get("gpu_ids", range(section.get("gpu_num", 1))))


def resolve(path) -> Path:
    """Relative paths are taken relative to the repository root."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def count_gpus() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
    except OSError:
        return 0
    return len(out.splitlines())


def set_nonblocking(fd):
    flags = fcntl.fcntl(fd, fcntl.F_GETFL)
    fcntl.fcntl(fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)


def main():
    if not 2 <= len(sys.argv) <= 4:
        sys.exit(f"Usage: python {sys.argv[0]} <eval_config.yaml> [num_gpus] [tasks_per_gpu]")
    config_path = sys.argv[1]
    num_client_gpus = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].strip() else count_gpus()
    if num_client_gpus == 0:
        num_client_gpus = 1
    # tasks_per_gpu: CLI arg (argv[3]) takes precedence, then config, then 1.
    _tpg_arg = sys.argv[3] if len(sys.argv) > 3 else ""
    print(f"[client] Using {num_client_gpus} GPUs")

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    server = cfg["server"]
    server_host = server.get("host")
    if not server_host:
        sys.exit(f"server.host is not set in {config_path}: start run_server.py with this config "
                 "first (it writes the host), or set server.host by hand.")
    base_port = server["port"]
    gpu_ids = gpu_ids_of(server)
    server_urls = [f"http://{server_host}:{base_port + gid}" for gid in gpu_ids]

    defaults = cfg.get("defaults", {})
    output_root = resolve(cfg.get("output_root", "evaluate_results"))
    eval_runs = cfg.get("eval_runs", [])

    if not os.environ.get("ROBOTWIN_ROOT") and not defaults.get("robotwin_root"):
        sys.exit("RoboTwin checkout not set: export ROBOTWIN_ROOT=/path/to/RoboTwin "
                 "(or set defaults.robotwin_root in the config).")

    # tasks_per_gpu: how many tasks run concurrently on each GPU.
    # Priority: CLI arg > config defaults.tasks_per_gpu > 1.
    # It is a client-side scheduling knob, not a worker param, so pop it out of
    # `defaults` to avoid forwarding it as a --flag to eval_policy_client.py.
    _tpg_cfg = defaults.pop("tasks_per_gpu", None)
    if _tpg_arg.strip():
        tasks_per_gpu = int(_tpg_arg)
    elif _tpg_cfg is not None:
        tasks_per_gpu = int(_tpg_cfg)
    else:
        tasks_per_gpu = 1
    if tasks_per_gpu < 1:
        raise ValueError(f"tasks_per_gpu must be >= 1, got {tasks_per_gpu}")

    # Refiner (IDM) server URLs, if configured (multiple replicas)
    idm_server_cfg = cfg.get("idm_server")
    idm_server_urls = []
    # IDM denoising steps: `idm_server.num_inference_steps` if set, else the client
    # falls back to `defaults.num_inference_steps` (i.e. the world-model steps).
    idm_num_inference_steps = None
    if idm_server_cfg:
        idm_host = idm_server_cfg.get("host", server_host)
        idm_base_port = idm_server_cfg["port"]
        idm_server_urls = [f"http://{idm_host}:{idm_base_port + gid}" for gid in gpu_ids_of(idm_server_cfg)]
        if idm_server_cfg.get("num_inference_steps") is not None:
            idm_num_inference_steps = int(idm_server_cfg["num_inference_steps"])

    # One global FIFO queue over all eval_runs; each job carries its own merged params.
    task_queue = deque()
    for run in eval_runs:
        run_name = run["name"]
        run_tasks = run.get("tasks", defaults.get("tasks", DEFAULT_TASKS))
        run_params = run.get("params", {})

        # Merge defaults with run-specific params
        merged_params = {key: val for key, val in defaults.items() if key != "tasks"}
        merged_params.update(run_params)
        skipped = [t for t in run_tasks if t in skipped_tasks(merged_params.get("task_config", ""))]
        if skipped:
            print(f"[client] {run_name}: skipping {skipped} (expert success check fails on this "
                  "embodiment; counted as 0% in summarize.py)")
        run_tasks = runnable_tasks(run_tasks, merged_params.get("task_config", ""))

        # Copy config yaml to run output directory
        run_dir = output_root / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(config_path, run_dir / "eval_config.yaml")

        for task in run_tasks:
            task_queue.append({
                "task": task,
                "output_dir": run_dir / task,
                "params": merged_params,
                "run_name": run_name,
            })

    total_jobs = len(task_queue)
    # One GPU can host `tasks_per_gpu` concurrent workers. A "slot" is one such
    # worker seat; slot -> gpu is fixed via slot_gpu so CUDA_VISIBLE_DEVICES stays
    # pinned per seat.
    num_slots = num_client_gpus * tasks_per_gpu
    slot_gpu = [slot % num_client_gpus for slot in range(num_slots)]
    print(f"\n[client] Total jobs: {total_jobs} (from {len(eval_runs)} eval_runs)")
    print(f"[client] GPUs: {num_client_gpus}, tasks_per_gpu: {tasks_per_gpu}, "
          f"concurrent workers: {num_slots}, Server replicas: {len(gpu_ids)}")
    print(f"[client] Output root: {output_root}/")

    workers = [None] * num_slots
    completed = 0
    failed = 0

    def launch_next(slot):
        if not task_queue:
            return False
        gpu_id = slot_gpu[slot]
        job = task_queue.popleft()
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env["PYTHONUNBUFFERED"] = "1"
        # cuRobo builds Warp kernels on first use. Concurrent workers sharing one kernel cache
        # can delete each other's precompiled headers mid-build ("CUDA kernel build failed"),
        # so give every worker seat its own cache. Seats are reused across tasks.
        env.setdefault("WARP_CACHE_PATH", f"/tmp/warp_cache_slot{slot}")

        cmd = [
            sys.executable,
            str(CLIENT_SCRIPT),
            # All server replicas; the client picks one at random per request.
            "--server_url", ",".join(server_urls),
            "--task_name", job["task"],
            "--eval_output_dir", str(job["output_dir"]),
        ]
        for key, val in job["params"].items():
            cmd.extend([f"--{key}", str(val)])

        # All IDM server replicas (the client picks one at random per request)
        if idm_server_urls:
            cmd.extend(["--idm_server_url", ",".join(idm_server_urls)])
            if idm_num_inference_steps is not None:
                cmd.extend(["--idm_num_inference_steps", str(idm_num_inference_steps)])

        log_dir = job["output_dir"]
        log_dir.mkdir(parents=True, exist_ok=True)
        log_f = open(log_dir / "eval.log", "w")
        p = subprocess.Popen(cmd, env=env, cwd=PROJECT_ROOT,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        workers[slot] = (p, job, log_f, gpu_id)
        set_nonblocking(p.stdout.fileno())
        print(f"    [GPU {gpu_id}] -> {job['run_name']}/{job['task']}")
        return True

    def forward_output(data, job, log_f, gpu_id):
        text = data.decode("utf-8", errors="replace")
        for line in text.splitlines(keepends=True):
            sys.stdout.write(f"[GPU {gpu_id}|{job['run_name']}/{job['task']}] {line}")
            log_f.write(line)
        sys.stdout.flush()
        log_f.flush()

    # Initial launch
    for slot in range(num_slots):
        launch_next(slot)

    # Poll loop: forward worker output, refill finished slots
    while any(w is not None for w in workers) or task_queue:
        read_fds = []
        fd_to_slot = {}
        for slot in range(num_slots):
            if workers[slot] is not None:
                read_fds.append(workers[slot][0].stdout)
                fd_to_slot[workers[slot][0].stdout.fileno()] = slot

        if read_fds:
            readable, _, _ = select.select(read_fds, [], [], 0.5)
            for pipe in readable:
                slot = fd_to_slot[pipe.fileno()]
                p, job, log_f, gpu_id = workers[slot]
                data = pipe.read(4096)
                if data:
                    forward_output(data, job, log_f, gpu_id)
        else:
            time.sleep(0.5)

        for slot in range(num_slots):
            if workers[slot] is None:
                continue
            p, job, log_f, gpu_id = workers[slot]
            ret = p.poll()
            if ret is None:
                continue
            remaining = p.stdout.read()
            if remaining:
                forward_output(remaining, job, log_f, gpu_id)
            log_f.close()
            if ret == 0:
                completed += 1
                print(f"    [GPU {gpu_id}] done: {job['run_name']}/{job['task']} ({completed}/{total_jobs})")
            else:
                failed += 1
                print(f"    [GPU {gpu_id}] FAILED: {job['run_name']}/{job['task']} (code {ret})")
            workers[slot] = None
            launch_next(slot)

    print(f"\n{'='*60}")
    print(f"All done. Completed: {completed}, Failed: {failed}, Total: {total_jobs}")
    print(f"{'='*60}")


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    main()

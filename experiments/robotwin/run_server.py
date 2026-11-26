"""Start the CrossWAM inference servers of an eval config: one WAM replica per GPU in
server.gpu_ids (port = server.port + gpu id) and, if the config has an idm_server section,
one refiner replica per GPU in idm_server.gpu_ids.

The host IP of this machine is written back into the config (server.host) so that
run_client.py, possibly on another machine sharing the file, can reach the servers.
Relative paths in the config are resolved against the repository root.

Usage:
    python experiments/robotwin/run_server.py experiments/robotwin/configs/aloha_clean.yaml
Ctrl+C stops all replicas.
"""

import os
import socket
import subprocess
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
POLICY_DIR = Path(__file__).resolve().parent / "policy"


def gpu_ids_of(section: dict) -> list:
    """GPU ids of a server section: `gpu_ids`, else range(`gpu_num`)."""
    return list(section.get("gpu_ids", range(section.get("gpu_num", 1))))


def main():
    if len(sys.argv) != 2:
        sys.exit(f"Usage: python {sys.argv[0]} <eval_config.yaml>")
    config_path = sys.argv[1]

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    # Auto-detect host IP and write back to config
    local_ip = socket.gethostbyname(socket.gethostname())
    cfg["server"]["host"] = local_ip
    with open(config_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
    print(f"[server] Updated config host to: {local_ip}")

    server = cfg["server"]
    gpu_ids = gpu_ids_of(server)
    base_port = server["port"]
    model_overrides = server.get("model_overrides", [])

    print(f"[server] Config: {config_path}")
    print(f"[server] Checkpoint: {server['ckpt']}")
    print(f"[server] GPU IDs: {gpu_ids}")
    if model_overrides:
        print(f"[server] Model overrides: {model_overrides}")
    print()

    procs = []
    for i, gpu_id in enumerate(gpu_ids):
        port = base_port + gpu_id
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env["PYTHONUNBUFFERED"] = "1"

        cmd = [
            sys.executable,
            str(POLICY_DIR / "inference_server.py"),
            "--port", str(port),
            "--ckpt_setting", server["ckpt"],
            "--dataset_stats_path", server["dataset_stats_path"],
            "--sim_task", server["sim_task"],
        ]
        # Model overrides "model.x=v" are passed as "--model.x v"
        for ov in model_overrides:
            cmd.extend(["--" + ov.split("=")[0], ov.split("=")[1]])
        if server.get("compile", False):
            cmd.append("--compile")
            cmd.extend(["--compile_mode", server.get("compile_mode", "reduce-overhead")])
            cmd.extend(["--warmup_steps", str(server.get("warmup_steps", 5))])

        print(f"  [replica {i}] GPU {gpu_id}, port {port}")
        procs.append((f"replica_{i}", subprocess.Popen(cmd, env=env, cwd=PROJECT_ROOT)))

    # Refiner (IDM) server replicas, if configured
    idm_server = cfg.get("idm_server")
    if idm_server:
        idm_gpu_ids = gpu_ids_of(idm_server)
        idm_base_port = idm_server["port"]

        # Denoising steps: `idm_server.num_inference_steps` if set, else fall back to
        # `defaults.num_inference_steps` (same value the client will send).
        _defaults = cfg.get("defaults", {}) or {}
        idm_steps = idm_server.get("num_inference_steps",
                                   _defaults.get("num_inference_steps", 10))

        print(f"\n[server] IDM: Launching {len(idm_gpu_ids)} replica(s)")
        print(f"[server] IDM GPU IDs: {idm_gpu_ids}")
        print(f"[server] IDM num_inference_steps: {idm_steps}")

        for i, idm_gpu in enumerate(idm_gpu_ids):
            idm_port = idm_base_port + idm_gpu
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(idm_gpu)
            env["PYTHONUNBUFFERED"] = "1"

            cmd = [
                sys.executable,
                str(POLICY_DIR / "inference_server_idm.py"),
                "--ckpt_setting", idm_server["ckpt"],
                "--port", str(idm_port),
                "--sim_task", idm_server["sim_task"],
                "--idm_num_inference_steps", str(idm_steps),
            ]
            if idm_server.get("dataset_stats_path"):
                cmd.extend(["--dataset_stats_path", idm_server["dataset_stats_path"]])
            if idm_server.get("model_overrides"):
                cmd.extend(["--model_overrides"] + idm_server["model_overrides"])
            # Wrap prompts with DEFAULT_PROMPT to match RobotVideoDataset training.
            if idm_server.get("use_default_prompt_format", False):
                cmd.append("--use_default_prompt_format")
            if idm_server.get("compile", False):
                cmd.append("--compile")
                cmd.extend(["--compile_mode", idm_server.get("compile_mode", "reduce-overhead")])
                cmd.extend(["--warmup_steps", str(idm_server.get("warmup_steps", 5))])

            print(f"  [idm replica {i}] GPU {idm_gpu}, port {idm_port}")
            procs.append((f"idm_{i}", subprocess.Popen(cmd, env=env, cwd=PROJECT_ROOT)))

    print(f"\n[server] {len(procs)} process(es) started. Press Ctrl+C to stop all.\n", flush=True)

    try:
        for name, p in procs:
            p.wait()
    except KeyboardInterrupt:
        print("\n[server] Stopping all...")
        for name, p in procs:
            p.terminate()
        for name, p in procs:
            p.wait()
        print("[server] All stopped.")


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    main()

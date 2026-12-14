"""One dedicated Ray cluster per launch, with an explicit checkpoint boundary."""

import os
import secrets
import shutil
import signal
import socket
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from .checkpoint import export, initialize, latest
from .recipe import EXTERNAL_MODULES, overrides


def hardware(work):
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(devices) != 8 or len(set(devices)) != 8 or not all(i.isdecimal() for i in devices):
        raise ValueError(
            "Set CUDA_VISIBLE_DEVICES to eight distinct GPU indices allocated to this job"
        )
    if os.environ.get("RAY_ADDRESS"):
        raise ValueError("Run in a clean shell without an existing RAY_ADDRESS")
    store = min(64, shutil.disk_usage("/dev/shm").free // (2 << 30))
    if store < 8:
        raise ValueError("Ray needs at least 16 GiB free in /dev/shm")
    python = work / "envs/verl/bin/python"
    check = "import torch, flash_attn; print(torch.cuda.device_count())"
    n = subprocess.check_output([python, "-c", check], text=True).strip().splitlines()[-1]
    if n != "8":
        raise ValueError(f"Expected eight GPUs in the training environment, found {n}")
    return store


@contextmanager
def process(args, root, env, log):
    """Stop only this launch's process group, including on a planned restart."""
    with log.open("a") as stream:
        child = subprocess.Popen(
            args, cwd=root, stdout=stream, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        try:
            yield child
        finally:
            try:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=20)
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def environment(work, run, local, store):
    root = work / "pear"
    auth = local / "ray_token"
    auth.write_text(secrets.token_hex(32))
    auth.chmod(0o600)
    # The cluster and the driver share a fresh local runtime and an authentication key.
    for folder in ("ray", "tmp", "home"):
        (local / folder).mkdir()
    env = {
        k: os.environ[k]
        for k in (
            "USER",
            "LANG",
            "PATH",
            "CUDA_VISIBLE_DEVICES",
            "LD_LIBRARY_PATH",
            "CUDA_DEVICE_ORDER",
        )
        if k in os.environ
    }
    env.setdefault("USER", str(os.getuid()))
    env.update(
        WORK_DIR=str(work),
        LOCAL_DIR=str(local),
        HOME=str(local / "home"),
        VERL_ENV=str(work / "envs/verl"),
        RAY_TMPDIR=str(local / "ray"),
        TMPDIR=str(local / "tmp"),
        RAY_AUTH_MODE="token",
        RAY_AUTH_TOKEN_PATH=str(auth),
        VLLM_RPC_BASE_PATH=str(local / "tmp"),
        VLLM_USE_FLASHINFER_SAMPLER="0",
        VLLM_NO_USAGE_STATS="1",
        DO_NOT_TRACK="1",
        RAY_USAGE_STATS_ENABLED="0",
        PORT="20000",
        PORT_BASE="20000",
        WORKER_PORT_MIN="10000",
        WORKER_PORT_MAX="12999",
        OBJECT_STORE_GB=str(store),
        NUM_CPUS="136",
        LIBERO_SERVERS_PER_NODE="48",
        PAIR_TRAINER_GPUS="2",
        PAIR_ROLLOUT_GPUS="6",
        RAY_memory_usage_threshold="0.95",
        DATUM_HEAD_CHUNK_ROWS="1024",
        DATUM_STREAMED_ADAMW="1",
        TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT="1800",
        PEAR_LOG_DIR=str(run / "sim"),
        VERL_USE_EXTERNAL_MODULES=EXTERNAL_MODULES,
        PYTHONPATH=f"{root}/pear/utils/sitecustomize:{root}:{root}/3rdparty/verl/src",
    )
    return env


def launch(recipe, work, model, run, goal, store):
    root = work / "pear"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    # Keep the full schedule across restarts. The smoke run also tests advancing the step limit.
    args = overrides(recipe, work, model, run, stamp, goal if recipe.smoke else recipe.steps)
    address = "127.0.0.1:20000"
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 20000))
    with TemporaryDirectory(prefix="dt-") as temp:
        env = environment(work, run, Path(temp), store)
        ray = work / "envs/verl/bin/ray"
        node = ["bash", "scripts/start_ray_node.sh", "pair"]
        with process(node, root, env, run / "ray.log") as cluster:
            deadline = time.monotonic() + 600
            while True:
                if cluster.poll() is not None or time.monotonic() > deadline:
                    raise ValueError(f"Ray failed to start. See {run / 'ray.log'}")
                try:
                    status = subprocess.run(
                        [ray, "status", f"--address={address}"],
                        cwd=root,
                        env=env,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=25,
                        check=False,
                    )
                    if status.returncode == 0:
                        break
                except subprocess.TimeoutExpired:
                    pass
                time.sleep(4)
            cmd = [
                "bash",
                "-ec",
                'source scripts/gpu_process_variables.sh "$VERL_ENV"\nexec "$VERL_ENV/bin/python" -m pear.trainer.main "$@"',
                "datum",
                *args,
            ]
            print(f"Training through update {goal}. Follow {run / 'train.log'}", flush=True)
            with process(cmd, root, dict(env, RAY_ADDRESS=address), run / "train.log") as trainer:
                while trainer.poll() is None:
                    if cluster.poll() is not None:
                        raise ValueError(f"Ray exited before training. See {run / 'ray.log'}")
                    if not recipe.smoke and goal < recipe.steps and latest(run) >= goal:
                        return
                    time.sleep(5)
                if trainer.returncode != 0 or latest(run) != goal:
                    raise ValueError(
                        f"Training ended without completing update {goal}. See {run / 'train.log'}"
                    )


def advance(recipe, work, model, run, shapes, store):
    done = latest(run)
    if not 0 <= done <= recipe.steps or done % recipe.interval:
        raise ValueError(f"Unexpected checkpoint step {done}")
    for goal in range(recipe.interval, recipe.steps + 1, recipe.interval):
        if goal > done:
            launch(recipe, work, model, run, goal, store)
            if latest(run) != goal:
                raise ValueError(f"Expected step {goal} to be saved")
        export(work, run, goal, shapes)
    print(f"Final checkpoint: {run / 'exports' / f'step_{recipe.steps}'}")


def train(recipe, work, model, run, resume):
    import fcntl

    with (work / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        subprocess.run(
            ["bash", "3rdparty/verl/scripts/checkout_verl.sh", "--check"],
            cwd=work / "pear",
            check=True,
        )
        store = hardware(work)
        shapes = initialize(run, recipe, model, resume)

        def terminate(signum, frame):
            raise SystemExit(128 + signum)

        previous = signal.signal(signal.SIGTERM, terminate)
        try:
            advance(recipe, work, model, run, shapes, store)
        finally:
            signal.signal(signal.SIGTERM, previous)

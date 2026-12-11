#!/usr/bin/env python3
"""Run one or more HIP heads sharing one pool of CUDA expert workers."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid


ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT.parent / "project-maya"
PACK = Path(os.environ.get("MAYA_POOL_PACK") or ROOT.parent / "maya-data/deepseek-iq2_xxs").expanduser().resolve()
MAX_HIP_HEADS = 8


def t10_devices():
    """Map PCI-ordered CUDA ordinals to (NVML index, total MiB) for helper GPUs."""
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,pci.bus_id,name,memory.total", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    ).splitlines()
    devices = sorted((row.split(",", 3) for row in rows), key=lambda row: row[1].strip().lower())
    return {i: (int(index), int(float(mem_mib))) for i, (index, _, _name, mem_mib) in enumerate(devices)
            if int(float(mem_mib)) > 0}


def t10_indices():
    """Map PCI-ordered CUDA ordinals to the NVML indices used by the Monitor."""
    return {i: idx for i, (idx, _) in t10_devices().items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--helpers", default="1,6", help="PCI-ordered T10 ordinals, 'auto' for all T10s, or empty for no helpers")
    p.add_argument("--hip-heads", help="comma-separated HIP ordinals; default selects the XTX on 116")
    p.add_argument("--context", type=int, default=32768)
    p.add_argument("--parallel", type=int, choices=(1, 2), default=1,
                   help="number of concurrent conversations on the HIP engine")
    p.add_argument("--concurrent-prefill", action="store_true",
                   help="batch text prefill spans from both conversation slots; compatible with DSpark")
    p.add_argument("--concurrent-prefill-chunks", action="store_true",
                   help="shared session-tagged chunk queue (implies --concurrent-prefill; straight layer splits only)")
    p.add_argument("--continuous-batching", action="store_true",
                   help="mix decode/DSpark and prompt tokens in one pass (16 rows by default); implies shared chunk queue")
    p.add_argument("--continuous-prefill-rows", type=int, default=15,
                    help="prompt-row budget per continuous batch; >15 enables experimental chunk mixed attention")
    p.add_argument("--continuous-stable-chunk", action="store_true",
                   help="use controlled chunk arithmetic; requires continuous batching and >15 prompt rows")
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--dspark", choices=("on", "none"), default="none")
    p.add_argument("--vision", choices=("on", "off"), default="off", help="enable the HIP head's built-in vision encoder")
    p.add_argument("--decode-only", action="store_true", help="keep bulk prefill on the lead for A/B testing")
    p.add_argument("--prefill-wire", choices=("f32", "f16"), default="f32")
    p.add_argument("--prefill-chunk", type=int, choices=(512, 1024, 1536, 2048, 2560, 3072, 3584, 4096), default=1024)
    p.add_argument("--prefill-swap", type=int, choices=range(65), metavar="0..64", default=4,
                   help="maximum on-demand expert loads a helper accepts per layer chunk; 0 disables")
    p.add_argument("--pin-helper-outputs", action="store_true",
                   help="try pinning helper result pages in the HIP process for asynchronous DMA")
    p.add_argument("--profile-prefill", action="store_true", help="record lead GPU times by stage")
    p.add_argument("--prefill-layout", choices=("auto", "chunk-major"), default="auto")
    p.add_argument("--kv-dir", type=Path, help="persist the lead's KV slots here across clean restarts")
    p.add_argument("--state", type=Path, required=True)
    a = p.parse_args()
    try:
        ids = [int(x) for x in a.helpers.split(",")] if a.helpers and a.helpers != "auto" else []
        heads = [int(x) for x in a.hip_heads.split(",")] if a.hip_heads is not None else [0]
    except ValueError:
        p.error("GPU lists must contain comma-separated ordinals")
    detected_devs = {}
    detected = {}
    if a.helpers:
        try:
            detected_devs = t10_devices()
            detected = {i: idx for i, (idx, _) in detected_devs.items()}
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            p.error(f"could not enumerate T10 helpers: {exc}")
        if a.helpers == "auto":
            ids = list(detected)
        if not ids or len(set(ids)) != len(ids) or not set(ids).issubset(detected):
            p.error(f"each helper must be a distinct detected T10 ordinal; detected: {list(detected)}")
    if not 1 <= len(heads) <= MAX_HIP_HEADS or len(set(heads)) != len(heads) or min(heads) < 0:
        p.error(f"select up to {MAX_HIP_HEADS} distinct nonnegative HIP ordinals")
    if a.continuous_batching:
        a.concurrent_prefill_chunks = True
    if a.concurrent_prefill_chunks:
        a.concurrent_prefill = True
    if a.concurrent_prefill and a.parallel != 2:
        p.error("--concurrent-prefill requires --parallel 2")
    if a.continuous_prefill_rows < 1:
        p.error("--continuous-prefill-rows must be positive")
    if a.continuous_stable_chunk:
        if not a.continuous_batching or a.continuous_prefill_rows <= 15:
            p.error("--continuous-stable-chunk requires --continuous-batching and --continuous-prefill-rows >15")
        a.decode_only = True
    yoco_split = os.environ.get("MAYA_POOL_YOCO_SPLIT") == "1"
    if yoco_split and (heads not in ([0, 1], [0, 1, 2]) or a.dspark != "on"):
        p.error("MAYA_POOL_YOCO_SPLIT=1 requires --hip-heads 0,1 or 0,1,2 and --dspark on")
    if len(heads) > 1 and a.kv_dir is not None and not yoco_split:
        p.error("use a fresh state without --kv-dir for the experimental multi-head layout")
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((a.host, a.port))

    state = a.state.resolve()
    state.mkdir(parents=True, exist_ok=False)
    hip, cuda = (ROOT / f"build-{name}" / "maya-ds4" for name in ("hip", "cuda"))
    front_profile = state / "front-profile.bin"
    seed = ORIGINAL / "data/expert-profile-ds4.bin"
    shutil.copyfile(seed, front_profile)
    lib = "/usr/local/cuda-13.3/lib64:/usr/local/cuda-13.3/targets/x86_64-linux/lib"
    clean = dict(os.environ)
    numa_cfg = os.environ.get("MAYA_POOL_NUMA_NODE", "auto").strip().lower()
    numa_node = None
    if numa_cfg not in ("", "off", "none", "-1"):
        if numa_cfg == "auto":
            if Path("/sys/devices/system/node/node1").exists():
                gpu_nodes = set()
                for vendor_path in Path("/sys/bus/pci/devices").glob("*/vendor"):
                    try:
                        v = vendor_path.read_text().strip()
                        if v in ("0x1002", "0x10de"):
                            cls = (vendor_path.parent / "class").read_text().strip()
                            if cls.startswith("0x03"):
                                n = int((vendor_path.parent / "numa_node").read_text().strip())
                                if n >= 0:
                                    gpu_nodes.add(n)
                    except OSError:
                        pass
                if len(gpu_nodes) == 1:
                    numa_node = next(iter(gpu_nodes))
        else:
            numa_node = int(numa_cfg)
    numa_prefix = []
    if numa_node is not None and shutil.which("numactl"):
        # Bind CPU affinity only so ds4_main.cpp keeps set_mempolicy(MPOL_LOCAL),
        # allocating local to Socket `numa_node` without enabling NUMA hinting faults.
        numa_prefix = ["numactl", f"--cpunodebind={numa_node}"]
        clean["DS4_NUMA_NODE"] = str(numa_node)
        print(f"expert pool: binding engine and workers to NUMA node {numa_node}", file=sys.stderr, flush=True)
    for key in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL",
                "MAYA_API_KEY", "MAYA_MIXED_FRONT", "DS4_SPLIT", "DS4_RHELPER", "DS4_RHELPER_SERVE", "DS4_RHELPER_POOL",
                "DS4_RHELPER_SHARD", "DS4_RHELPER_SHARD_WEIGHT", "DS4_RHELPER_POOL_PREFILL", "DS4_RHELPER_RESIDENCY", "DS4_RHELPER_POOL_F16",
                "DS4_RHELPER_POOL_SWAP", "DS4_RHELPER_POOL_PIN_OUT", "DS4_RHELPER_POOL_LEADS",
                "DS4_CONCURRENT_PREFILL", "MAYA_DS4_CONCURRENT_PREFILL",
                "MAYA_DS4_CONCURRENT_PREFILL_CHUNKS", "DS4_CONCURRENT_PREFILL_CHUNKS",
                "MAYA_DS4_PREFILL_FIXED_HELPERS", "MAYA_DS4_CONTINUOUS_BATCH",
                "MAYA_DS4_CONTINUOUS_PREFILL_ROWS", "DS4_HC_FUSE", "DS4_DECODE_TRIM"):
        clean.pop(key, None)
    front_env = dict(ROCR_VISIBLE_DEVICES="GPU-02b51d3f1d81e016", DS4_BORROW="0", MAYA_DS4_SLOT_KEEP="0",
                     DS4_LANE_CAL=str(state / "front-lane.txt"), MAYA_DS4_LATE_FILE="none",
                     MAYA_DS4_LT_STORE=str(state / "front-lt.txt"))
    if numa_node is not None:
        front_env["DS4_NUMA_NODE"] = str(numa_node)
    for key in ("DS4_HC_FUSE", "DS4_DECODE_TRIM"):
        if os.environ.get(key):
            front_env[key] = os.environ[key]
    if a.hip_heads is not None:
        front_env.pop("ROCR_VISIBLE_DEVICES")
    if a.concurrent_prefill:
        front_env["MAYA_DS4_CONCURRENT_PREFILL"] = "1"
    if a.concurrent_prefill_chunks:
        front_env["MAYA_DS4_CONCURRENT_PREFILL_CHUNKS"] = "1"
        front_env["MAYA_DS4_PREFILL_FIXED_HELPERS"] = "1"
    if a.continuous_batching:
        front_env["MAYA_DS4_CONTINUOUS_BATCH"] = "1"
        front_env["MAYA_DS4_CONTINUOUS_PREFILL_ROWS"] = str(a.continuous_prefill_rows)
    if a.continuous_stable_chunk:
        front_env.update(MAYA_DS4_CHUNK_NATIVE_HC_CHECK="1",
                         MAYA_DS4_CHUNK_SPLIT_PROJECT_CHECK="1",
                         MAYA_DS4_CHUNK_EXACT_SUM_CHECK="1",
                         DS4_LT="0", MAYA_DS4_NO_TC="1", MAYA_DS4_NO_LIGHT="1",
                         MAYA_DS4_EXPERT_MMQ="0", MAYA_DS4_PREFILL_FUSED="0")
    kv_lock = None
    if a.kv_dir is not None:
        kv_dir = a.kv_dir.resolve()
        kv_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        kv_lock = (kv_dir / ".launcher.lock").open("a")
        try:
            fcntl.flock(kv_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error(f"KV directory already in use: {kv_dir}")
        front_env.update(MAYA_DS4_SLOT_KEEP="1", MAYA_DS4_SLOT_DIR=str(kv_dir))
        clean.update(MAYA_ENGINE_QUIT_S="90", MAYA_ENGINE_WRAP_S="10")
    common = ["--pack", str(PACK), "--threads", "on", "--tp", "1",
              "--mmap-experts", "on", "--no-expert-cache"]
    names = [f"/maya-pool-{uuid.uuid4().hex}-{idx}" for idx in ids]
    if names:
        front_env["DS4_RHELPER_POOL"] = ",".join(names)
        front_env["DS4_RHELPER_RESIDENCY"] = str(state / "lead-residency.bin")
        if not a.decode_only:
            front_env["DS4_RHELPER_POOL_PREFILL"] = "1"
            front_env["DS4_PROMPT_PICK"] = "length:64"
            front_env["DS4_CHUNK_MIN"] = "64"
            front_env["DS4_RHELPER_POOL_F16"] = str(int(a.prefill_wire == "f16"))
            front_env["DS4_RHELPER_POOL_SWAP"] = str(a.prefill_swap)
            front_env["DS4_RHELPER_POOL_PIN_OUT"] = str(int(a.pin_helper_outputs))
    if a.profile_prefill:
        front_env["DS4_PROF"] = "1"
        front_env["DS4_FLOW_STATS"] = "1"
    if a.prefill_layout == "chunk-major":
        front_env["DS4_LAYER_MAJOR"] = "0"
        front_env["DS4_FLOW_BUFFERED"] = str(a.context)
    if yoco_split:
        split = os.environ.get("MAYA_POOL_SPLIT") or ("10,10,20" if len(heads) == 3 else "20,20")
        front_env.update(DS4_SPLIT=split, DS4_DSPARK_GROUP="1", DS4_YOCO="1")
    # Production fast continuous batching; keep diagnostic arithmetic disabled.
    if os.environ.get("MAYA_POOL_CONTINUOUS_BATCH", "0") == "1":
        if a.parallel != 2:
            raise ValueError("continuous batching requires parallel=2")
        front_env.update(MAYA_DS4_CONCURRENT_PREFILL="1",
                         MAYA_DS4_CONCURRENT_PREFILL_CHUNKS="1",
                         MAYA_DS4_PREFILL_FIXED_HELPERS="1",
                         MAYA_DS4_CONTINUOUS_BATCH="1",
                         MAYA_DS4_CONTINUOUS_PREFILL_ROWS="512",
                         MAYA_DS4_CHUNK_NATIVE_HC_CHECK="0",
                         MAYA_DS4_CHUNK_SPLIT_PROJECT_CHECK="0",
                         MAYA_DS4_CHUNK_EXACT_SUM_CHECK="0",
                         DS4_LT="1", MAYA_DS4_NO_TC="0", MAYA_DS4_NO_LIGHT="0",
                         MAYA_DS4_EXPERT_MMQ="0", MAYA_DS4_PREFILL_FUSED="0")
    cfg = dict(cwd=str(ROOT), backend="hip", gpu=heads, mixed_gpus=False, model_name="testmodel",
               installer={"family": "deepseek", "quant": "DeepSeek-V4.1-Flash-1017"},
               tokenizer=str(PACK / "tokenizer"), log=str(state / "engine.log"), host=a.host, port=a.port,
               lib_dirs=["/opt/rocm/core/lib"], exe=str(hip), parallel=a.parallel,
               sampling={"temperature": 1.0, "top_p": 0.95}, reasoning_effort=50, env=front_env,
               args=[*common, "--parallel", str(a.parallel), "--vision", a.vision,
                     "--expert-profile", str(front_profile), "--max-context", str(a.context),
                     "--dspark", a.dspark, "--prefill-chunk", str(a.prefill_chunk)])
    config = state / "runtime.json"

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, stop)
    workers = []
    api = None
    usable_mib = [max(1024, detected_devs[idx][1] - 2048) for idx in ids]
    weights = [max(1, round(m / 1024)) for m in usable_mib]
    weight_total = sum(weights)
    # Skip the 2-minute CPU-lane page-cache read-ahead on the lead when the helper
    # pool's usable VRAM comfortably holds all nonresident experts (~75 GB).
    if names and "DS4_WARM_CAP_GB" not in os.environ and sum(usable_mib) >= 75 * 1024:
        front_env["DS4_WARM_CAP_GB"] = "0"
    weight_lo = 0
    try:
        for shard, (idx, name, weight) in enumerate(zip(ids, names, weights)):
            profile = state / f"worker-{idx}-profile.bin"
            shutil.copyfile(seed, profile)
            env = dict(clean, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(idx), LD_LIBRARY_PATH=lib,
                       DS4_RHELPER_SERVE=name, DS4_RHELPER_HOT="1", DS4_RHELPER_ONLY="1",
                       DS4_RHELPER_SHARD=f"{shard}/{len(ids)}/0", DS4_BORROW="0", DS4_WARM_CAP_GB="0",
                       DS4_RHELPER_RESIDENCY=front_env["DS4_RHELPER_RESIDENCY"],
                       DS4_RHELPER_POOL_LEADS=str(len(heads)),
                       DS4_RHELPER_POOL_SWAP=front_env.get("DS4_RHELPER_POOL_SWAP", "0"),
                       DS4_LANE_CAL="none", MAYA_DS4_LT_STORE="", MAYA_DS4_LATE_FILE="none",
                       MAYA_DS4_SLOT_KEEP="0")
            if len(ids) > 1 and weight_total > 0:
                env["DS4_RHELPER_SHARD_WEIGHT"] = f"{weight_lo}:{weight_lo + weight}/{weight_total}"
            weight_lo += weight
            with (state / f"worker-{idx}.log").open("wb") as log:
                workers.append(subprocess.Popen(
                    [*numa_prefix, str(cuda), *common, "--parallel", "1", "--vision", "off", "--max-context", "4352", "--dspark", "none",
                     "--prefill-chunk", str(a.prefill_chunk), "--reserve-mib", "1024",
                     "--expert-profile", str(profile), "--serve"],
                    cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True))
        for worker in workers:
            if worker.poll() is not None:
                raise RuntimeError(f"helper exited during startup: see {state}")
        if workers:
            cfg["expert_pool_workers"] = {detected[idx]: worker.pid for idx, worker in zip(ids, workers)}
        config.write_text(json.dumps(cfg, indent=2) + "\n")
        api = subprocess.Popen([*numa_prefix, sys.executable, str(ROOT / "serve/server.py"), "--engine", "maya",
                                 "--config", str(config), "--port", str(a.port), "--api-key", "", "--parent-pipe"],
                                cwd=ROOT, env=clean, stdin=subprocess.PIPE, start_new_session=True)
        return api.wait()
    finally:
        for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
            signal.signal(sig, signal.SIG_IGN)
        if api is not None and api.stdin:
            # Tell Maya to send QUIT before touching the workers' processes.
            api.stdin.close()
            if kv_lock is not None:
                try:
                    api.wait(timeout=110)
                except subprocess.TimeoutExpired:
                    print("Maya did not finish its KV shutdown in time", file=sys.stderr)
        children = ([api] if api is not None else []) + workers
        for child in children:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
        deadline = time.monotonic() + 5
        for child in children:
            try:
                child.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        for name in names:
            (Path("/dev/shm") / name[1:]).unlink(missing_ok=True)
        if kv_lock is not None:
            kv_lock.close()


if __name__ == "__main__":
    sys.exit(main())

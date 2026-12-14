"""The ONE Modal launcher for `ti` (H9). Modal's SDK is Python-only, so this file only builds the image and runs a
`ti` command line in it; all logic (training, export, parity, preflight) is in the Rust hub. A new job = new `ti`
arguments or a new `ti` subcommand, never a new script. Drive it with `ti train modal ...` (src/modal.rs), not by hand.

Cost rules (engine repo docs/runbooks/MODAL.md): one container, hard `timeout` around the command, GPU fallback list, $30/month cap.

Layout on the Volume `ti-data`:   /vol/data/*.tdat|.manifest.json   packed datasets (uploaded ONCE, `ti train modal put`)
                                  /vol/nets/*.tnn                    init nets
                                  /vol/runs/<tag>/                   outputs of a run (`ti train modal fetch --tag`)

Image: engine crate + nets -> dependency layer (workspace Cargo.toml/lock + 3 crate manifests + dummy mains: bullet, flate2, CUDA build) -> hub crates.
The dependency layer is cached by Modal until Cargo.toml/Cargo.lock/engine change, so a hub source edit rebuilds only the hub binaries.
The hub is built from a `git archive` snapshot of the committed HEAD (an edit during upload aborts the build; a run
must map to a git ref); uncommitted changes are NOT shipped (a warning is printed).
"""
import os
import sys

import modal

HUB_REPO = r"C:\gitProjects\hub-tsn4"
ENGINE = os.environ.get("TI_MODAL_ENGINE", r"C:\gitProjects\mainpromo-ataxx")  # D1520: defaults to main; override via TI_MODAL_ENGINE for experimental arch branches
SNAP_ROOT = r"C:\gitProjects\logs\ti_snap"
PATCH = (
    '[patch."https://github.com/titaniummachine1/titanium-ataxx"]\n'
    'titanium = { path = "/src/engine/crates/titanium" }\n\n'
    '[patch."https://github.com/jw1912/bullet"]\n'
    'bullet-trainer = { path = "/src/hub/vendor/bullet/crates/trainer" }\n'
    'bullet-compiler = { path = "/src/hub/vendor/bullet/crates/compiler" }\n'
    'bullet-gpu = { path = "/src/hub/vendor/bullet/crates/gpu" }\n'
)
CPU = float(os.environ.get("TI_CPU", "4"))  # vCPUs of the container (loader threads); the loader may be the cap, see REVIEW_NOTES N4
RUSTFLAGS = "-C target-cpu=x86-64-v3 -L /usr/local/cuda/lib64/stubs"
GIT_HEAD = (
    __import__("subprocess").check_output(["git", "-C", HUB_REPO, "rev-parse", "HEAD"], text=True).strip()
    if modal.is_local()
    else "modal"
)
MODAL_BUILD_ENV = "CUDA_PATH=/usr/local/cuda TI_ALLOW_OPTIMIZED=1 TI_HUB_ALLOW_BUILD=1 TI_HUB_GIT_HEAD='%s' RUSTFLAGS='%s'" % (GIT_HEAD, RUSTFLAGS)
BUILD = "cd /src/hub && %s $HOME/.cargo/bin/cargo build --release -p ti-worker --features cuda --bin ti-worker" % MODAL_BUILD_ENV
# CPU-only build: the CUDA binary links libcuda.so.1 and cannot even start on a CPU
# container, so game generation uses a second, CUDA-free binary. Skip BUILD_CPU on
# pure GPU training launches so cached dep layers never recompile turso_sync_engine.
BUILD_CPU = "cd /src/hub && CARGO_TARGET_DIR=/src/hub/target-cpu %s $HOME/.cargo/bin/cargo build --release -p ti-worker --bin ti-worker" % MODAL_BUILD_ENV
WANT_CPU = any("gen_main" in a for a in sys.argv) or os.environ.get("TI_MODAL_WITH_CPU") == "1"


def _snapshot():
    import subprocess
    import tarfile

    sha = subprocess.check_output(["git", "-C", HUB_REPO, "rev-parse", "--short=8", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", HUB_REPO, "status", "--porcelain", "--untracked-files=no"], text=True)
    if dirty.strip():
        print("WARNING: uncommitted hub changes are NOT in this build:\n" + dirty)
    dst = os.path.join(SNAP_ROOT, sha)
    if not os.path.isdir(os.path.join(dst, "src")):
        os.makedirs(dst, exist_ok=True)
        tar = dst + ".tar"
        subprocess.check_call(["git", "-C", HUB_REPO, "archive", "-o", tar, "HEAD"])
        with tarfile.open(tar) as t:
            t.extractall(dst)
        os.remove(tar)
    os.makedirs(os.path.join(dst, ".cargo"), exist_ok=True)
    with open(os.path.join(dst, ".cargo", "config.toml"), "w", newline="\n") as f:
        f.write(PATCH)
    print("hub build source = %s (HEAD %s)" % (dst, sha))
    return dst


HUB = _snapshot() if modal.is_local() else "/unused"

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("curl", "build-essential", "pkg-config", "git", "ca-certificates")
    .run_commands("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable")
    .add_local_dir(ENGINE + r"\crates\titanium", "/src/engine/crates/titanium", copy=True, ignore=["target"])
    .add_local_file(ENGINE + r"\data\nnue\nnue_main.tnn", "/src/engine/data/nnue/nnue_main.tnn", copy=True)
    .add_local_file(ENGINE + r"\data\nnue\fut_small.tsn", "/src/engine/data/nnue/fut_small.tsn", copy=True)
    # the current engine also include_bytes!s these two (config.rs pin test, policy.rs head)
    .add_local_file(ENGINE + r"\data\nnue\BUNDLE.txt", "/src/engine/data/nnue/BUNDLE.txt", copy=True)
    .add_local_file(ENGINE + r"\data\nnue\policy_main.bin", "/src/engine/data/nnue/policy_main.bin", copy=True)
    # D1520: the per-stage knob table is include_str!'d too since D1369
    .add_local_file(ENGINE + r"\data\nnue\knobs_main.txt", "/src/engine/data/nnue/knobs_main.txt", copy=True)
    # dependency layer: only the manifests + patched bullet vendor + dummy mains, so bullet/CUDA/flate2 are compiled once and cached
    .add_local_dir(HUB + r"\vendor", "/src/hub/vendor", copy=True, ignore=["target"])
    .add_local_file(HUB + r"\Cargo.toml", "/src/hub/Cargo.toml", copy=True)
    .add_local_file(HUB + r"\Cargo.lock", "/src/hub/Cargo.lock", copy=True)
    .add_local_file(HUB + r"\.cargo\config.toml", "/src/hub/.cargo/config.toml", copy=True)
    .add_local_file(HUB + r"\crates\ti\Cargo.toml", "/src/hub/crates/ti/Cargo.toml", copy=True)
    .add_local_file(HUB + r"\crates\ti-worker\Cargo.toml", "/src/hub/crates/ti-worker/Cargo.toml", copy=True)
    .add_local_file(HUB + r"\crates\ti-common\Cargo.toml", "/src/hub/crates/ti-common/Cargo.toml", copy=True)
    .run_commands(
        "mkdir -p /src/hub/crates/ti/src /src/hub/crates/ti-worker/src /src/hub/crates/ti-common/src"
        " && echo 'fn main(){}' > /src/hub/crates/ti/src/main.rs"
        " && echo 'fn main(){}' > /src/hub/crates/ti-worker/src/main.rs"
        " && echo '' > /src/hub/crates/ti-common/src/lib.rs",
        BUILD,
        "rm -rf /src/hub/crates /src/hub/target/release/ti* /src/hub/target/release/deps/ti* /src/hub/target/release/.fingerprint/ti*",
    )
    .add_local_dir(HUB + r"\tools", "/src/hub/tools", copy=True)
    .add_local_dir(HUB + r"\crates", "/src/hub/crates", copy=True)
    .run_commands(
        (BUILD + " && cp target/release/ti-worker /usr/local/bin/ti-cuda" + " && " + BUILD_CPU + " && cp target-cpu/release/ti-worker /usr/local/bin/ti")
        if WANT_CPU
        else (BUILD + " && cp target/release/ti-worker /usr/local/bin/ti-cuda")
    )
)
vol = modal.Volume.from_name("ti-data", create_if_missing=True)
app = modal.App("ti-train", image=image)


def sh(cmd):
    import subprocess
    import time

    t = time.time()
    print("$ " + cmd, flush=True)
    r = subprocess.run(cmd, shell=True)
    print("[exit %d, %.1f s]" % (r.returncode, time.time() - t), flush=True)
    return r.returncode


# GPU selection: override via TI_MODAL_GPU (comma-separated fallback or single GPU); default puts L4 first (LAWS D19).
GPU_RAW = [g.strip() for g in os.environ.get("TI_MODAL_GPU", "L4,A10G").split(",") if g.strip()]
GPU = GPU_RAW[0] if len(GPU_RAW) == 1 else GPU_RAW
# Memory: the whole training .tdat (~2.0-2.9 GB) lives in RAM (`--ram`), 16 GiB is plenty.
@app.function(gpu=GPU, cpu=CPU, memory=16384, timeout=6 * 3600, volumes={"/vol": vol})
def run(tag: str, args: str, timeout_min: int = 30) -> int:
    """Run `ti <args>` under a hard `timeout`; outputs belong in /vol/runs/<tag> (the caller puts --out there)."""
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc")
    os.makedirs("/vol/runs/%s" % tag, exist_ok=True)
    # GPU function: the CUDA build (the image keeps `ti` = CPU-only build for the gen containers)
    rc = sh("TI_ALLOW_UNSTAMPED=1 timeout %dm ti-cuda %s" % (timeout_min, args))
    if rc == 124:
        print("TIMEOUT: killed after %d min (cost cap)" % timeout_min)
    vol.commit()
    return rc


@app.local_entrypoint()
def main(tag: str, args: str, timeout_min: int = 30):
    rc = run.remote(tag, args, timeout_min)
    print("RUN %s exit code %d" % (tag, rc))
    raise SystemExit(rc)


# ---------------------------------------------------------------- game generation
# CPU-only: game generation needs no GPU, and the GPU function above would bill an
# L4/T4/A10G for pure CPU work. Measured locally: ~8.2 core-s per 100 ms game plus
# ~2.3 core-s to relabel it at 5k, i.e. ~7.3k games per dollar at Modal CPU rates.
GEN_CPU = float(os.environ.get("TI_GEN_CPU", "1"))
GEN_MEM = int(os.environ.get("TI_GEN_MEM_MB", "2048"))


@app.function(cpu=GEN_CPU, memory=GEN_MEM, timeout=4 * 3600, volumes={"/vol": vol}, max_containers=100)
def gen(tag: str, shard: int, games: int, time_ms: int = 100, timeout_min: int = 120, book0: int = 0) -> int:
    """One shard of fresh self-play games, written straight onto the volume."""
    os.makedirs("/vol/runs/%s" % tag, exist_ok=True)
    out = "/vol/runs/%s/shard%03d" % (tag, shard)
    # botzone rules are built into `ti gen` (bz_over/bz_counts); no flags needed
    cmd = (
        "TI_ALLOW_UNSTAMPED=1 timeout %dm ti gen --out %s.jsonl --games %d --time-ms %d "
        "--book /vol/data/book50k_std5k.txt --book0 %d --tt-bits 18"
    ) % (timeout_min, out, games, time_ms, book0)
    rc = sh(cmd)
    if rc == 124:
        print("TIMEOUT: shard %d killed after %d min (cost cap)" % (shard, timeout_min))
    vol.commit()
    return rc


@app.local_entrypoint()
def gen_main(tag: str, games: int = 250, shards: int = 20, time_ms: int = 100, timeout_min: int = 120):
    """Fan out `shards` CPU containers; each plays `games` games on its own book slice."""
    hs = [gen.spawn(tag, i, games, time_ms, timeout_min, i * games) for i in range(shards)]
    rcs = [h.get() for h in hs]
    bad = [r for r in rcs if r != 0]
    print("gen: %d shards, %d games each, exit codes %s" % (shards, games, rcs))
    raise SystemExit(0 if not bad else 1)





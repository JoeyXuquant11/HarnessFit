#!/usr/bin/env python3
"""Isolated 8-GPU MTT S5000 LPT-scheduled runner for Groups A/B/C (1600 slots) Thinking+64K+500K."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import itertools
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from urllib.request import urlopen

EXP_ROOT = Path("/datapool/xuyijie/harnessfit/exp_thinking_64k")
REPO = EXP_ROOT / "repo"
DATA = Path("/datapool/xuyijie/harnessfit/data/swe-bench-verified-mini")
MODEL_NAME = "qwen9b"
MODEL_REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
GROUP_CONFIGS = {
    "A": ("00000", "00011", "00101", "01010", "11101", "11110"),
    "B": ("00110", "01001", "10001", "10100", "11011"),
    "C": ("01100", "01111", "10010", "10111", "11000"),
}
SEEDS = (0, 1)
SETTINGS = {
    "turns": 40,
    "context": 65536,
    "total_tokens": 500000,
    "max_output": 16384,
    "temperature": 0.6,
    "command_timeout": 90,
    "stall": 6,
}

def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def is_slot_done(group: str, cfg: str, seed: int, iss: str) -> bool:
    slot = EXP_ROOT / "runs" / group / MODEL_NAME / cfg / str(seed) / iss
    rp, pp, tp = slot / "result.json", slot / "prediction.json", slot / "trace.jsonl"
    if not (rp.exists() and pp.exists() and tp.exists()):
        return False
    try:
        r = json.loads(rp.read_text(encoding="utf-8"))
        if r.get("status") == "infra_error":
            return False
        if r.get("settings") != SETTINGS:
            return False
        if not r.get("sampling", {}).get("enable_thinking", False):
            return False
        if r.get("prediction_sha256") != sha_bytes(pp.read_bytes()):
            return False
        if r.get("trace_sha256") != sha_bytes(tp.read_bytes()):
            return False
        return True
    except Exception:
        return False

def load_lpt_issues(tasks_path: Path) -> list[str]:
    lpt_file = EXP_ROOT / "lpt_issues.json"
    all_iss = [json.loads(l)["instance_id"] for l in tasks_path.read_text().splitlines() if l.strip()]
    if lpt_file.exists():
        order = json.loads(lpt_file.read_text())
        if set(order) == set(all_iss):
            return order
    return all_iss

def verify_endpoint(base_url: str):
    base = base_url.rstrip("/")
    with urlopen(base + "/models", timeout=10) as r:
        data = json.load(r)["data"]
    cards = [c for c in data if c["id"] == MODEL_NAME]
    if len(cards) != 1 or cards[0]["max_model_len"] < SETTINGS["context"]:
        raise RuntimeError(f"Bad endpoint {base_url}: {cards}")
    return cards[0]["max_model_len"]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--groups", default="A,B")
    p.add_argument("--tasks", type=Path, default=DATA / "tasks.jsonl")
    p.add_argument("--ports", default="18000,18001,18002,18003,18004,18005,18006,18007")
    p.add_argument("--per-gpu-jobs", type=int, default=8)
    p.add_argument("--continue-on-error", action="store_true", default=True)
    args = p.parse_args()

    groups = [g.strip().upper() for g in args.groups.split(",") if g.strip()]
    issues = load_lpt_issues(args.tasks)

    # LPT order: slowest issues FIRST across all (A+B configs x 2 seeds) -> eliminates tail stall!
    all_slots = []
    for iss in issues:
        for seed in SEEDS:
            for grp in groups:
                for cfg in GROUP_CONFIGS[grp]:
                    all_slots.append((grp, cfg, seed, iss))

    done_existing = [k for k in all_slots if is_slot_done(*k)]
    todo = [k for k in all_slots if not is_slot_done(*k)]

    ports = [x.strip() for x in args.ports.split(",") if x.strip()]
    base_urls = [f"http://127.0.0.1:{pt}/v1" for pt in ports]
    total_jobs = len(ports) * args.per_gpu_jobs

    print(
        f"[{socket.gethostname()}] Groups {groups} Thinking+64K+500K (LPT-ordered, all {len(issues)} issues)\n"
        f"Total slots: {len(all_slots)} | Already verified: {len(done_existing)} | To run: {len(todo)}\n"
        f"Settings: {SETTINGS}\n"
        f"Endpoints: {len(ports)} GPUs x {args.per_gpu_jobs}/GPU = {total_jobs} concurrency",
        flush=True,
    )
    if not todo:
        return

    for url in base_urls:
        mlen = verify_endpoint(url)
        print(f"  Verified {url} (max_model_len={mlen})", flush=True)

    env = dict(os.environ, HFIT_MODEL_REVISION=MODEL_REV)
    env.setdefault("DOCKER_HOST", "unix:///tmp/hfit_d29_ov2_rt/docker.sock")

    ep_lock = threading.Lock()
    ep_inflight = {u: 0 for u in base_urls}
    stats_lock = threading.Lock()
    done_cnt = 0
    err_cnt = 0
    tot_comp_toks = 0
    t_start = time.monotonic()

    def pick_ep():
        with ep_lock:
            u = min(base_urls, key=lambda x: ep_inflight[x])
            ep_inflight[u] += 1
            return u

    def free_ep(u):
        with ep_lock:
            ep_inflight[u] -= 1

    def run_one(key):
        nonlocal done_cnt, err_cnt, tot_comp_toks
        grp, cfg, seed, iss = key
        if is_slot_done(grp, cfg, seed, iss):
            return
        url = pick_ep()
        port_tag = url.split(":")[-1].split("/")[0]
        out_dir = EXP_ROOT / "runs" / grp
        t0 = time.monotonic()
        try:
            cmd = [
                sys.executable, "-B", str(REPO / "run.py"),
                "--tasks", str(args.tasks),
                "--out", str(out_dir),
                "--model", MODEL_NAME,
                "--base-url", url,
                "--config", cfg,
                "--seed", str(seed),
                "--instance-id", iss,
            ]
            for k, v in SETTINGS.items():
                cmd.extend(["--" + k.replace("_", "-"), str(v)])
            print(f"[START :{port_tag}] {grp}/{cfg} s={seed} {iss}", flush=True)
            p_run = subprocess.run(cmd, env=env)
            dt = time.monotonic() - t0
            if p_run.returncode != 0:
                with stats_lock:
                    err_cnt += 1
                print(f"[ERR :{port_tag} rc={p_run.returncode} {dt:.1f}s] {grp}/{cfg} s={seed} {iss}", flush=True)
                if not args.continue_on_error:
                    raise RuntimeError(f"Slot failed: {key}")
            else:
                res = json.loads((out_dir / MODEL_NAME / cfg / str(seed) / iss / "result.json").read_text())
                ct = int(res.get("completion_tokens", 0))
                pt = int(res.get("prompt_tokens", 0))
                st = res.get("status")
                steps = res.get("steps")
                pb = res.get("patch_bytes")
                with stats_lock:
                    done_cnt += 1
                    tot_comp_toks += ct
                    cur_done = done_cnt
                    cur_ct = tot_comp_toks
                elapsed = max(time.monotonic() - t_start, 1e-3)
                rate_hr = cur_done / (elapsed / 3600.0)
                eta_hr = (len(todo) - cur_done) / max(rate_hr, 1e-6)
                print(
                    f"[DONE {cur_done}/{len(todo)} {dt:.1f}s rate={rate_hr:.1f}/hr eta={eta_hr:.2f}h agg_gen={cur_ct/elapsed:.0f}tok/s] "
                    f"{grp}/{cfg} s={seed} {iss} status={st} steps={steps} pt={pt} ct={ct} patch={pb}B",
                    flush=True,
                )
        finally:
            free_ep(url)

    remaining = iter(todo)
    with ThreadPoolExecutor(max_workers=total_jobs) as pool:
        active = {pool.submit(run_one, k) for k in itertools.islice(remaining, total_jobs)}
        while active:
            finished, active = wait(active, return_when=FIRST_COMPLETED)
            for fut in finished:
                fut.result()
            active.update(pool.submit(run_one, k) for k in itertools.islice(remaining, len(finished)))

    wall = time.monotonic() - t_start
    print(f"FINISHED: done={done_cnt}/{len(todo)} errors={err_cnt} wall={wall/60:.1f}min avg_gen={tot_comp_toks/max(wall,1):.1f}tok/s", flush=True)
    if err_cnt:
        sys.exit(1)

if __name__ == "__main__":
    main()

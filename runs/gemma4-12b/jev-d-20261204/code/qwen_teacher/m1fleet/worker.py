"""M1 full-run worker (systemd m1worker.service on every m1fleet box; no Mac on the critical path).

Work queue: s3://BUCKET/plan/shards.json (ordered: decision -> programs -> ja translate) + plan/ja_shards.json (written once, when all
ja translate shards are done). Assignment = atomic claim objects state/claims/<shard>.json (S3 conditional put, If-None-Match '*');
a restarted box resumes its own claimed shard (local partial output, else the largest partial in S3). Claims held by a STOPPED instance
are taken over by any idle worker (or the coordinator) -> unfinished shards are reassigned.
Outputs: every 5 min ~/out/<shard>.* -> s3://BUCKET/out/<instance>/ ; progress/<instance>.json ; ledger/session_<instance>_<launch>.json.
Spend: base (ledger/base.json, pre-fleet spend from the Mac ledger) + sum over all sessions of elapsed x price; for running m1fleet
instances the current session uses max(S3 elapsed, now - LaunchTime from DescribeInstances). Stop (aws ec2 stop-instances on itself,
else shutdown) when: no work left for this box, global spend >= CAP - margin, uptime >= 24 h, or a HALT marker (gate failure).
Gates (in teacher.py): G-T0 running mass >= 0.95 after 30 items, G-T1 running accuracy >= 0.95 after 300 gold items -> exit 3/4 -> HALT.
Phase merges (by whichever worker finishes the last shard of a phase, guarded by a conditional marker):
  out/stage1_pool.jsonl + out/stage1_dset.jsonl (state/PHASE_decision_DONE), out/programs_pset.jsonl, out/ja_stage1.jsonl / ja_programs.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

import boto3
from botocore.exceptions import ClientError

BUCKET = os.environ.get("M1_BUCKET", "atra-m1-teacher-<aws-account>")
REGION = "ap-northeast-1"; PRICE = float(os.environ.get("M1_PRICE", "3.0")); CAP = float(os.environ.get("M1_CAP", "420"))
MARGIN = 4.0; MAXH = 24.0; SYNC_S = 300
HOME = os.path.expanduser("~"); OUT = f"{HOME}/out"; CHUNKS = f"{HOME}/gs/chunks"; Q = f"{HOME}/gs/train/qwen_teacher"
s3 = boto3.client("s3", region_name=REGION); ec2 = boto3.client("ec2", region_name=REGION)
LOCK = threading.Lock()


def log(m):
    print(f"{dt.datetime.now(dt.timezone.utc).strftime('%m-%dT%H:%M:%S')} {m}", flush=True)


def imds(path):
    tok = urllib.request.urlopen(urllib.request.Request("http://<ip>/latest/api/token", method="PUT",
                                                        headers={"X-aws-ec2-metadata-token-ttl-seconds": "300"}), timeout=5).read().decode()
    return urllib.request.urlopen(urllib.request.Request(f"http://<ip>/latest/meta-data/{path}",
                                                         headers={"X-aws-ec2-metadata-token": tok}), timeout=5).read().decode()


IID = imds("instance-id")


# --------------------------------------------------------------------------- s3 helpers
def get_json(key, default=None):
    try:
        return json.loads(s3.get_object(Bucket=BUCKET, Key=key)["Body"].read())
    except ClientError as e:
        if e.response["Error"]["Code"] in ("NoSuchKey", "404"):
            return default
        raise


def put_json(key, obj, if_none_match=False):
    kw = {"IfNoneMatch": "*"} if if_none_match else {}
    try:
        s3.put_object(Bucket=BUCKET, Key=key, Body=json.dumps(obj).encode(), **kw); return True
    except ClientError as e:
        if e.response["Error"]["Code"] in ("PreconditionFailed", "ConditionalRequestConflict"):
            return False
        raise


def exists(key):
    try:
        s3.head_object(Bucket=BUCKET, Key=key); return True
    except ClientError:
        return False


def keys(prefix):
    out, tok = [], None
    while True:
        kw = {"Bucket": BUCKET, "Prefix": prefix, **({"ContinuationToken": tok} if tok else {})}
        r = s3.list_objects_v2(**kw)
        out += [(o["Key"], o["Size"]) for o in r.get("Contents", [])]
        if not r.get("IsTruncated"):
            return out
        tok = r["NextContinuationToken"]


# --------------------------------------------------------------------------- fleet / spend
def fleet():
    r = ec2.describe_instances(Filters=[{"Name": "tag:m1fleet", "Values": ["yes"]}])
    return {i["InstanceId"]: i for x in r["Reservations"] for i in x["Instances"]}


def my_launch():
    lt = fleet()[IID]["LaunchTime"]
    return lt.strftime("%Y%m%dT%H%M%S"), lt


def global_spend(F=None):
    F = F or fleet(); base = (get_json("ledger/base.json") or {}).get("spent_usd", 0.0)
    sess = {k.split("/")[-1][len("session_"):-5]: get_json(k) for k, _ in keys("ledger/session_")}
    now = dt.datetime.now(dt.timezone.utc)
    for iid, i in F.items():
        if i["State"]["Name"] in ("running", "pending", "stopping"):
            key = f"{iid}_{i['LaunchTime'].strftime('%Y%m%dT%H%M%S')}"
            live = (now - i["LaunchTime"]).total_seconds()
            sess[key] = {"elapsed_s": max(live, (sess.get(key) or {}).get("elapsed_s", 0)), "price": PRICE}
    return base + sum(v["elapsed_s"] / 3600 * v.get("price", PRICE) for v in sess.values() if v)


def stop_self(reason):
    log(f"STOP: {reason}")
    put_json(f"progress/{IID}_stop.json", {"reason": reason, "t": time.time()})
    sync_outputs()
    try:
        ec2.stop_instances(InstanceIds=[IID])
    except ClientError as e:
        log(f"stop_instances failed ({e}); shutdown")
        subprocess.run(["sudo", "shutdown", "-h", "now"])
    time.sleep(600)


# --------------------------------------------------------------------------- sync thread
_synced = {}


def sync_outputs():
    with LOCK:
        for f in os.listdir(OUT) if os.path.isdir(OUT) else []:
            p = f"{OUT}/{f}"; st = os.stat(p)
            if _synced.get(f) != (st.st_size, st.st_mtime):
                s3.upload_file(p, BUCKET, f"out/{IID}/{f}"); _synced[f] = (st.st_size, st.st_mtime)
        # elapsed since the instance's LaunchTime (survives reboots, which keep LaunchTime), never decreasing
        el = (dt.datetime.now(dt.timezone.utc) - LAUNCH_DT).total_seconds()
        put_json(f"ledger/session_{IID}_{LAUNCH}.json", {"elapsed_s": el, "price": PRICE, "t": time.time()})


def sync_loop():
    while True:
        try:
            sync_outputs()
            put_json(f"progress/{IID}.json", {"t": time.time(), "shard": CUR.get("shard"), "uptime_s": float(open("/proc/uptime").read().split()[0])})
        except Exception as e:  # noqa
            log(f"sync error {e!r}")
        time.sleep(SYNC_S)


# --------------------------------------------------------------------------- queue
def shards():
    a = get_json("plan/shards.json", []); b = get_json("plan/ja_shards.json", [])
    return a + b


def done(name):
    return exists(f"state/done/{name}.json")


def claim(name):
    return put_json(f"state/claims/{name}.json", {"owner": IID, "t": time.time()}, if_none_match=True)


def owner(name):
    return (get_json(f"state/claims/{name}.json") or {}).get("owner")


def next_shard(F):
    S = shards()
    for c in S:  # my own unfinished claim first (restart / reboot resumes it)
        if owner(c["name"]) == IID and not done(c["name"]) and not exists(f"state/failed/{c['name']}.json"):
            return c
    claimed = {k.split("/")[-1][:-5] for k, _ in keys("state/claims/")}
    for c in S:
        if c["name"] not in claimed and claim(c["name"]):
            return c
    for c in S:  # take over shards claimed by stopped instances
        if c["name"] in claimed and not done(c["name"]) and not exists(f"state/failed/{c['name']}.json"):
            o = owner(c["name"])
            if o and o != IID and F.get(o, {}).get("State", {}).get("Name") in ("stopped", "terminated", None):
                s3.delete_object(Bucket=BUCKET, Key=f"state/claims/{c['name']}.json")
                if claim(c["name"]):
                    log(f"took over {c['name']} from stopped {o}"); return c
    return None


def fetch_partial(name):
    local = f"{OUT}/{name}.jsonl"
    best = max(((k, s) for k, s in keys("out/") if k.endswith(f"/{name}.jsonl")), key=lambda x: x[1], default=None)
    if best and (not os.path.exists(local) or os.path.getsize(local) < best[1]):
        s3.download_file(BUCKET, best[0], local); log(f"resume {name} from s3 {best[0]} ({best[1]} B)")
        k = best[0][: -len(".jsonl")] + ".items.jsonl"
        if exists(k):
            s3.download_file(BUCKET, k, f"{OUT}/{name}.items.jsonl")


def run_shard(c):
    name = c["name"]; os.makedirs(CHUNKS, exist_ok=True)
    s3.download_file(BUCKET, f"plan/chunks/{name}.jsonl", f"{CHUNKS}/{name}.jsonl")
    fetch_partial(name)
    tries = 0
    while True:
        r = subprocess.run(["bash", f"{Q}/job.sh", name, c["kind"], str(c["k"])])
        st = open(f"{OUT}/{name}.status").read().strip() if os.path.exists(f"{OUT}/{name}.status") else "FAIL_nostatus"
        sync_outputs()
        if st == "DONE":
            put_json(f"state/done/{name}.json", {"owner": IID, "t": time.time()}); log(f"done {name}"); return
        if st.startswith("GATE_FAIL"):
            put_json("state/HALT", {"shard": name, "status": st, "owner": IID, "t": time.time()})
            log(f"HALT {name} {st}"); return
        tries += 1; log(f"{name} {st} rc={r.returncode} try {tries}")
        if tries >= 4:
            put_json(f"state/failed/{name}.json", {"owner": IID, "status": st}); return
        time.sleep(30)


# --------------------------------------------------------------------------- phase merges
def merge(prefixes, out_key, marker):
    S = shards()
    names = [c["name"] for c in S if any(c["name"].startswith(p) for p in prefixes)]
    if not names or not all(done(n) for n in names) or not put_json(marker, {"by": IID, "t": time.time()}, if_none_match=True):
        return False
    srcs = {k.split("/")[-1][:-6]: k for k, _ in sorted(keys("out/"), key=lambda x: x[1]) if k.endswith(".jsonl")}
    for pref, key in out_key.items():
        path = f"/tmp/{key.split('/')[-1]}"
        with open(path, "wb") as f:
            for n in names:
                if n.startswith(pref):
                    f.write(s3.get_object(Bucket=BUCKET, Key=srcs[n])["Body"].read())
        s3.upload_file(path, BUCKET, key)
    log(f"PHASE merged {list(out_key.values())}"); return True


def build_ja():
    S = get_json("plan/shards.json", [])
    tr = [c["name"] for c in S if c["name"].startswith("jatr_")]
    if not tr or not all(done(n) for n in tr) or exists("plan/ja_shards.json"):
        return
    if not put_json("state/JA_BUILD", {"by": IID}, if_none_match=True):
        return
    items = []
    allk = dict((k.split("/")[-1], k) for k, _ in sorted(keys("out/"), key=lambda x: x[1]))
    for n in tr:
        k = allk.get(f"{n}.items.jsonl")
        if k:
            items += [json.loads(l) for l in s3.get_object(Bucket=BUCKET, Key=k)["Body"].read().decode().splitlines() if l.strip()]
    ja = []
    for mode, tag, k, size in (("decision", "jadec", 2, 800), ("program", "japrog", 4, 450)):
        rows = [r for r in items if r.get("m1_mode") == mode]
        for i in range(0, len(rows), size):
            name = f"{tag}_{i // size:03d}"
            body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[i:i + size]).encode()
            s3.put_object(Bucket=BUCKET, Key=f"plan/chunks/{name}.jsonl", Body=body)
            ja.append({"name": name, "phase": "ja", "kind": "run", "k": k, "n": len(rows[i:i + size])})
    put_json("plan/ja_shards.json", ja); log(f"ja shards built: {len(ja)} ({len(items)} verified items)")


def phases():
    merge(["pool_", "dset_"], {"pool_": "out/stage1_pool.jsonl", "dset_": "out/stage1_dset.jsonl"}, "state/PHASE_decision_DONE")
    merge(["pset_"], {"pset_": "out/programs_pset.jsonl"}, "state/PHASE_programs_DONE")
    build_ja()
    if exists("plan/ja_shards.json"):
        merge(["jadec_", "japrog_"], {"jadec_": "out/ja_stage1.jsonl", "japrog_": "out/ja_programs.jsonl"}, "state/PHASE_ja_DONE")


# --------------------------------------------------------------------------- main
CUR = {}
LAUNCH = None
LAUNCH_DT = None


def wait_server():
    for _ in range(180):
        try:
            if b"qwen" in urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5).read():
                return True
        except Exception:  # noqa
            pass
        time.sleep(10)
    return False


def main():
    global LAUNCH, LAUNCH_DT
    os.makedirs(OUT, exist_ok=True)
    mark = f"{HOME}/m1/iid"
    if os.path.exists(mark) and open(mark).read().strip() != IID:  # cloned disk: drop the source box's local state
        subprocess.run(f"rm -rf {OUT}/* {CHUNKS}/*", shell=True)
    os.makedirs(os.path.dirname(mark), exist_ok=True); open(mark, "w").write(IID)
    LAUNCH, LAUNCH_DT = my_launch()
    threading.Thread(target=sync_loop, daemon=True).start()
    log(f"worker {IID} launch {LAUNCH}; waiting for vLLM")
    if not wait_server():
        log("vLLM not up after 30 min; exiting (systemd restarts)"); sys.exit(1)
    while True:
        F = fleet()
        if exists("state/HALT"):
            stop_self(f"HALT {get_json('state/HALT')}")
        sp = global_spend(F)
        if sp >= CAP - MARGIN:
            stop_self(f"global spend ${sp:.2f} >= cap ${CAP} - ${MARGIN}")
        if (dt.datetime.now(dt.timezone.utc) - LAUNCH_DT).total_seconds() >= MAXH * 3600:
            stop_self("24 h hard max")
        phases()
        c = next_shard(F)
        if c is None:
            phases()
            if exists("plan/ja_shards.json") or not get_json("plan/shards.json"):
                stop_self("no work left for this box")
            # ja shards not built yet (translate shards running elsewhere): wait for them
            CUR["idle"] = CUR.get("idle", 0) + 1
            if CUR["idle"] > 30:
                stop_self("idle 60 min waiting for ja shards")
            log("no claimable shard; waiting for ja build"); time.sleep(120); continue
        CUR["idle"] = 0
        CUR["shard"] = c["name"]; log(f"shard {c['name']} ({c['kind']} K={c['k']} n={c['n']}); spend ${sp:.2f}")
        run_shard(c); CUR["shard"] = None
        phases()


if __name__ == "__main__":
    main()

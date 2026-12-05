"""M1 fleet coordinator (systemd m1coord.timer, every 5 min, on every box; acts only on the coordinator instance).
When the A2 12xlarge is stopped (vCPU headroom), start stopped m1fleet instances up to 7, never more than the unfinished shards,
and only while global spend < cap - margin. Reassignment of unfinished shards: claims of stopped instances are released here
(any idle worker then claims them and resumes from the largest partial in S3)."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import worker as W  # noqa: E402

COORD = os.environ.get("M1_COORD", "<instance-id>"); BIG = "<instance-id>"; MAXN = 7


def main():
    if W.IID != COORD:
        return
    if W.exists("state/HALT"):
        W.log("coord: HALT present; nothing to do"); return
    F = W.fleet()
    big = W.ec2.describe_instances(InstanceIds=[BIG])["Reservations"][0]["Instances"][0]["State"]["Name"]
    S = W.shards(); claimed = {k.split("/")[-1][:-5] for k, _ in W.keys("state/claims/")}
    done = {k.split("/")[-1][:-5] for k, _ in W.keys("state/done/")}
    failed = {k.split("/")[-1][:-5] for k, _ in W.keys("state/failed/")}
    stale = 0
    for c in S:
        n = c["name"]
        if n in claimed and n not in done and n not in failed:
            o = W.owner(n)
            if o and F.get(o, {}).get("State", {}).get("Name") in ("stopped", "terminated"):
                W.s3.delete_object(Bucket=W.BUCKET, Key=f"state/claims/{n}.json"); stale += 1; claimed.discard(n)
    open_work = sum(1 for c in S if c["name"] not in claimed and c["name"] not in done and c["name"] not in failed)
    running = [i for i, x in F.items() if x["State"]["Name"] in ("running", "pending")]
    target = MAXN if big in ("stopped", "terminated") else 2
    sp = W.global_spend(F)
    W.log(f"coord: A2 {big}; running {len(running)}/{target}; open shards {open_work}; released {stale}; spend ${sp:.2f}")
    if sp >= W.CAP - W.MARGIN - 3 * len(running):
        return
    want = min(target, len(running) + open_work) - len(running)
    for iid, x in F.items():
        if want <= 0:
            break
        if x["State"]["Name"] == "stopped":
            try:
                W.ec2.start_instances(InstanceIds=[iid]); want -= 1; W.log(f"coord: started {iid}")
            except W.ClientError as e:
                W.log(f"coord: start {iid} failed: {e.response['Error']['Code']}")
            time.sleep(5)


if __name__ == "__main__":
    main()

"""PLAN_V5 §2.4 monitor: polls instance every 60 s; exits 0 on SAVED, 2 on crash/abort, 4 on stall (>10 min no new step)."""
import json, subprocess, sys, time, os
D = os.path.dirname(os.path.abspath(__file__)); IP = open(f"{D}/ip").read().strip(); last = (None, time.time()); T0 = time.time()
while True:
    try:
        o = subprocess.run(["ssh", "-n", "-o", "ConnectTimeout=15", f"ubuntu@{IP}",
                            "touch ~/distill_abl_a2.log; echo S=$(grep -c SAVED ~/distill_abl_a2.log); echo B=$(grep -c -E 'ABORT|Traceback|OutOfMemory' ~/distill_abl_a2.log); "
                            "echo A=$(ps aux | grep -c '[d]istill3_abl.py --data'); echo L=$(tail -1 ~/lora-abl-a2.log.jsonl 2>/dev/null)"],
                           capture_output=True, text=True, timeout=60).stdout.splitlines()
        kv = {l[:1]: l[2:] for l in o if len(l) > 1 and l[1] == "="}
        saved, bad, alive = int(kv["S"]), int(kv["B"]), int(kv["A"]); rec = json.loads(kv["L"]) if kv.get("L", "").startswith("{") else {}
    except Exception as e:
        print(time.strftime("%H:%M:%S"), "poll error", e, flush=True)
        if time.time() - last[1] > 600: print("STALL"); sys.exit(4)
        time.sleep(60); continue
    st = rec.get("step"); print(time.strftime("%H:%M:%S"), st, rec.get("s"), rec.get("kl"), rec.get("mass"), "alive", alive, flush=True)
    if saved: print("SAVED"); sys.exit(0)
    if bad or (alive == 0 and time.time() - T0 > 300): print("CRASH_OR_ABORT"); sys.exit(2)  # 5-min grace at start
    if st != last[0]: last = (st, time.time())
    elif time.time() - last[1] > 600: print("STALL"); sys.exit(4)
    time.sleep(60)

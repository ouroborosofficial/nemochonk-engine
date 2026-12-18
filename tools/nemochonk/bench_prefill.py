import os
import subprocess
import sys
import threading

BASALT = r"D:\nemochonk-work\basalt-src\bin\basalt.exe"
MODEL = r"D:\nemochonk-work\packs\nemochonk-q3k2k-q8d.basalt"


def run_test(serial=False, include_1024=True):
    env = os.environ.copy()
    if serial:
        env["BASALT_SERIAL_PREFILL"] = "1"
    else:
        env.pop("BASALT_SERIAL_PREFILL", None)
    p = subprocess.Popen(
        [BASALT, "--model", MODEL, "--serve"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )
    stderr_lines = []
    threading.Thread(target=lambda: [stderr_lines.append(l) for l in p.stderr], daemon=True).start()
    ready = ""
    while True:
        line = p.stdout.readline().strip()
        if not line:
            raise RuntimeError(f"EOF before READY / {stderr_lines[-10:]}")
        if line.startswith("READY"):
            ready = line
            break

    base = [
        29487, 3538, 1032, 3307, 4127, 4568, 2875, 1072,
        1656, 3076, 3158, 1179, 2539, 2407, 29491, 1004,
    ]
    p38 = [1, 3, 29487, 3538, 1032, 3307, 1032, 4127, 4568, 29491, 2875, 1072, 1032, 1077, 1656, 3076,
           3158, 1179, 2539, 1072, 2407, 29491, 4, 1004, 1891, 1032, 7458, 1126, 2001, 2248, 2064, 1125,
           1032, 11902, 29491, 12, 1032, 2407]
    p256 = [1] + (base * 16)[:255]
    p1024 = [1] + (base * 64)[:1023]
    p4096 = [1] + (base * 256)[:4095]

    def run_one(toks, n_gen=32):
        cmd = f"GEN {n_gen} temp=0 " + ",".join(map(str, toks)) + "\n"
        p.stdin.write(cmd)
        p.stdin.flush()
        out_toks = []
        while True:
            line = p.stdout.readline().strip()
            if not line:
                raise RuntimeError(f"EOF from basalt. stderr tail:\n{''.join(stderr_lines[-20:])}")
            if line.startswith("T "):
                out_toks.append(int(line.split()[1]))
            elif line.startswith("DONE "):
                parts = line.split()
                n_out, n_pr, pr_ms, dec_ms = int(parts[1]), int(parts[2]), float(parts[3]), float(parts[4])
                return {
                    "toks": out_toks,
                    "n_pr": n_pr,
                    "pr_ms": pr_ms,
                    "dec_ms": dec_ms,
                    "pr_tps": n_pr / (pr_ms / 1000.0) if pr_ms > 0 else 0.0,
                    "dec_tps": n_out / (dec_ms / 1000.0) if dec_ms > 0 else 0.0,
                }
            elif line.startswith("ERR "):
                raise RuntimeError(line)

    # Warmup
    run_one(p38, n_gen=8)
    tests = [("p38", p38), ("p256", p256)]
    if include_1024:
        tests.append(("p1024", p1024))
    if not serial:
        tests.append(("p4096", p4096))

    res = {}
    for name, toks in tests:
        res[name] = run_one(toks, n_gen=32)

    p.stdin.write("QUIT\n")
    p.stdin.flush()
    p.wait()
    return res


if __name__ == "__main__":
    print("Running serial baseline (p38, p256)...", flush=True)
    r_ser = run_test(serial=True, include_1024=False)
    print("Running batched prefill (p38, p256, p1024, p4096)...", flush=True)
    r_bat = run_test(serial=False, include_1024=True)
    print("\n=== PREFILL A/B RESULTS ===")
    for k, b in r_bat.items():
        if k in r_ser:
            s = r_ser[k]
            match = sum(x == y for x, y in zip(b["toks"], s["toks"]))
            print(
                f"{k:5s} | serial={s['pr_tps']:6.1f} tok/s ({s['pr_ms']:6.0f} ms) -> "
                f"batched={b['pr_tps']:6.1f} tok/s ({b['pr_ms']:6.0f} ms) [{b['pr_tps']/s['pr_tps']:5.2f}x] | "
                f"greedy match={match}/{len(b['toks'])} | ser[:6]={s['toks'][:6]} bat[:6]={b['toks'][:6]}"
            )
        else:
            print(
                f"{k:5s} | batched={b['pr_tps']:6.1f} tok/s ({b['pr_ms']:6.0f} ms) | "
                f"decode={b['dec_tps']:5.1f} tok/s | bat[:6]={b['toks'][:6]}"
            )

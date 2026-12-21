"""Run the project end to end.

    python run_all.py          everything for SOFR (raw files -> results)
    python run_all.py test     bias tests only
"""
import subprocess
import sys
import time


def step(*cmds):
    """Independent commands run side by side; stop at the first failure."""
    t = time.time()
    ps = [(c, subprocess.Popen([sys.executable, *c.split()], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)) for c in cmds]
    for c, p in ps:
        out = p.communicate()[0]
        print(f"\n>>> {c}  [{'ok' if p.returncode == 0 else 'FAILED'}]\n" + "\n".join(out.splitlines()[-6:]), flush=True)
        if p.returncode:
            sys.exit(out[-3000:])
    print(f"    {time.time() - t:.0f}s")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "SRA"
    if mode == "test":
        step("test_bias.py")
    else:
        step("ingest.py SRA", "market.py")
        step("clean.py SRA")
        step("test_bias.py", "old_audit.py")
        step("research.py")
        step("analysis.py")

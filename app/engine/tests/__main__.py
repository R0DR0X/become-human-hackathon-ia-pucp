"""Corre los tests sin pytest (los mismos archivos funcionan con `python -m pytest app/engine/tests`).

  python -m app.engine.tests
"""
import importlib, os, sys, time, traceback, unittest


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    mods = sorted(f[:-3] for f in os.listdir(here) if f.startswith("test_") and f.endswith(".py"))
    n = {"passed": 0, "failed": 0, "skipped": 0}
    t0 = time.time()
    for name in mods:
        mod = importlib.import_module(f"app.engine.tests.{name}")
        for fn in sorted(k for k in dir(mod) if k.startswith("test_") and callable(getattr(mod, k))):
            t1 = time.time()
            try:
                getattr(mod, fn)()
                n["passed"] += 1
                print(f"PASS {name}::{fn} ({time.time() - t1:.1f} s)")
            except unittest.SkipTest as e:
                n["skipped"] += 1
                print(f"SKIP {name}::{fn}: {e}")
            except Exception:
                n["failed"] += 1
                print(f"FAIL {name}::{fn}\n{traceback.format_exc()}")
    print(f"{n['passed']} passed, {n['failed']} failed, {n['skipped']} skipped in {time.time() - t0:.1f} s")
    return 1 if n["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())

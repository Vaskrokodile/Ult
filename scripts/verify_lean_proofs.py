"""Serialized Lean 4 proof & axiom gate for ULT (zero sorry/admit/native_decide/custom axioms)."""
import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
FORMAL_DIR = ROOT / "formal"
LEAN_BIN = pathlib.Path(r"E:\elan\toolchains\leanprover--lean4---v4.34.1\bin")
LOCK_FILE = FORMAL_DIR / ".lean_verify.lock"

FORBIDDEN_TOKENS = [r"\bsorry\b", r"\badmit\b", r"\bnative_decide\b", r"\baxiom\b"]
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def main() -> int:
    # 1. Static source scan across all .lean files
    lean_files = sorted((FORMAL_DIR / "Formal").glob("*.lean"))
    if not lean_files:
        print("FAIL: no Lean files found in formal/Formal/")
        return 1

    bad = []
    for lf in lean_files:
        txt = lf.read_text(encoding="utf-8")
        # Strip line comments and block comments for token check
        clean = re.sub(r"/-.*?-/", "", txt, flags=re.S)
        clean = re.sub(r"--.*", "", clean)
        for pat in FORBIDDEN_TOKENS:
            for m in re.finditer(pat, clean):
                bad.append((lf.name, m.group(0)))
    if bad:
        print(f"FAIL: forbidden tokens found: {bad}")
        return 1

    # 2. Serialized build via lockfile (max 1 lean.exe at a time)
    env = os.environ.copy()
    env["PATH"] = str(LEAN_BIN) + os.pathsep + env.get("PATH", "")

    with open(LOCK_FILE, "w", encoding="utf-8") as lock:
        lock.write(str(os.getpid()))
    try:
        # Build one module at a time so strictly max 1 lean.exe runs concurrently
        targets = [f"Formal.{lf.stem}" for lf in lean_files] + ["Formal"]
        for tgt in targets:
            build = subprocess.run(
                [str(LEAN_BIN / "lake.exe"), "build", tgt],
                cwd=str(FORMAL_DIR),
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
            )
            if build.returncode != 0:
                print(f"FAIL: lake build {tgt} failed")
                print(build.stdout)
                print(build.stderr)
                return 1

        # 3. Verify every theorem's axioms via `lake env lean VerifyAll.lean`
        check = subprocess.run(
            [str(LEAN_BIN / "lake.exe"), "env", "lean", "VerifyAll.lean"],
            cwd=str(FORMAL_DIR),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if check.returncode != 0:
            print("FAIL: VerifyAll.lean failed")
            print(check.stdout)
            print(check.stderr)
            return 1

        lines = [ln.strip() for ln in check.stdout.splitlines() if ln.strip()]
        axiom_bad = []
        n_theorems = 0
        for ln in lines:
            if "depends on axioms:" in ln:
                n_theorems += 1
                m = re.search(r"\[(.*?)\]", ln)
                if m:
                    ax = [a.strip() for a in m.group(1).split(",") if a.strip()]
                    for a in ax:
                        if a not in ALLOWED_AXIOMS:
                            axiom_bad.append((ln, a))
            elif "does not depend on any axioms" in ln:
                n_theorems += 1
        if axiom_bad:
            print("FAIL: disallowed axioms detected:")
            for ln, a in axiom_bad:
                print(f"  {a} in: {ln}")
            return 1

        print(f"PASS: Lean 4.34.1 verified {len(lean_files)} modules, {n_theorems} theorems, 0 sorry, 0 admit, 0 native_decide, 0 custom axioms!")
        return 0
    finally:
        try:
            LOCK_FILE.unlink(missing_ok=True)
        except OSError:
            pass


if __name__ == "__main__":
    sys.exit(main())

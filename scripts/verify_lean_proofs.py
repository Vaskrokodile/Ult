"""Fast, strictly serialized Lean 4.34.1 incremental proof & axiom gate for ULT.

Guarantees:
  - Strictly max 1 `lean.exe` OS process at a time (real atomic O_CREAT|O_EXCL lockfile
    with stale-PID recovery and timeout).
  - Content-addressed incremental `.olean` DAG builds via direct `lean.exe -o`
    (skips Lake startup, unused `.c` codegen, and `.ilean` emission).
  - `-D warningAsError=true -D linter.unusedVariables=true`.
  - Expanded forbidden-token scan across ALL `.lean` files (`Formal/*.lean`, `Formal.lean`,
    `VerifyAll.lean`).
  - Zero-drift auto-discovery ensuring every public theorem is verified by `#print axioms`
    in a single `lean.exe --stdin` pass and appears in `VerifyAll.lean`.
"""
import argparse
import ctypes
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
FORMAL_DIR = ROOT / "formal"
LEAN_BIN = pathlib.Path(r"E:\elan\toolchains\leanprover--lean4---v4.34.1\bin")
LEAN_EXE = LEAN_BIN / "lean.exe"
LOCK_FILE = FORMAL_DIR / ".lean_verify.lock"
BUILD_LIB = FORMAL_DIR / ".lake" / "build" / "lib" / "lean"
MANIFEST_FILE = FORMAL_DIR / ".lake" / "build" / "ult_lean_manifest.json"

FORBIDDEN_TOKENS = [
    r"\bsorry\b",
    r"\badmit\b",
    r"\bnative_decide\b",
    r"\bbv_decide\b",
    r"\baxiom\b",
    r"\bunsafe\b",
    r"\bimplemented_by\b",
    r"\bextern\b",
    r"\bpartial\b",
    r"\bopaque\b",
    r"\bsorryAx\b",
    r"@\[\s*(implemented_by|extern)\b",
]
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        k32 = ctypes.windll.kernel32
        handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong(0)
            if k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return code.value == STILL_ACTIVE
            return True
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


_WIN_MUTEX_HANDLE = None


def acquire_lock(timeout_s: float = 120.0) -> None:
    global _WIN_MUTEX_HANDLE
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.CreateMutexW.restype = ctypes.c_void_p
        k32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
        k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.WaitForSingleObject.restype = ctypes.c_uint32
        handle = k32.CreateMutexW(None, 0, "Local\\UltLeanVerifierMutex")
        if handle:
            wait_ms = int(timeout_s * 1000)
            rc = k32.WaitForSingleObject(handle, wait_ms)
            # WAIT_OBJECT_0 (0) or WAIT_ABANDONED (0x80) both grant ownership safely.
            if rc in (0x00000000, 0x00000080):
                _WIN_MUTEX_HANDLE = handle
                return
            k32.CloseHandle(handle)
            raise TimeoutError(f"Timed out waiting for Windows Lean mutex (rc=0x{rc:x})")
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            fd = os.open(str(LOCK_FILE), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(str(os.getpid()))
            return
        except FileExistsError:
            try:
                raw = LOCK_FILE.read_text(encoding="utf-8").strip()
                owner_pid = int(raw) if raw.isdigit() else -1
                if owner_pid > 0 and not _pid_alive(owner_pid):
                    # Re-check immediately before unlinking to minimize race window on POSIX.
                    if LOCK_FILE.read_text(encoding="utf-8").strip() == raw:
                        LOCK_FILE.unlink(missing_ok=True)
                        continue
            except OSError:
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for Lean lockfile: {LOCK_FILE}")
            time.sleep(0.1)


def release_lock() -> None:
    global _WIN_MUTEX_HANDLE
    if _WIN_MUTEX_HANDLE is not None and os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.ReleaseMutex(_WIN_MUTEX_HANDLE)
        k32.CloseHandle(_WIN_MUTEX_HANDLE)
        _WIN_MUTEX_HANDLE = None
        return
    try:
        LOCK_FILE.unlink(missing_ok=True)
    except OSError:
        pass


def strip_lean_comments(src: str) -> str:
    # Handle nested block comments /- ... -/, line comments --, and string literals "..."
    out = []
    i = 0
    n = len(src)
    depth = 0
    in_str = False
    while i < n:
        if depth == 0 and in_str:
            out.append(src[i])
            if src[i] == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if src[i] == '"':
                in_str = False
            i += 1
            continue
        if depth == 0 and src[i] == '"':
            in_str = True
            out.append(src[i])
            i += 1
            continue
        if depth == 0 and i + 1 < n and src[i] == "-" and src[i + 1] == "-":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if i + 1 < n and src[i] == "/" and src[i + 1] == "-":
            depth += 1
            i += 2
            continue
        if depth > 0 and i + 1 < n and src[i] == "-" and src[i + 1] == "/":
            depth -= 1
            i += 2
            continue
        if depth == 0:
            out.append(src[i])
        i += 1
    return "".join(out)


def parse_imports(clean_src: str) -> list[str]:
    imps = []
    for m in re.finditer(r"^\s*import\s+([A-Za-z0-9_.]+)", clean_src, re.M):
        mod = m.group(1)
        if mod.startswith("Formal.") or mod == "Formal":
            imps.append(mod)
    return imps


def discover_public_theorems(mod_name: str, clean_src: str) -> list[str]:
    ns_stack: list[str] = []
    theorems: list[str] = []
    for line in clean_src.splitlines():
        s = line.strip()
        if not s:
            continue
        m_ns = re.match(r"^namespace\s+([A-Za-z0-9_.]+)", s)
        if m_ns:
            ns_stack.extend(m_ns.group(1).split("."))
            continue
        m_end = re.match(r"^end\s+([A-Za-z0-9_.]+)", s)
        if m_end:
            parts = m_end.group(1).split(".")
            for _ in parts:
                if ns_stack:
                    ns_stack.pop()
            continue
        m_thm = re.match(r"^(?:@\[[^\]]*\]\s*)*(?:theorem|lemma)\s+([A-Za-z0-9_'.]+)", s)
        if m_thm:
            name = m_thm.group(1)
            fqn = ".".join(ns_stack + [name]) if ns_stack else name
            theorems.append(fqn)
    return theorems


def module_paths(mod_name: str) -> tuple[pathlib.Path, pathlib.Path]:
    parts = mod_name.split(".")
    src = FORMAL_DIR.joinpath(*parts).with_suffix(".lean")
    olean = BUILD_LIB.joinpath(*parts).with_suffix(".olean")
    return src, olean


def topo_sort(mods: list[str], deps: dict[str, list[str]]) -> list[str]:
    mod_set = set(mods)
    visited: set[str] = set()
    order: list[str] = []

    def dfs(m: str) -> None:
        if m in visited:
            return
        visited.add(m)
        for d in deps.get(m, []):
            if d in mod_set:
                dfs(d)
        order.append(m)

    for m in sorted(mods):
        dfs(m)
    return order


def get_lean_version(env: dict[str, str]) -> str:
    res = subprocess.run(
        [str(LEAN_EXE), "--version"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return res.stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description="Incremental serialized Lean 4 verifier for ULT")
    parser.add_argument("--rebuild-all", action="store_true", help="Force full clean rebuild of all .olean files")
    args = parser.parse_args()

    t0 = time.monotonic()

    formal_sub = sorted((FORMAL_DIR / "Formal").glob("*.lean"))
    if not formal_sub:
        print("FAIL: no Lean files found in formal/Formal/")
        return 1

    all_lean_files = formal_sub + [FORMAL_DIR / "Formal.lean", FORMAL_DIR / "VerifyAll.lean"]
    all_mods = [f"Formal.{lf.stem}" for lf in formal_sub] + ["Formal"]

    # 1. Expanded static forbidden-token scan across ALL .lean files + import/theorem discovery
    bad: list[tuple[str, str]] = []
    deps: dict[str, list[str]] = {}
    src_bytes_map: dict[str, bytes] = {}
    discovered_theorems: list[str] = []

    for lf in all_lean_files:
        raw_bytes = lf.read_bytes()
        txt = raw_bytes.decode("utf-8")
        clean = strip_lean_comments(txt)
        for pat in FORBIDDEN_TOKENS:
            for m in re.finditer(pat, clean):
                bad.append((lf.name, m.group(0)))
        if lf.name == "Formal.lean":
            deps["Formal"] = parse_imports(clean)
            src_bytes_map["Formal"] = raw_bytes
        elif lf.parent.name == "Formal":
            mname = f"Formal.{lf.stem}"
            deps[mname] = parse_imports(clean)
            src_bytes_map[mname] = raw_bytes
            discovered_theorems.extend(discover_public_theorems(mname, clean))

    if bad:
        print(f"FAIL: forbidden tokens found: {bad}")
        return 1

    # Zero-drift check: every discovered public theorem must appear in VerifyAll.lean
    verify_all_txt = (FORMAL_DIR / "VerifyAll.lean").read_text(encoding="utf-8")
    listed_in_verify = set(
        re.findall(r"^\s*#print\s+axioms\s+([A-Za-z0-9_'.]+)", verify_all_txt, re.M)
    )
    missing = [t for t in discovered_theorems if t not in listed_in_verify]
    if missing:
        print(f"FAIL: VerifyAll.lean is missing {len(missing)} public theorem(s): {missing}")
        return 1

    extra = sorted(listed_in_verify - set(discovered_theorems))
    if extra:
        print(f"FAIL: VerifyAll.lean lists {len(extra)} unknown/stale theorem(s): {extra}")
        return 1

    # 2. Strictly serialized OS-locked build via direct lean.exe -o DAG
    env = os.environ.copy()
    env["PATH"] = str(LEAN_BIN) + os.pathsep + env.get("PATH", "")
    env["LEAN_PATH"] = str(BUILD_LIB)

    BUILD_LIB.mkdir(parents=True, exist_ok=True)
    (BUILD_LIB / "Formal").mkdir(parents=True, exist_ok=True)

    acquire_lock(timeout_s=120.0)
    try:
        lean_ver = get_lean_version(env)
        manifest: dict[str, str] = {}
        if not args.rebuild_all and MANIFEST_FILE.exists():
            try:
                loaded = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
                if loaded.get("lean_version") == lean_ver:
                    manifest = loaded.get("hashes", {})
            except (OSError, json.JSONDecodeError):
                manifest = {}

        order = topo_sort(all_mods, deps)
        new_hashes: dict[str, str] = {}
        built_count = 0
        skipped_count = 0

        for mod in order:
            src_path, olean_path = module_paths(mod)
            h = hashlib.sha256()
            h.update(lean_ver.encode("utf-8"))
            h.update(b"\0")
            h.update(src_bytes_map[mod])
            for d in sorted(deps.get(mod, [])):
                h.update(b"\0")
                h.update(d.encode("utf-8"))
                h.update(b"=")
                h.update(new_hashes.get(d, "").encode("utf-8"))
            key = h.hexdigest()
            new_hashes[mod] = key

            if not args.rebuild_all and manifest.get(mod) == key and olean_path.exists():
                skipped_count += 1
                continue

            olean_path.parent.mkdir(parents=True, exist_ok=True)
            cmd = [
                str(LEAN_EXE),
                "-R", str(FORMAL_DIR),
                "-o", str(olean_path),
                "-D", "warningAsError=true",
                "-D", "linter.unusedVariables=true",
                str(src_path),
            ]
            t_mod = time.monotonic()
            build = subprocess.run(
                cmd,
                cwd=str(FORMAL_DIR),
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
            )
            dt_mod = time.monotonic() - t_mod
            if build.returncode != 0:
                print(f"FAIL: lean.exe build {mod} failed ({dt_mod:.2f}s)")
                if build.stdout:
                    print(build.stdout)
                if build.stderr:
                    print(build.stderr)
                return 1
            built_count += 1
            print(f"  [built] {mod} ({dt_mod:.2f}s)")

        MANIFEST_FILE.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST_FILE.write_text(
            json.dumps({"lean_version": lean_ver, "hashes": new_hashes}, indent=2),
            encoding="utf-8",
        )

        # 3. Single lean.exe --stdin axiom audit over ALL discovered public theorems
        stdin_prog = "import Formal\n" + "\n".join(
            f"#print axioms {fqn}" for fqn in discovered_theorems
        ) + "\n"
        t_ax = time.monotonic()
        check = subprocess.run(
            [str(LEAN_EXE), "--stdin"],
            input=stdin_prog,
            cwd=str(FORMAL_DIR),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        dt_ax = time.monotonic() - t_ax
        if check.returncode != 0:
            print(f"FAIL: axiom audit failed ({dt_ax:.2f}s)")
            if check.stdout:
                print(check.stdout)
            if check.stderr:
                print(check.stderr)
            return 1

        flat_out = re.sub(r"\s+", " ", check.stdout)
        axiom_bad: list[tuple[str, str]] = []
        reported_names: set[str] = set()
        for m_dep in re.finditer(r"'([^']+)' depends on axioms: \[(.*?)\]", flat_out):
            reported_names.add(m_dep.group(1))
            ax = [a.strip() for a in m_dep.group(2).split(",") if a.strip()]
            for a in ax:
                if a not in ALLOWED_AXIOMS:
                    axiom_bad.append((m_dep.group(0), a))
        for m_non in re.finditer(r"'([^']+)' does not depend on any axioms", flat_out):
            reported_names.add(m_non.group(1))

        if axiom_bad:
            print("FAIL: disallowed axioms detected:")
            for ln, a in axiom_bad:
                print(f"  {a} in: {ln}")
            return 1

        expected_names = set(discovered_theorems)
        if reported_names != expected_names:
            missing = sorted(expected_names - reported_names)
            extra = sorted(reported_names - expected_names)
            print(f"FAIL: axiom report name mismatch (missing={missing}, extra={extra})")
            return 1
        n_checked = len(reported_names)

        total_s = time.monotonic() - t0
        print(
            f"PASS: Lean 4.34.1 verified {len(formal_sub)} modules "
            f"({built_count} built, {skipped_count} cached), {n_checked} theorems, "
            f"0 sorry/admit/native_decide/bv_decide/axiom/unsafe/extern/partial/opaque, "
            f"0 warnings, 0 custom axioms in {total_s:.2f}s (axiom check {dt_ax:.2f}s)!"
        )
        return 0
    finally:
        release_lock()


if __name__ == "__main__":
    sys.exit(main())

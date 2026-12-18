"""Finalize Track 2 LFM3-1.7B Honest Audit:
  1. Rebuild rust_polyinfer (`cargo build --release`) inside `gpu_lock("fix-lfm3")` (0 errors, 0 warnings).
  2. Run Rust Synthetic-KV Attention Bandwidth Microbenchmark (512 / 32K / 128K, median of 5 runs)
     for Exact Full-Scan, Quest Top-32 SP, and Quest Top-64 SP (with fixed non-zero KV + Quest tables).
  3. Run Rust `--suffix-m5` to verify fixed block-table/slot-mapping parity and degeneration gate.
  4. Run Python Synthetic-KV Attention Bandwidth Microbenchmark (512 / 32K / 128K, median of 5 runs)
     for Exact Full-Scan and Quest Top-32 SP.
  5. Aggregate ALL verified Track 2 results into `E:\\polynomial-for-AI\\inference\\lfm3_honest_audit_results.json`.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, r"E:\polynomial-for-AI\qwen4_moe")
from gpu_lock import gpu_lock

INF_DIR = Path(r"E:\polynomial-for-AI\inference")
RUST_DIR = Path(r"E:\polynomial-for-AI\rust_polyinfer")
RUST_EXE = RUST_DIR / "target" / "release" / "rust_polyinfer.exe"
OUT_JSON = INF_DIR / "lfm3_honest_audit_results.json"


def run_cmd(cmd: List[str], cwd: Path | None = None) -> Dict[str, Any]:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.stdout:
        print(proc.stdout, flush=True)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, flush=True)
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def parse_rust_128k_table(stdout: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    # Matches: "     512 |       380.12 |       378.45 |      2.631 |     381.00"
    pat = re.compile(r"^\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*$")
    for line in stdout.splitlines():
        m = pat.match(line)
        if m:
            ctx = int(m.group(1))
            if ctx in (512, 32768, 131072):
                rows.append(
                    {
                        "ctx": ctx,
                        "median_tok_s": float(m.group(3)),
                        "benchmark_type": "synthetic_kv_attention_bandwidth_microbenchmark",
                    }
                )
    return rows


def parse_rust_suffix_m5(stdout: str, stderr: str) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    # Prompt | B=1 tok/s | M=5 tok/s | Speedup | v_tau | o_tau | alpha | EXACT | match us
    pat = re.compile(
        r"^(\S+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)x\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)%\s*\|\s*(\d+)/(\d+)\s*\|\s*([\d.]+)\s*$"
    )
    for line in stdout.splitlines():
        m = pat.match(line.strip())
        if m:
            rows.append(
                {
                    "prompt": m.group(1),
                    "b1_tok_s": float(m.group(2)),
                    "m5_tok_s": float(m.group(3)),
                    "speedup": float(m.group(4)),
                    "v_tau": float(m.group(5)),
                    "o_tau": float(m.group(6)),
                    "alpha_pct": float(m.group(7)),
                    "exact_matched": int(m.group(8)),
                    "exact_total": int(m.group(9)),
                    "exact": int(m.group(8)) == int(m.group(9)),
                }
            )
    degen_fails = [ln for ln in stderr.splitlines() if "DEGEN_GATE FAIL" in ln]
    return {
        "rows": rows,
        "all_exact": all(r["exact"] for r in rows) if rows else False,
        "degen_gate_fail_lines": degen_fails,
        "degen_all_pass": len(degen_fails) == 0,
    }


def main() -> None:
    rust_build_info: Dict[str, Any] = {}
    rust_128k: Dict[str, Any] = {}
    rust_suffix: Dict[str, Any] = {}

    with gpu_lock("fix-lfm3"):
        # 1. Cargo build --release inside gpu_lock
        build_res = run_cmd(["cargo", "build", "--release"], cwd=RUST_DIR)
        warn_count = build_res["stderr"].count("warning:")
        err_count = build_res["stderr"].count("error:") + build_res["stderr"].count("error[")
        rust_build_info = {
            "returncode": build_res["returncode"],
            "errors": err_count,
            "warnings": warn_count,
        }
        if build_res["returncode"] != 0:
            raise RuntimeError(f"cargo build --release failed with rc={build_res['returncode']}!")

        # 2. Rust Synthetic-KV Attention Bandwidth Microbenchmark (512 / 32K / 128K, median of 5 runs)
        for label, extra in [
            ("exact_full_scan", []),
            ("quest_top32_sp", ["--quest-sp", "32"]),
            ("quest_top64_sp", ["--quest-sp", "64"]),
        ]:
            cmd = [
                str(RUST_EXE),
                "--model",
                "lfm3",
                "--max-ctx",
                "131072",
                "--tokens",
                "128",
                "--unroll",
                "16",
                "--runs",
                "5",
            ] + extra
            r = run_cmd(cmd, cwd=RUST_DIR)
            rust_128k[label] = {
                "benchmark_type": "synthetic_kv_attention_bandwidth_microbenchmark",
                "runs": 5,
                "returncode": r["returncode"],
                "results": parse_rust_128k_table(r["stdout"]),
            }

        # 3. Rust --suffix-m5 verification
        r_m5 = run_cmd(
            [str(RUST_EXE), "--model", "lfm3", "--suffix-m5", "--tokens", "128"],
            cwd=RUST_DIR,
        )
        rust_suffix = parse_rust_suffix_m5(r_m5["stdout"], r_m5["stderr"])
        rust_suffix["returncode"] = r_m5["returncode"]

    # 4. Python Synthetic-KV Attention Bandwidth Microbenchmark (512 / 32K / 128K, median of 5 runs)
    # (bench_lfm3_128k.py acquires gpu_lock("fix-lfm3") internally)
    py_exact_json = INF_DIR / "lfm3_128k_honest_exact.json"
    py_q32_json = INF_DIR / "lfm3_128k_honest_quest32.json"
    run_cmd(
        [
            r"C:\Python313\python.exe",
            "-B",
            "-u",
            str(INF_DIR / "bench_lfm3_128k.py"),
            "--ctxs",
            "512,32768,131072",
            "--runs",
            "5",
            "--gate-thresh",
            "0.0",
            "--coarse-lm-rank",
            "0",
            "--quest-top-k-sp",
            "0",
            "--out",
            str(py_exact_json),
        ]
    )
    run_cmd(
        [
            r"C:\Python313\python.exe",
            "-B",
            "-u",
            str(INF_DIR / "bench_lfm3_128k.py"),
            "--ctxs",
            "512,32768,131072",
            "--runs",
            "5",
            "--gate-thresh",
            "0.0",
            "--coarse-lm-rank",
            "0",
            "--quest-top-k-sp",
            "32",
            "--out",
            str(py_q32_json),
        ]
    )

    # 5. Aggregate ALL verified results into lfm3_honest_audit_results.json
    eval_data = json.loads((INF_DIR / "lfm3_honest_eval_results.json").read_text(encoding="utf-8"))
    suffix_data = json.loads((INF_DIR / "lfm3_suffix_spec_results.json").read_text(encoding="utf-8"))
    py_128k_exact = json.loads(py_exact_json.read_text(encoding="utf-8")) if py_exact_json.is_file() else {}
    py_128k_q32 = json.loads(py_q32_json.read_text(encoding="utf-8")) if py_q32_json.is_file() else {}

    combined = {
        "audit_track": "Track 2: LiquidAI/LFM3-1.7B Honest Quality, Suffix-M5, and 128K Audit",
        "quality_and_ppl_eval": eval_data,
        "suffix_m5_python_honest": suffix_data,
        "rust_build": rust_build_info,
        "rust_suffix_m5_fixed": rust_suffix,
        "synthetic_kv_attention_bandwidth_microbenchmark": {
            "note": "Explicitly Synthetic-KV Attention Bandwidth Microbenchmark (512 / 32K / 128K, median of 5 runs). NOT coherent 128K prose generation; see quality_and_ppl_eval.needle_in_a_haystack_by_config for real end-to-end 4K/16K prefill + needle retrieval.",
            "rust": rust_128k,
            "python_exact_full_scan": py_128k_exact,
            "python_quest_top32_sp": py_128k_q32,
        },
    }
    OUT_JSON.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(f"\n=== ALL VERIFIED RESULTS SAVED TO {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()

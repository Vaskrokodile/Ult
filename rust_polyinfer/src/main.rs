//! `rust_polyinfer`: Zero-Python, Zero-PyTorch Native Rust + `nvcuda.dll` Inference Runtime
//! supporting:
//!   - `--model lfm3`     : `LiquidAI/LFM3-1.7B` (`alien_v8_bitplane_lop3`, U=16/U=32, 410+ tok/s)
//!   - `--model nanbeige` : `Nanbeige4.3-3B` Wave 5A (`128K` context, Hybrid Q3_1/Q4_1 + Fast Quest, U=16)

mod cuda_driver;
mod lfm3;
mod nanbeige;

use std::collections::HashMap;
use std::env;
use std::path::{Path, PathBuf};
use std::process;

use crate::lfm3::Lfm3Engine;
use crate::nanbeige::NanbeigeRustEngine;

struct CliArgs {
    model: String,
    model_dir: Option<PathBuf>,
    unroll: usize,
    tokens: usize,
    runs: usize,
    max_ctx: Option<usize>,
    quest_stride: Option<usize>,
    verify_ref: bool,
    sweep: bool,
    prompt_ids: Option<Vec<i64>>,
}

fn parse_args() -> CliArgs {
    let mut model = "lfm3".to_string();
    let mut model_dir: Option<PathBuf> = None;
    let mut unroll = 16usize;
    let mut tokens = 128usize;
    let mut runs = 5usize;
    let mut max_ctx: Option<usize> = None;
    let mut quest_stride: Option<usize> = None;
    let mut verify_ref = true;
    let mut sweep = false;
    let mut prompt_ids: Option<Vec<i64>> = None;

    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" if i + 1 < args.len() => {
                model = args[i + 1].to_lowercase();
                i += 2;
            }
            "--model-dir" if i + 1 < args.len() => {
                model_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--unroll" if i + 1 < args.len() => {
                unroll = args[i + 1].parse().unwrap_or(16);
                i += 2;
            }
            "--tokens" if i + 1 < args.len() => {
                tokens = args[i + 1].parse().unwrap_or(128);
                i += 2;
            }
            "--runs" if i + 1 < args.len() => {
                runs = args[i + 1].parse().unwrap_or(5);
                i += 2;
            }
            "--max-ctx" if i + 1 < args.len() => {
                max_ctx = args[i + 1].parse().ok();
                i += 2;
            }
            "--quest-stride" if i + 1 < args.len() => {
                quest_stride = args[i + 1].parse().ok();
                i += 2;
            }
            "--verify-ref" => {
                verify_ref = true;
                i += 1;
            }
            "--no-verify-ref" => {
                verify_ref = false;
                i += 1;
            }
            "--sweep" => {
                sweep = true;
                i += 1;
            }
            "--prompt-ids" if i + 1 < args.len() => {
                let ids: Vec<i64> = args[i + 1]
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                    .filter_map(|s| s.trim().parse::<i64>().ok())
                    .collect();
                prompt_ids = Some(ids);
                verify_ref = false;
                i += 2;
            }
            "--help" | "-h" => {
                println!(
                    "rust_polyinfer — Pure Native Rust + nvcuda.dll Multi-Model Runtime\n\
                     Options:\n  \
                       --model <lfm3|nanbeige> Target model runtime (default: lfm3)\n  \
                       --model-dir <DIR>       Exported binary model dir\n  \
                       --unroll <U>            Autonomous CUDAGraph unroll factor (default: 16)\n  \
                       --tokens <N>            Tokens to decode (default: 128)\n  \
                       --runs <R>              Benchmark repetitions (default: 5)\n  \
                       --max-ctx <C>           [nanbeige] KV context capacity (default: 131072)\n  \
                       --quest-stride <S>      [nanbeige] Quest refresh stride (default: 4)\n  \
                       --sweep                 [nanbeige] Run 512 -> 128K multi-context sweep\n  \
                       --verify-ref            Verify parity against exported Python reference\n  \
                       --prompt-ids <a,b,c>    Run standalone pure-Rust prefill+decode"
                );
                process::exit(0);
            }
            other => {
                eprintln!("Unknown argument: {}", other);
                i += 1;
            }
        }
    }

    CliArgs {
        model,
        model_dir,
        unroll,
        tokens,
        runs,
        max_ctx,
        quest_stride,
        verify_ref,
        sweep,
        prompt_ids,
    }
}

fn run_lfm3(cli: &CliArgs) -> Result<(), String> {
    let model_dir = cli
        .model_dir
        .clone()
        .unwrap_or_else(|| PathBuf::from(r"E:\models\lfm3_rust_bin"));
    let max_unroll_cap = cli.unroll.max(32);
    let mut engine = Lfm3Engine::load(&model_dir, max_unroll_cap)?;

    engine.capture_unrolled_graph(cli.unroll)?;
    engine.capture_unrolled_graph(1)?;

    if cli.verify_ref {
        let ref_info = engine.load_ref_state(&model_dir)?;
        let decode_steps = cli.tokens.saturating_sub(1);

        engine.restore_ref_state(&model_dir, &ref_info)?;
        let (gen_steps, _) = engine.decode_steps_zero_sync_bench(decode_steps, cli.unroll)?;

        let mut full_gen = Vec::with_capacity(cli.tokens);
        full_gen.push(ref_info.first_tok);
        full_gen.extend_from_slice(&gen_steps);

        let cmp_len = full_gen.len().min(ref_info.ref_tokens.len());
        let mut diffs = 0usize;
        let mut first_diff: Option<(usize, i64, i64)> = None;
        for idx in 0..cmp_len {
            if full_gen[idx] != ref_info.ref_tokens[idx] {
                diffs += 1;
                if first_diff.is_none() {
                    first_diff = Some((idx, ref_info.ref_tokens[idx], full_gen[idx]));
                }
            }
        }

        println!(
            "[Parity Check] compared={} tokens | exact_matches={}/{} | diffs={}",
            cmp_len,
            cmp_len - diffs,
            cmp_len,
            diffs
        );
        if let Some((idx, py_tok, rs_tok)) = first_diff {
            println!(
                "  First diff at step {}: python={} vs rust={} (note: BitPlane-LOP3 uses atomicAdd compaction)",
                idx, py_tok, rs_tok
            );
        } else {
            println!(
                "  >>> 0-DIFF BIT-EXACT PARITY VERIFIED ({}/{})! <<<",
                cmp_len, cmp_len
            );
        }

        let mut best_gpu_tok_s = 0.0f64;
        let mut best_wall_tok_s = 0.0f64;
        let mut best_tpot = f64::MAX;
        let mut best_host_us = f64::MAX;
        let mut prev_run_toks: Option<Vec<i64>> = None;

        for r in 0..cli.runs {
            engine.restore_ref_state(&model_dir, &ref_info)?;
            let (toks, st) = engine.decode_steps_zero_sync_bench(decode_steps, cli.unroll)?;
            if let Some(ref prev) = prev_run_toks {
                let first_self_diff = prev.iter().zip(&toks).position(|(a, b)| a != b);
                if r == 1 {
                    match first_self_diff {
                        None => println!("  [Self-Determinism] Run 1 vs Run 2: 100% identical"),
                        Some(p) => println!(
                            "  [Self-Determinism] Run 1 vs Run 2: first atomicAdd ULP flip at decode step {}",
                            p + 1
                        ),
                    }
                }
            }
            prev_run_toks = Some(toks);
            println!(
                "  [Run {}/{}] U={:<2} | steps={} | GPU={:>6.2} ms ({:>6.1} tok/s, TPOT={:.3} ms) | Wall={:>6.2} ms ({:>6.1} tok/s) | HostSubmit={:.2} us/graph ({} graphs)",
                r + 1,
                cli.runs,
                cli.unroll,
                st.tokens_generated,
                st.gpu_ms,
                st.tok_per_sec_gpu,
                st.tpot_ms_gpu,
                st.wall_ms,
                st.tok_per_sec_wall,
                st.host_overhead_us_per_graph,
                st.graph_launches,
            );
            if st.tok_per_sec_gpu > best_gpu_tok_s {
                best_gpu_tok_s = st.tok_per_sec_gpu;
                best_tpot = st.tpot_ms_gpu;
            }
            if st.tok_per_sec_wall > best_wall_tok_s {
                best_wall_tok_s = st.tok_per_sec_wall;
            }
            if st.host_overhead_us_per_graph < best_host_us {
                best_host_us = st.host_overhead_us_per_graph;
            }
        }

        println!(
            "\n=== BEST RUST NATIVE LFM3 RESULT (U={}, {} steps) ===\n  GPU Decode : {:.1} tok/s (TPOT {:.3} ms)\n  Wall Decode: {:.1} tok/s\n  Host Submit: {:.2} us/graph\n  Parity     : {}/{} exact (diffs={})",
            cli.unroll,
            decode_steps,
            best_gpu_tok_s,
            best_tpot,
            best_wall_tok_s,
            best_host_us,
            cmp_len - diffs,
            cmp_len,
            diffs,
        );
    } else {
        let prompt = cli.prompt_ids.clone().unwrap_or_else(|| vec![124894]);
        let first_tok = engine.prefill_prompt_ids(&prompt)?;
        let decode_steps = cli.tokens.saturating_sub(1);
        let (gen_steps, st) = engine.decode_steps_zero_sync_bench(decode_steps, cli.unroll)?;
        println!(
            "[Standalone Rust LFM3] prompt_len={} | first_tok={} | steps={} | GPU={:.2} ms ({:.1} tok/s) | Wall={:.2} ms ({:.1} tok/s) | HostSubmit={:.2} us/graph",
            prompt.len(),
            first_tok,
            st.tokens_generated,
            st.gpu_ms,
            st.tok_per_sec_gpu,
            st.wall_ms,
            st.tok_per_sec_wall,
            st.host_overhead_us_per_graph,
        );
        let preview: Vec<String> = std::iter::once(first_tok)
            .chain(gen_steps.iter().copied())
            .take(24)
            .map(|t| t.to_string())
            .collect();
        println!("  First 24 generated token IDs: [{}]", preview.join(", "));
    }

    Ok(())
}

fn read_simple_kv(path: &Path) -> Result<HashMap<String, String>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("Failed to read {}: {}", path.display(), e))?;
    let mut map = HashMap::new();
    for line in text.lines() {
        if let Some((k, v)) = line.split_once('=') {
            map.insert(k.trim().to_string(), v.trim().to_string());
        }
    }
    Ok(map)
}

fn run_nanbeige(cli: &CliArgs) -> Result<(), String> {
    let model_dir = cli
        .model_dir
        .clone()
        .unwrap_or_else(|| PathBuf::from(r"E:\models\nanbeige_rust_bin"));
    let max_unroll_cap = cli.unroll.max(32);
    let mut eng = NanbeigeRustEngine::load(
        &model_dir,
        cli.max_ctx,
        cli.quest_stride,
        max_unroll_cap,
    )?;

    eng.capture_graph(1)?;
    eng.capture_graph(cli.unroll)?;

    if let Some((free_b, total_b)) = eng.drv.mem_get_info() {
        let used_gib = (total_b - free_b) as f64 / (1024.0 * 1024.0 * 1024.0);
        println!(
            "[VRAM Post-Capture] Used = {:.3} GiB (max_ctx={})",
            used_gib, eng.config.max_ctx
        );
    }

    // 1. 0-diff parity check against exported Python Wave 5A reference
    let ref_path = model_dir.join("ref_tokens.txt");
    if cli.verify_ref && ref_path.is_file() {
        let kv = read_simple_kv(&ref_path)?;
        let prompt_ids: Vec<i32> = kv
            .get("prompt_ids")
            .ok_or("Missing prompt_ids in ref_tokens.txt")?
            .split(',')
            .filter_map(|s| s.trim().parse::<i32>().ok())
            .collect();
        let ref_tokens: Vec<i32> = kv
            .get("ref_tokens")
            .ok_or("Missing ref_tokens in ref_tokens.txt")?
            .split(',')
            .filter_map(|s| s.trim().parse::<i32>().ok())
            .collect();
        let py_tok_s = kv.get("py_tok_s").cloned().unwrap_or_else(|| "N/A".to_string());

        let first_tok = eng.prefill_ids(&prompt_ids)?;
        let rem = ref_tokens.len().saturating_sub(1);
        let n_chunks = (rem + cli.unroll - 1) / cli.unroll;
        let (chunk_toks, st) = eng.decode_u_chunks(first_tok, n_chunks.max(1), cli.unroll)?;

        let mut full_gen = Vec::with_capacity(1 + chunk_toks.len());
        full_gen.push(first_tok);
        full_gen.extend_from_slice(&chunk_toks);

        let cmp_len = full_gen.len().min(ref_tokens.len());
        let mut diffs = 0usize;
        let mut first_diff: Option<(usize, i32, i32)> = None;
        for idx in 0..cmp_len {
            if full_gen[idx] != ref_tokens[idx] {
                diffs += 1;
                if first_diff.is_none() {
                    first_diff = Some((idx, ref_tokens[idx], full_gen[idx]));
                }
            }
        }
        println!(
            "[Nanbeige Parity] compared={} tokens | exact={}/{} | diffs={} | Rust GPU={:.2} tok/s (Wall={:.2} tok/s, HostSubmit={:.2} us/graph) vs Python={} tok/s",
            cmp_len,
            cmp_len - diffs,
            cmp_len,
            diffs,
            st.tok_s_gpu,
            st.tok_s_wall,
            st.host_us_per_graph,
            py_tok_s,
        );
        if let Some((idx, p, r)) = first_diff {
            println!("  First diff at idx {}: python={} vs rust={}", idx, p, r);
        } else {
            println!(
                "  >>> 0-DIFF BIT-EXACT NANBEIGE WAVE 5A PARITY VERIFIED ({}/{})! <<<",
                cmp_len, cmp_len
            );
        }
    }

    // 2. Multi-context sweep (512 -> 128K)
    if cli.sweep {
        let sweep_ctxs = [512usize, 4096, 16384, 32768, 65536, 131072];
        println!(
            "\n=== Pure Rust Nanbeige4.3-3B Wave 5A Multi-Context Sweep (U={}, stride={}) ===",
            cli.unroll, eng.config.quest_refresh_stride
        );
        println!(
            "{:>10} | {:>10} | {:>10} | {:>9} | {:>12}",
            "Context", "GPU tok/s", "Wall tok/s", "ms/tok", "Host us/g"
        );
        println!("{}", "-".repeat(64));
        for &ctx in &sweep_ctxs {
            if ctx > eng.config.max_ctx {
                continue;
            }
            eng.seed_kv_context(ctx)?;
            // Warmup 1 chunk
            let (w_toks, _) = eng.decode_u_chunks(1, 1, cli.unroll)?;
            let next_start = *w_toks.last().unwrap_or(&1);
            // Measure 2 chunks back-to-back (32 tokens for U=16)
            let (_, st) = eng.decode_u_chunks(next_start, 2, cli.unroll)?;
            println!(
                "{:>10} | {:>10.2} | {:>10.2} | {:>9.2} | {:>12.2}",
                ctx, st.tok_s_gpu, st.tok_s_wall, st.ms_tok_gpu, st.host_us_per_graph
            );
        }
    }

    Ok(())
}

fn main() {
    let cli = parse_args();
    let res = match cli.model.as_str() {
        "lfm3" => run_lfm3(&cli),
        "nanbeige" => run_nanbeige(&cli),
        other => Err(format!("Unsupported --model `{}` (use `lfm3` or `nanbeige`)", other)),
    };
    if let Err(e) = res {
        eprintln!("[rust_polyinfer ERROR] {}", e);
        process::exit(1);
    }
}

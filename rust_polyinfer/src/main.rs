//! `rust_polyinfer`: Zero-Python, Zero-PyTorch Native Rust + `nvcuda.dll` Inference Runtime
//! supporting:
//!   - `--model lfm3`     : `LiquidAI/LFM3-1.7B` (`alien_v8_bitplane_lop3`, U=16/U=32, 410+ tok/s)
//!   - `--model nanbeige` : `Nanbeige4.3-3B` Wave 5A (`128K` context, Hybrid Q3_1/Q4_1 + Fast Quest, U=16)

mod cuda_driver;
mod lfm3;
mod nanbeige;
mod nanbeige_dflash2;
mod qwen4;
mod qwen4_bpe;
mod ult_aot;

use std::collections::HashMap;
use std::env;
use std::path::{Path, PathBuf};
use std::process;

use crate::lfm3::Lfm3Engine;
use crate::nanbeige::NanbeigeRustEngine;
use crate::nanbeige_dflash2::NanbeigeDFlash2RustEngine;
use crate::qwen4::Qwen4RustEngine;

struct CliArgs {
    model: String,
    model_dir: Option<PathBuf>,
    unroll: usize,
    tokens: usize,
    runs: usize,
    max_ctx: Option<usize>,
    max_draft_ctx: Option<usize>,
    quest_stride: Option<usize>,
    quest_sp: usize,
    vram_budget_gb: f64,
    cold_prune_tau: Option<f32>,
    top6_mass: f32,
    min_k: i32,
    u4: bool,
    hybrid_suffix: bool,
    c2f: bool,
    w2_cold: bool,
    w2_bin: Option<PathBuf>,
    mtp: bool,
    bp_1pass: bool,
    ampere_conv: bool,
    v9_conv_sparse: bool,
    w3_conv: bool,
    suffix_m5: bool,
    suffix_m8: bool,
    superfuse: bool,
    no_shortlist: bool,
    debug_sync: bool,
    verify_ref: bool,
    sweep: bool,
    prompt_ids: Option<Vec<i64>>,
    tokens_files: Vec<PathBuf>,
    bench_bpe: Option<PathBuf>,
}

fn parse_args() -> CliArgs {
    let mut model = "lfm3".to_string();
    let mut model_dir: Option<PathBuf> = None;
    let mut unroll = 16usize;
    let mut tokens = 128usize;
    let mut runs = 5usize;
    let mut max_ctx: Option<usize> = None;
    let mut max_draft_ctx: Option<usize> = None;
    let mut quest_stride: Option<usize> = None;
    let mut quest_sp: usize = 0;
    let mut vram_budget_gb: f64 = 7.50;
    let mut cold_prune_tau: Option<f32> = None;
    let mut top6_mass: f32 = 0.0;
    let mut min_k: i32 = 6;
    let mut u4 = false;
    let mut hybrid_suffix = false;
    let mut c2f = false;
    let mut w2_cold = false;
    let mut w2_bin: Option<PathBuf> = None;
    let mut mtp = false;
    let mut bp_1pass = false;
    let mut ampere_conv = false;
    let mut v9_conv_sparse = false;
    let mut w3_conv = false;
    let mut suffix_m5 = false;
    let mut suffix_m8 = false;
    let mut superfuse = false;
    let mut no_shortlist = false;
    let mut debug_sync = false;
    let mut verify_ref = true;
    let mut sweep = false;
    let mut prompt_ids: Option<Vec<i64>> = None;
    let mut tokens_files: Vec<PathBuf> = Vec::new();
    let mut bench_bpe: Option<PathBuf> = None;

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
            "--max-draft-ctx" if i + 1 < args.len() => {
                max_draft_ctx = args[i + 1].parse().ok();
                i += 2;
            }
            "--quest-stride" if i + 1 < args.len() => {
                quest_stride = args[i + 1].parse().ok();
                i += 2;
            }
            "--quest-sp" if i + 1 < args.len() => {
                quest_sp = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--vram-budget-gb" if i + 1 < args.len() => {
                vram_budget_gb = args[i + 1].parse().unwrap_or(7.50);
                i += 2;
            }
            "--cold-prune-tau" if i + 1 < args.len() => {
                cold_prune_tau = args[i + 1].parse().ok();
                i += 2;
            }
            "--top6-mass" if i + 1 < args.len() => {
                top6_mass = args[i + 1].parse().unwrap_or(0.0);
                i += 2;
            }
            "--min-k" if i + 1 < args.len() => {
                min_k = args[i + 1].parse().unwrap_or(6);
                i += 2;
            }
            "--u4" => {
                u4 = true;
                i += 1;
            }
            "--hybrid-suffix" => {
                hybrid_suffix = true;
                i += 1;
            }
            "--c2f" => {
                c2f = true;
                i += 1;
            }
            "--w2-cold" => {
                w2_cold = true;
                i += 1;
            }
            "--w2-bin" if i + 1 < args.len() => {
                w2_bin = Some(PathBuf::from(&args[i + 1]));
                w2_cold = true;
                i += 2;
            }
            "--mtp" => {
                mtp = true;
                i += 1;
            }
            "--bp-1pass" => {
                bp_1pass = true;
                i += 1;
            }
            "--ampere-conv" => {
                ampere_conv = true;
                i += 1;
            }
            "--v9-conv-sparse" => {
                v9_conv_sparse = true;
                i += 1;
            }
            "--w3-conv" => {
                w3_conv = true;
                v9_conv_sparse = true;
                i += 1;
            }
            "--suffix-m5" => {
                suffix_m5 = true;
                i += 1;
            }
            "--suffix-m8" => {
                suffix_m8 = true;
                i += 1;
            }
            "--superfuse" => {
                superfuse = true;
                i += 1;
            }
            "--no-superfuse" => {
                superfuse = false;
                i += 1;
            }
            "--no-shortlist" => {
                no_shortlist = true;
                i += 1;
            }
            "--debug-sync" => {
                debug_sync = true;
                i += 1;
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
            "--tokens-file" if i + 1 < args.len() => {
                tokens_files.push(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--bench-bpe" if i + 1 < args.len() => {
                bench_bpe = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--help" | "-h" => {
                println!(
                    "rust_polyinfer — Pure Native Rust + nvcuda.dll Multi-Model Runtime\n\
                     Options:\n  \
                       --model <lfm3|nanbeige|nanbeige-dflash2|qwen4> Target model runtime (default: lfm3)\n  \
                       --model-dir <DIR>       Exported binary model dir\n  \
                       --unroll <U>            Autonomous CUDAGraph unroll factor (default: 16)\n  \
                       --tokens <N>            Tokens to decode (default: 128)\n  \
                       --runs <R>              Benchmark repetitions (default: 5)\n  \
                       --max-ctx <C>           [nanbeige*|qwen4] KV context capacity (default: 131072)\n  \
                       --max-draft-ctx <D>     [nanbeige-dflash2] Drafter context KV (default: 1024)\n  \
                       --u4                    [nanbeige-dflash2] Unroll 4 speculative cycles in ONE CUDAGraph!\n  \
                       --vram-budget-gb <GB>   [qwen4] VRAM budget for Zipfian hot experts (default: 7.50)\n  \
                       --cold-prune-tau <T>    [qwen4] Precision cold-tail prune threshold (default: 0.14)\n  \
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
        max_draft_ctx,
        quest_stride,
        quest_sp,
        vram_budget_gb,
        cold_prune_tau,
        top6_mass,
        min_k,
        u4,
        hybrid_suffix,
        c2f,
        w2_cold,
        w2_bin,
        mtp,
        bp_1pass,
        ampere_conv,
        v9_conv_sparse,
        w3_conv,
        suffix_m5,
        suffix_m8,
        superfuse,
        no_shortlist,
        debug_sync,
        verify_ref,
        sweep,
        prompt_ids,
        tokens_files,
        bench_bpe,
    }
}

fn run_lfm3(cli: &CliArgs) -> Result<(), String> {
    let model_dir = cli
        .model_dir
        .clone()
        .unwrap_or_else(|| PathBuf::from(r"E:\models\lfm3_rust_bin"));
    let max_unroll_cap = cli.unroll.max(32);
    let mut engine = Lfm3Engine::load(
        &model_dir,
        max_unroll_cap,
        cli.bp_1pass,
        cli.ampere_conv,
        cli.v9_conv_sparse,
        cli.w3_conv,
        cli.max_ctx,
        cli.quest_sp,
    )?;

    engine.capture_unrolled_graph(cli.unroll)?;
    engine.capture_unrolled_graph(1)?;

    if let Some(mc) = cli.max_ctx {
        if mc > 2048 && !cli.suffix_m5 && !cli.suffix_m8 {
            let ctxs: Vec<usize> = [512usize, 4096, 32768, 65536, 131072]
                .into_iter()
                .filter(|&c| c <= mc)
                .collect();
            let mode_label = if cli.quest_sp > 0 {
                format!("Quest Top-{} SP ({} tok)", cli.quest_sp, cli.quest_sp * 64)
            } else {
                "Exact Full-Scan uint4+dp4a".to_string()
            };
            println!(
                "\n=== Pure Rust LFM3-1.7B Long-Context Benchmark ({}, U={}, {} decode tokens, {} runs) ===",
                mode_label, cli.unroll, cli.tokens, cli.runs
            );
            println!(
                "{:>8} | {:>12} | {:>12} | {:>10} | {:>10}",
                "ctx", "best tok/s", "med tok/s", "tpot (ms)", "gpu tok/s"
            );
            println!("{}", "-".repeat(64));
            for ctx in ctxs {
                // Warmup
                engine.seed_long_context(ctx)?;
                let _ = engine.decode_steps_zero_sync_bench(cli.unroll, cli.unroll)?;
                let mut wall_tps = Vec::with_capacity(cli.runs);
                let mut gpu_tps = Vec::with_capacity(cli.runs);
                let mut tpot_ms = Vec::with_capacity(cli.runs);
                for _ in 0..cli.runs {
                    engine.seed_long_context(ctx)?;
                    let (_, st) = engine.decode_steps_zero_sync_bench(cli.tokens, cli.unroll)?;
                    wall_tps.push(st.tok_per_sec_wall);
                    gpu_tps.push(st.tok_per_sec_gpu);
                    tpot_ms.push(st.tpot_ms_gpu);
                }
                let mut sorted = wall_tps.clone();
                sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let best_i = wall_tps
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .unwrap()
                    .0;
                let med = sorted[sorted.len() / 2];
                println!(
                    "{:>8} | {:>12.2} | {:>12.2} | {:>10.3} | {:>10.2}",
                    ctx, wall_tps[best_i], med, tpot_ms[best_i], gpu_tps[best_i]
                );
            }
            return Ok(());
        }
    }

    if cli.suffix_m8 {
        let mut runner = crate::lfm3::suffix_m8::Lfm3SuffixM8Runner::load(&engine, &model_dir)?;
        runner.capture_graph(&mut engine)?;
        let prompts_path = model_dir.join("suffix_prompts.txt");
        let prompts = if prompts_path.is_file() {
            crate::lfm3::suffix_m5::load_suffix_prompts(&prompts_path)?
        } else {
            vec![(
                "Custom".to_string(),
                cli.prompt_ids.clone().unwrap_or_else(|| vec![124894]),
            )]
        };

        println!(
            "\n=== Pure Rust LFM3-1.7B Zero-VRAM Suffix-Trie M=8 (K=7 drafts, {} new tokens) ===",
            cli.tokens
        );
        println!(
            "{:<22} | {:>10} | {:>10} | {:>7} | {:>6} | {:>6} | {:>7} | {:>11} | {:>8}",
            "Prompt", "B=1 tok/s", "M=8 tok/s", "Speedup", "v_tau", "o_tau", "alpha", "EXACT", "match us"
        );
        println!("{}", "-".repeat(108));

        let mut all_exact = true;
        for (name, pids) in &prompts {
            let first_b1 = engine.prefill_prompt_ids(pids)?;
            let decode_steps = cli.tokens.saturating_sub(1);
            let (b1_steps, b1_st) = engine.decode_steps_zero_sync_bench(decode_steps, cli.unroll)?;
            let mut b1_gen = Vec::with_capacity(cli.tokens);
            b1_gen.push(first_b1);
            b1_gen.extend_from_slice(&b1_steps);

            // 1 warmup + 3 measured runs for boosted WDDM clocks
            let _ = runner.generate_suffix_m8(&mut engine, pids, cli.tokens.min(32))?;
            let (mut spec_gen, mut best_st) = runner.generate_suffix_m8(&mut engine, pids, cli.tokens)?;
            for _ in 1..3 {
                let (g_i, st_i) = runner.generate_suffix_m8(&mut engine, pids, cli.tokens)?;
                if st_i.tok_per_sec > best_st.tok_per_sec {
                    best_st = st_i;
                    spec_gen = g_i;
                }
            }

            let cmp_n = b1_gen.len().min(spec_gen.len());
            let exact_cnt = b1_gen
                .iter()
                .zip(&spec_gen)
                .take(cmp_n)
                .filter(|(a, b)| a == b)
                .count();
            if exact_cnt != cmp_n {
                all_exact = false;
            }
            let speedup = best_st.tok_per_sec / b1_st.tok_per_sec_wall.max(1e-9);
            println!(
                "{:<22} | {:>10.1} | {:>10.1} | {:>6.2}x | {:>6.2} | {:>6.2} | {:>6.1}% | {:>5}/{:<5} | {:>8.2}",
                name,
                b1_st.tok_per_sec_wall,
                best_st.tok_per_sec,
                speedup,
                best_st.tau_verify,
                best_st.tau_overall,
                best_st.alpha * 100.0,
                exact_cnt,
                cmp_n,
                best_st.avg_match_us,
            );
        }
        println!("\n[Suffix-Trie M=8 Overall Parity] EXACT={}", all_exact);
        runner.destroy(&engine);
        return Ok(());
    }

    if cli.suffix_m5 {
        let mut runner = crate::lfm3::suffix_m5::Lfm3SuffixM5Runner::load(&engine, &model_dir)?;
        runner.capture_graph(&mut engine)?;
        let prompts_path = model_dir.join("suffix_prompts.txt");
        let prompts = if prompts_path.is_file() {
            crate::lfm3::suffix_m5::load_suffix_prompts(&prompts_path)?
        } else {
            vec![(
                "Custom".to_string(),
                cli.prompt_ids.clone().unwrap_or_else(|| vec![124894]),
            )]
        };

        println!(
            "\n=== Pure Rust LFM3-1.7B Zero-VRAM Suffix-Trie M=5 (0-atomicAdd M=5 FFN, {} new tokens) ===",
            cli.tokens
        );
        println!(
            "{:<22} | {:>10} | {:>10} | {:>7} | {:>6} | {:>6} | {:>7} | {:>11} | {:>8}",
            "Prompt", "B=1 tok/s", "M=5 tok/s", "Speedup", "v_tau", "o_tau", "alpha", "EXACT", "match us"
        );
        println!("{}", "-".repeat(108));

        let mut all_exact = true;
        for (name, pids) in &prompts {
            // 1. 0-ULP Deterministic B=1 exact reference (zero atomicAdd, bit-exact with M=5!)
            let (b1_gen, b1_tok_s) = runner.generate_b1_det(&mut engine, pids, cli.tokens)?;

            // 2. Suffix-Trie M=5 speculative decode (1 warmup + 3 measured runs for boosted WDDM clocks!)
            let _ = runner.generate_suffix_m5(&mut engine, pids, cli.tokens.min(32))?;
            let (mut spec_gen, mut best_st) = runner.generate_suffix_m5(&mut engine, pids, cli.tokens)?;
            for _ in 1..3 {
                let (g_i, st_i) = runner.generate_suffix_m5(&mut engine, pids, cli.tokens)?;
                if st_i.tok_per_sec > best_st.tok_per_sec {
                    best_st = st_i;
                    spec_gen = g_i;
                }
            }

            let cmp_n = b1_gen.len().min(spec_gen.len());
            let exact_cnt = b1_gen
                .iter()
                .zip(&spec_gen)
                .take(cmp_n)
                .filter(|(a, b)| a == b)
                .count();
            let is_exact = exact_cnt == cmp_n;
            if !is_exact {
                all_exact = false;
            }
            let speedup = best_st.tok_per_sec / b1_tok_s.max(1e-9);
            println!(
                "{:<22} | {:>10.1} | {:>10.1} | {:>6.2}x | {:>6.2} | {:>6.2} | {:>6.1}% | {:>5}/{:<5} | {:>8.2}",
                name,
                b1_tok_s,
                best_st.tok_per_sec,
                speedup,
                best_st.tau_verify,
                best_st.tau_overall,
                best_st.alpha * 100.0,
                exact_cnt,
                cmp_n,
                best_st.avg_match_us,
            );
        }
        println!("\n[Suffix-Trie M=5 Overall Parity] EXACT={}", all_exact);
        runner.destroy(&engine);
        return Ok(());
    }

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

fn run_nanbeige_dflash2(cli: &CliArgs) -> Result<(), String> {
    let model_dir = cli
        .model_dir
        .clone()
        .unwrap_or_else(|| PathBuf::from(r"E:\models\nanbeige_dflash2_rust_bin"));
    let u_cyc = if cli.u4 { 4 } else { 1 };
    let mut eng = NanbeigeDFlash2RustEngine::load(
        &model_dir,
        cli.max_ctx,
        cli.max_draft_ctx,
        cli.quest_stride,
        cli.superfuse,
        cli.no_shortlist,
    )?;
    eng.capture_cycle_graph(u_cyc)?;

    if let Some((free_b, total_b)) = eng.drv.mem_get_info() {
        let used_gib = (total_b - free_b) as f64 / (1024.0 * 1024.0 * 1024.0);
        println!(
            "[VRAM Post-Capture] Used = {:.3} GiB (max_ctx={}, max_draft_ctx={}, U_cyc={})",
            used_gib, eng.config.max_ctx, eng.config.max_draft_ctx, u_cyc
        );
    }

    if cli.verify_ref {
        // Warmup + parity verification against Python Wave 6C/7B Direct Code reference
        let (anchor, start_pos, ref_tokens, py_tok_s) = eng.load_and_restore_ref_state(&model_dir)?;
        let res0 = eng.generate_cycles(anchor, start_pos, cli.tokens, true, u_cyc)?;
        let cmp_len = res0.generated_ids.len().min(ref_tokens.len());
        let mut diffs = 0usize;
        let mut first_diff: Option<(usize, i32, i32)> = None;
        for idx in 0..cmp_len {
            if res0.generated_ids[idx] != ref_tokens[idx] {
                diffs += 1;
                if first_diff.is_none() {
                    first_diff = Some((idx, ref_tokens[idx], res0.generated_ids[idx]));
                }
            }
        }
        println!(
            "[DFlash2 Parity] compared={} tokens | exact={}/{} | diffs={} | tau={:.3} | U_cyc={} | Python={} tok/s",
            cmp_len,
            cmp_len - diffs,
            cmp_len,
            diffs,
            res0.tau,
            u_cyc,
            py_tok_s,
        );
        if let Some((idx, p, r)) = first_diff {
            println!("  First diff at idx {}: python={} vs rust={}", idx, p, r);
        } else {
            println!(
                "  >>> 0-DIFF BIT-EXACT WAVE 7B DFLASH2 PARITY VERIFIED ({}/{})! <<<",
                cmp_len, cmp_len
            );
        }

        let mut best_gpu = 0.0f64;
        let mut best_wall = 0.0f64;
        let mut best_host_us = f64::MAX;
        for r in 0..cli.runs {
            let (anc, spos, _, _) = eng.load_and_restore_ref_state(&model_dir)?;
            if cli.hybrid_suffix {
                let hs = eng.generate_cycles_hybrid_suffix(anc, spos, cli.tokens, true, &[])?;
                let st = &hs.gen;
                let hit_pct = 100.0 * (hs.suffix_hits as f64) / (st.cycles.max(1) as f64);
                println!(
                    "  [HybridSuffix Run {}/{}] tokens={} | cycles={} (suf={} / df={}, {:.1}%) | tau={:.3} | GPU={:>6.2} ms ({:>6.2} tok/s) | Wall={:>6.2} ms ({:>6.2} tok/s)",
                    r + 1,
                    cli.runs,
                    st.generated_ids.len(),
                    st.cycles,
                    hs.suffix_hits,
                    hs.dflash_hits,
                    hit_pct,
                    st.tau,
                    st.gpu_ms,
                    st.tok_s_gpu,
                    st.wall_ms,
                    st.tok_s_wall,
                );
                if st.tok_s_gpu > best_gpu {
                    best_gpu = st.tok_s_gpu;
                }
                if st.tok_s_wall > best_wall {
                    best_wall = st.tok_s_wall;
                }
                if st.host_us_per_cycle < best_host_us {
                    best_host_us = st.host_us_per_cycle;
                }
            } else {
                let st = eng.generate_cycles(anc, spos, cli.tokens, true, u_cyc)?;
                println!(
                    "  [Run {}/{}] U_cyc={} | tokens={} | cycles={} | tau={:.3} | GPU={:>6.2} ms ({:>6.2} tok/s) | Wall={:>6.2} ms ({:>6.2} tok/s) | HostSubmit={:.2} us/launch",
                    r + 1,
                    cli.runs,
                    u_cyc,
                    st.generated_ids.len(),
                    st.cycles,
                    st.tau,
                    st.gpu_ms,
                    st.tok_s_gpu,
                    st.wall_ms,
                    st.tok_s_wall,
                    st.host_us_per_cycle,
                );
                if st.tok_s_gpu > best_gpu {
                    best_gpu = st.tok_s_gpu;
                }
                if st.tok_s_wall > best_wall {
                    best_wall = st.tok_s_wall;
                }
                if st.host_us_per_cycle < best_host_us {
                    best_host_us = st.host_us_per_cycle;
                }
            }
        }
        println!(
            "\n=== BEST RUST NATIVE WAVE 7B DFLASH2 RESULT (U_cyc={}) ===\n  GPU Decode : {:.2} tok/s\n  Wall Decode: {:.2} tok/s\n  Host Submit: {:.2} us/launch\n  Parity     : {}/{} exact (diffs={})",
            u_cyc, best_gpu, best_wall, best_host_us, cmp_len - diffs, cmp_len, diffs,
        );
    }

    if cli.sweep {
        let sweep_ctxs = [512usize, 4096, 16384, 32768, 65536, 131072];
        println!("\n=== Pure Rust Wave 7B DFlash2 Cycle Latency Sweep (512 -> 128K, U_cyc={}) ===", u_cyc);
        println!("{:>10} | {:>10} | {:>10} | {:>12}", "Context", "ms/cycle", "GPU tok/s", "Host us/lnc");
        println!("{}", "-".repeat(52));
        for &ctx in &sweep_ctxs {
            if ctx > eng.config.max_ctx {
                continue;
            }
            let pos0 = ctx.min(eng.config.max_ctx.saturating_sub(128));
            eng.seed_kv_context(pos0)?;
            let _ = eng.generate_cycles(1, pos0 as i32, 16, false, u_cyc)?;
            let st = eng.generate_cycles(1, (pos0 + 16) as i32, 32, false, u_cyc)?;
            let ms_cyc = st.gpu_ms / (st.cycles.max(1) as f64);
            println!(
                "{:>10} | {:>10.2} | {:>10.2} | {:>12.2}",
                ctx, ms_cyc, st.tok_s_gpu, st.host_us_per_cycle
            );
        }
    }

    Ok(())
}

fn run_qwen4(cli: &CliArgs) -> Result<(), String> {
    let model_dir = cli
        .model_dir
        .clone()
        .unwrap_or_else(|| PathBuf::from(r"E:\models\qwen4_rust_bin"));
    let mut eng = Qwen4RustEngine::load(
        &model_dir,
        cli.vram_budget_gb,
        cli.max_ctx,
        cli.cold_prune_tau,
        cli.top6_mass,
        cli.min_k,
        cli.c2f,
        cli.w2_cold,
        cli.w2_bin.as_deref(),
    )?;
    eng.set_debug_sync(cli.debug_sync);
    if cli.mtp {
        let mut runner = crate::qwen4::mtp::Qwen4MtpRunner::load(&mut eng, &model_dir)?;
        runner.capture_graphs(&mut eng)?;
        if let Some((free_b, total_b)) = eng.drv.mem_get_info() {
            let used_gib = (total_b - free_b) as f64 / (1024.0 * 1024.0 * 1024.0);
            println!(
                "[VRAM Post-Capture MTP] Used = {:.3} GiB (max_ctx={}, budget={:.2} GiB)",
                used_gib, eng.config.max_ctx, cli.vram_budget_gb
            );
        }
        eng.reset_state()?;
        let st = runner.bench_mtp_steps(&mut eng, 100, cli.tokens)?;
        println!(
            "[Qwen4 MTP K=2 M=3 Rust] emitted={} ({} cycles, mean_acc={:.2}/cyc, acc_rate={:.1}%) | GPU={:.2} ms ({:.2} tok/s) | Wall={:.2} ms ({:.2} tok/s) | VRAM_exp={}/256/L",
            st.tokens_emitted, st.cycles, st.mean_accepted_per_cycle, st.acceptance_rate * 100.0,
            st.gpu_ms, st.tok_s_gpu, st.wall_ms, st.tok_s_wall, st.vram_experts_per_layer,
        );
        if cli.sweep {
            let sweep_ctxs = [512usize, 4096, 16384, 32768, 65536, 131072];
            println!("\n=== Pure Rust Qwen4-35B-A3B Native blk.40 MTP (K=2, M=3) 128K Sweep ===");
            println!("{:>10} | {:>10} | {:>10} | {:>8} | {:>7}", "Context", "GPU tok/s", "Wall tok/s", "Acc/Cyc", "Acc %");
            println!("{}", "-".repeat(58));
            for &ctx in &sweep_ctxs {
                if ctx > eng.config.max_ctx {
                    continue;
                }
                eng.seed_qsa_context(ctx)?;
                let ss = runner.bench_mtp_steps(&mut eng, 100, cli.tokens.min(64))?;
                println!(
                    "{:>10} | {:>10.2} | {:>10.2} | {:>8.2} | {:>6.1}%",
                    ctx, ss.tok_s_gpu, ss.tok_s_wall, ss.mean_accepted_per_cycle, ss.acceptance_rate * 100.0
                );
            }
        }
        runner.destroy(&eng);
        return Ok(());
    }
    eng.capture_graphs()?;

    if let Some((free_b, total_b)) = eng.drv.mem_get_info() {
        let used_gib = (total_b - free_b) as f64 / (1024.0 * 1024.0 * 1024.0);
        println!(
            "[VRAM Post-Capture] Used = {:.3} GiB | PinnedRAM = {:.3} GiB | ColdLoad = {:.1} ms ({:.2} s) | max_ctx={} | budget={:.2} GiB",
            used_gib, eng.pinned_ram_gb, eng.load_ms, eng.load_ms / 1000.0, eng.config.max_ctx, cli.vram_budget_gb
        );
    }

    if !cli.tokens_files.is_empty() {
        let bpe_opt = {
            let vp = model_dir.join("vocab.bin");
            if vp.is_file() {
                crate::qwen4_bpe::Qwen4BpeTokenizer::load(&vp).ok()
            } else {
                None
            }
        };
        // Warmup 4 steps once
        eng.reset_state()?;
        let _ = eng.bench_decode_steps(100, 4)?;
        let vram_gib = eng
            .drv
            .mem_get_info()
            .map(|(f, t)| (t - f) as f64 / (1024.0 * 1024.0 * 1024.0))
            .unwrap_or(0.0);

        for tf in &cli.tokens_files {
            let raw = std::fs::read_to_string(tf)
                .map_err(|e| format!("Failed to read tokens file {}: {}", tf.display(), e))?;
            let prompt_ids: Vec<i32> = raw
                .split(|c: char| c == ',' || c.is_whitespace())
                .filter(|s| !s.is_empty())
                .filter_map(|s| s.parse::<i32>().ok())
                .collect();
            let (gen_ids, pd) = eng.prefill_and_decode(&prompt_ids, cli.tokens)?;
            let st = &pd.decode;
            println!(
                "[Qwen4 TokensFile] file={} | prompt={} tok | prefill={:.2} ms ({:.2} tok/s) | decode={} tok | GPU={:.2} ms ({:.2} tok/s) | Wall={:.2} ms ({:.2} tok/s) | K_avg={:.2} | W2/L={:.2} | VRAM={:.3} GiB | RAM={:.3} GiB | ColdLoad={:.2} s",
                tf.file_name().and_then(|n| n.to_str()).unwrap_or("?"),
                pd.prompt_tokens,
                pd.prefill_ms,
                pd.prefill_tok_s,
                st.tokens,
                st.gpu_ms,
                st.tok_s_gpu,
                st.wall_ms,
                st.tok_s_wall,
                st.k_avg,
                st.w2_hits_per_layer,
                vram_gib,
                eng.pinned_ram_gb,
                eng.load_ms / 1000.0,
            );
            if let Some(ref bpe) = bpe_opt {
                let gen_u32: Vec<u32> = gen_ids.iter().map(|&x| x.max(0) as u32).collect();
                let decoded = bpe.decode(&gen_u32);
                println!("  [Decoded 128-tok Output]:\n{}\n  [/Decoded]", decoded);
            }
        }
    } else {
        // Standard decode benchmark
        eng.reset_state()?;
        let _ = eng.bench_decode_steps(100, 8)?;
        let (_, st) = eng.bench_decode_steps(100, cli.tokens)?;
        println!(
            "[Qwen4 Wave 23 Rust] tokens={} | GPU={:.2} ms ({:.2} tok/s) | Wall={:.2} ms ({:.2} tok/s) | K_avg={:.2} | W2/L={:.2} | VRAM_exp={}/256/L | HostSubmit={:.2} us/tok",
            st.tokens, st.gpu_ms, st.tok_s_gpu, st.wall_ms, st.tok_s_wall, st.k_avg, st.w2_hits_per_layer, st.vram_experts_per_layer, st.host_us_per_token,
        );
    }

    if cli.sweep {
        let sweep_ctxs = [512usize, 4096, 16384, 32768, 65536, 131072];
        println!(
            "\n=== Pure Rust Qwen4-35B-A3B Wave 23 128K Sweep (VRAM_exp={}/256/L, tau={}, top6_mass={}, min_k={}) ===",
            eng.vram_experts_per_layer, eng.config.cold_prune_tau, eng.config.top6_mass, eng.config.top6_min_k
        );
        println!("{:>10} | {:>10} | {:>10} | {:>7} | {:>6} | {:>12}", "Context", "GPU tok/s", "Wall tok/s", "K_avg", "W2/L", "Host us/tok");
        println!("{}", "-".repeat(69));
        for &ctx in &sweep_ctxs {
            if ctx > eng.config.max_ctx {
                continue;
            }
            eng.seed_qsa_context(ctx)?;
            let _ = eng.bench_decode_steps(100, 4)?;
            let (_, s_ctx) = eng.bench_decode_steps(100, 32)?;
            println!(
                "{:>10} | {:>10.2} | {:>10.2} | {:>7.2} | {:>6.2} | {:>12.2}",
                ctx, s_ctx.tok_s_gpu, s_ctx.tok_s_wall, s_ctx.k_avg, s_ctx.w2_hits_per_layer, s_ctx.host_us_per_token
            );
        }
    }

    Ok(())
}

fn main() {
    let cli = parse_args();
    if let Some(ref bpe_file) = cli.bench_bpe {
        let model_dir = cli
            .model_dir
            .clone()
            .unwrap_or_else(|| PathBuf::from(r"E:\models\qwen4_rust_bin"));
        if let Err(e) = crate::qwen4_bpe::run_bench_bpe(&model_dir, bpe_file, cli.runs) {
            eprintln!("[rust_polyinfer ERROR] {}", e);
            process::exit(1);
        }
        return;
    }
    let res = match cli.model.as_str() {
        "lfm3" => run_lfm3(&cli),
        "nanbeige" => run_nanbeige(&cli),
        "nanbeige-dflash2" | "dflash2" => run_nanbeige_dflash2(&cli),
        "qwen4" => run_qwen4(&cli),
        other => Err(format!(
            "Unsupported --model `{}` (use `lfm3`, `nanbeige`, `nanbeige-dflash2`, or `qwen4`)",
            other
        )),
    };
    if let Err(e) = res {
        eprintln!("[rust_polyinfer ERROR] {}", e);
        process::exit(1);
    }
}

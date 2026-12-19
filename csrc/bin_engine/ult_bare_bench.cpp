#include "ult_driver_engine.hpp"
#include "ult_cubin_sm86_embedded.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "ult/core/ult_types.h"

namespace {

inline float f16_to_f32_host(uint16_t h) {
    const uint32_t s = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t e = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t m = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t out = 0u;
    if (e == 0u) {
        if (m == 0u) out = s;
        else {
            e = 1u;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            out = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

inline uint16_t f32_to_f16_host(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const uint32_t abs_e = (u >> 23) & 0xFFu;
    const uint32_t m = u & 0x007FFFFFu;
    if (abs_e == 0xFFu) return static_cast<uint16_t>(s | 0x7C00u | (m ? 0x0200u : 0u));
    const int32_t e = static_cast<int32_t>(abs_e) - 127 + 15;
    if (e <= 0) return static_cast<uint16_t>(s);
    if (e >= 31) return static_cast<uint16_t>(s | 0x7C00u);
    uint32_t h = (static_cast<uint32_t>(e) << 10) | (m >> 13);
    const uint32_t rbit = 0x00001000u;
    const uint32_t sticky = (m & 0x00000FFFu) != 0u;
    if ((m & rbit) && (sticky || (h & 1u))) ++h;
    return static_cast<uint16_t>(s | h);
}

inline float bf16_to_f32_host(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16_host(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    const uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + round_bias) >> 16);
}

double cosine_f32(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

template <typename Fn>
double measure_median_us(ult::bin::DriverEngine& eng, ult::bin::CUstream st, Fn&& fn, int warmup, int reps) {
    for (int i = 0; i < warmup; ++i) fn();
    eng.stream_sync(st);

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(reps));
    auto ev0 = eng.create_event();
    auto ev1 = eng.create_event();
    for (int i = 0; i < reps; ++i) {
        eng.event_record(ev0, st);
        fn();
        eng.event_record(ev1, st);
        eng.event_sync(ev1);
        samples.push_back(static_cast<double>(eng.event_elapsed_ms(ev0, ev1)) * 1000.0);
    }
    eng.destroy_event(ev0);
    eng.destroy_event(ev1);
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

} /* namespace */

int main(int argc, char** argv) {
    std::string json_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
            json_path = argv[++i];
        }
    }

    ult::bin::DriverEngine eng;
    if (!eng.init(0)) {
        std::fprintf(stderr, "FATAL: Failed to initialize nvcuda.dll DriverEngine\n");
        return 1;
    }

    double load_us = 0.0;
    if (!eng.load_embedded_cubin(ult::bin::kUltCubinSm86, ult::bin::kUltCubinSm86Size, &load_us)) {
        std::fprintf(stderr, "FATAL: Failed to load embedded sm_86 CUBIN ELF\n");
        return 1;
    }

    auto fn_stream = eng.get_function("ult_cubin_stream_read_u4");
    auto fn_w4     = eng.get_function("ult_cubin_w4a16_gemv_bf16");
    auto fn_swiglu = eng.get_function("ult_cubin_w4a16_swiglu_bf16");
    auto fn_q4k    = eng.get_function("ult_cubin_q4k_gemv_bf16");
    if (!fn_stream || !fn_w4 || !fn_swiglu || !fn_q4k) {
        std::fprintf(stderr, "FATAL: Missing function symbol in embedded CUBIN\n");
        return 1;
    }

    auto st = eng.create_stream();

    std::printf("===================================================================================\n");
    std::printf("ult Bare-Metal Raw sm_86 CUBIN Machine-Code Engine (ZERO cudart, ZERO NVRTC)\n");
    std::printf("GPU: %s (%d SMs) | CUBIN: %zu bytes | SHA256: %.16s... | Cold load: %.1f us\n",
                eng.device_name(), eng.device_sms(), ult::bin::kUltCubinSm86Size,
                ult::bin::kUltCubinSm86Sha256, load_us);
    std::printf("===================================================================================\n");

    /* 1. Live 64 MiB STREAM read ceiling */
    auto chk = [](bool ok, const char* msg) {
        if (!ok) { std::fprintf(stderr, "FATAL: Driver API failure: %s\n", msg); std::exit(1); }
    };
    constexpr size_t kStreamBytes = 64u * 1024u * 1024u;
    const int n_vec16 = static_cast<int>(kStreamBytes / 16u);
    auto d_sbuf = eng.alloc(kStreamBytes);
    auto d_sink = eng.alloc(16);
    chk(d_sbuf != 0 && d_sink != 0, "alloc stream buffers");
    chk(eng.memset_d8(d_sbuf, 0x33, kStreamBytes), "memset stream buffer");
    int n_v16_arg = n_vec16;
    void* s_args[] = { &d_sbuf, &d_sink, &n_v16_arg };
    const uint32_t s_grid = static_cast<uint32_t>(eng.device_sms() * 8);
    const double stream_us = measure_median_us(eng, st, [&]() {
        chk(eng.launch(fn_stream, s_grid, 1, 1, 128, 1, 1, 0, st, s_args), "launch stream_read");
    }, 10, 40);
    const double stream_gb_s = (static_cast<double>(kStreamBytes) / 1.0e9) / (stream_us * 1.0e-6);
    std::printf("[ROOFLINE_STREAM_64MB]     %.2f us | %.2f GB/s (100.0%%)\n", stream_us, stream_gb_s);
    eng.free(d_sbuf);
    eng.free(d_sink);

    /* 2. W4A16 SwiGLU (8192 x 2048, LFM3 FFN) parity + direct cuLaunchKernel + cuGraphLaunch */
    constexpr int kM = 8192, kK = 2048, kG = kK / 128;
    const size_t w_words = static_cast<size_t>(kM) * (kK / 8);
    const size_t sc_cnt  = static_cast<size_t>(kM) * kG;

    std::mt19937 rng(42u);
    std::uniform_real_distribution<float> fdist(-0.3f, 0.3f);
    std::uniform_real_distribution<float> sdist(0.01f, 0.05f);
    std::uniform_int_distribution<uint32_t> udist(0u, 0xFFFFFFFFu);

    std::vector<uint32_t> h_wg(w_words), h_wu(w_words);
    std::vector<uint16_t> h_sg(sc_cnt), h_zg(sc_cnt), h_su(sc_cnt), h_zu(sc_cnt), h_x(kK), h_out(kM);
    for (auto& v : h_wg) v = udist(rng);
    for (auto& v : h_wu) v = udist(rng);
    for (size_t i = 0; i < sc_cnt; ++i) {
        h_sg[i] = f32_to_bf16_host(sdist(rng));
        h_zg[i] = f32_to_bf16_host(8.0f + fdist(rng));
        h_su[i] = f32_to_bf16_host(sdist(rng));
        h_zu[i] = f32_to_bf16_host(8.0f + fdist(rng));
    }
    for (int i = 0; i < kK; ++i) h_x[i] = f32_to_bf16_host(fdist(rng));

    auto d_wg = eng.alloc(w_words * 4), d_wu = eng.alloc(w_words * 4);
    auto d_sg = eng.alloc(sc_cnt * 2), d_zg = eng.alloc(sc_cnt * 2);
    auto d_su = eng.alloc(sc_cnt * 2), d_zu = eng.alloc(sc_cnt * 2);
    auto d_x  = eng.alloc(kK * 2), d_out = eng.alloc(kM * 2);
    chk(d_wg && d_wu && d_sg && d_zg && d_su && d_zu && d_x && d_out, "alloc w4a16 buffers");
    chk(eng.memcpy_htod(d_wg, h_wg.data(), w_words * 4), "htod wg");
    chk(eng.memcpy_htod(d_wu, h_wu.data(), w_words * 4), "htod wu");
    chk(eng.memcpy_htod(d_sg, h_sg.data(), sc_cnt * 2), "htod sg");
    chk(eng.memcpy_htod(d_zg, h_zg.data(), sc_cnt * 2), "htod zg");
    chk(eng.memcpy_htod(d_su, h_su.data(), sc_cnt * 2), "htod su");
    chk(eng.memcpy_htod(d_zu, h_zu.data(), sc_cnt * 2), "htod zu");
    chk(eng.memcpy_htod(d_x,  h_x.data(),  kK * 2), "htod x");

    int m_arg = kM, k_arg = kK, silu_arg = 0;
    void* sw_args[] = { &d_wg, &d_sg, &d_zg, &d_wu, &d_su, &d_zu, &d_x, &d_out, &m_arg, &k_arg };
    const uint32_t sw_grid = static_cast<uint32_t>((kM + 3) / 4);
    const double sw_bytes = static_cast<double>(2u * (w_words * 4u + sc_cnt * 4u));

    chk(eng.launch(fn_swiglu, sw_grid, 1, 1, 128, 1, 1, 0, st, sw_args), "launch swiglu");
    chk(eng.stream_sync(st), "sync swiglu");
    chk(eng.memcpy_dtoh(h_out.data(), d_out, kM * 2), "dtoh swiglu");

    /* CPU oracle check on first 128 rows */
    constexpr int kCheckRows = 128;
    std::vector<float> cpu_sw(kCheckRows), gpu_sw(kCheckRows);
    for (int r = 0; r < kCheckRows; ++r) {
        double gs = 0.0, us = 0.0;
        for (int g = 0; g < kG; ++g) {
            const float scg = bf16_to_f32_host(h_sg[r * kG + g]);
            const float zrg = bf16_to_f32_host(h_zg[r * kG + g]);
            const float scu = bf16_to_f32_host(h_su[r * kG + g]);
            const float zru = bf16_to_f32_host(h_zu[r * kG + g]);
            for (int w = 0; w < 16; ++w) {
                const uint32_t wg = h_wg[static_cast<size_t>(r) * (kK / 8) + g * 16 + w];
                const uint32_t wu = h_wu[static_cast<size_t>(r) * (kK / 8) + g * 16 + w];
                for (int n = 0; n < 8; ++n) {
                    const float xv = bf16_to_f32_host(h_x[g * 128 + w * 8 + n]);
                    const float qg = static_cast<float>((wg >> (n * 4)) & 0xFu);
                    const float qu = static_cast<float>((wu >> (n * 4)) & 0xFu);
                    gs += static_cast<double>((qg - zrg) * scg * xv);
                    us += static_cast<double>((qu - zru) * scu * xv);
                }
            }
        }
        const float gf = static_cast<float>(gs), uf = static_cast<float>(us);
        cpu_sw[r] = bf16_to_f32_host(f32_to_bf16_host((gf / (1.0f + std::exp(-gf))) * uf));
        gpu_sw[r] = bf16_to_f32_host(h_out[r]);
    }
    const double cos_sw = cosine_f32(gpu_sw.data(), cpu_sw.data(), kCheckRows);

    const double sw_direct_us = measure_median_us(eng, st, [&]() {
        eng.launch(fn_swiglu, sw_grid, 1, 1, 128, 1, 1, 0, st, sw_args);
    }, 20, 100);
    const double sw_direct_gb = (sw_bytes / 1.0e9) / (sw_direct_us * 1.0e-6);

    /* Capture & benchmark cuGraphLaunch */
    chk(eng.begin_capture(st), "begin_capture");
    chk(eng.launch(fn_swiglu, sw_grid, 1, 1, 128, 1, 1, 0, st, sw_args), "capture launch swiglu");
    auto graph = eng.end_capture(st);
    chk(graph != nullptr, "end_capture");
    auto gexec = eng.instantiate_graph(graph);
    chk(gexec != nullptr, "instantiate_graph");
    const double sw_graph_us = measure_median_us(eng, st, [&]() {
        chk(eng.launch_graph(gexec, st), "launch_graph");
    }, 20, 100);
    const double sw_graph_gb = (sw_bytes / 1.0e9) / (sw_graph_us * 1.0e-6);
    eng.destroy_graph_exec(gexec);
    eng.destroy_graph(graph);

    std::printf("[CUBIN W4A16 SwiGLU]  cos=%.7f | cuLaunch=%.2f us (%.2f GB/s, %.1f%%) | cuGraph=%.2f us (%.2f GB/s, %.1f%%)\n",
                cos_sw, sw_direct_us, sw_direct_gb, 100.0 * sw_direct_gb / stream_gb_s,
                sw_graph_us, sw_graph_gb, 100.0 * sw_graph_gb / stream_gb_s);

    /* 3. W4A16 linear GEMV parity + speed check */
    void* w4_args[] = { &d_wg, &d_sg, &d_zg, &d_x, &d_out, &m_arg, &k_arg, &silu_arg };
    if (!eng.launch(fn_w4, sw_grid, 1, 1, 128, 1, 1, 0, st, w4_args) || !eng.stream_sync(st)) {
        std::fprintf(stderr, "FATAL: W4A16 GEMV launch failed\n");
        return 1;
    }
    chk(eng.memcpy_dtoh(h_out.data(), d_out, kM * 2), "dtoh w4a16 gemv");
    std::vector<float> cpu_w4(kCheckRows), gpu_w4(kCheckRows);
    for (int r = 0; r < kCheckRows; ++r) {
        double gs = 0.0;
        for (int g = 0; g < kK / 128; ++g) {
            const float scg = bf16_to_f32_host(h_sg[r * (kK / 128) + g]);
            const float zrg = bf16_to_f32_host(h_zg[r * (kK / 128) + g]);
            for (int w = 0; w < 16; ++w) {
                const uint32_t wg = h_wg[static_cast<size_t>(r) * (kK / 8) + g * 16 + w];
                for (int n = 0; n < 8; ++n) {
                    const float xv = bf16_to_f32_host(h_x[g * 128 + w * 8 + n]);
                    const float qg = static_cast<float>((wg >> (n * 4)) & 0xFu);
                    gs += static_cast<double>((qg - zrg) * scg * xv);
                }
            }
        }
        cpu_w4[r] = bf16_to_f32_host(f32_to_bf16_host(static_cast<float>(gs)));
        gpu_w4[r] = bf16_to_f32_host(h_out[r]);
    }
    const double cos_w4 = cosine_f32(gpu_w4.data(), cpu_w4.data(), kCheckRows);
    const double w4_us = measure_median_us(eng, st, [&]() {
        eng.launch(fn_w4, sw_grid, 1, 1, 128, 1, 1, 0, st, w4_args);
    }, 20, 100);
    const double w4_bytes = (sw_bytes * 0.5) + static_cast<double>(kK + kM) * 2.0;
    const double w4_gb = (w4_bytes / 1.0e9) / (w4_us * 1.0e-6);
    std::printf("[CUBIN W4A16 GEMV]    cos=%.7f | cuLaunch=%.2f us (%.2f GB/s, %.1f%%)\n",
                cos_w4, w4_us, w4_gb, 100.0 * w4_gb / stream_gb_s);
    if (cos_w4 < 0.9999) {
        std::fprintf(stderr, "FATAL: W4A16 GEMV parity failed (cos=%.7f)\n", cos_w4);
        return 1;
    }

    /* 4. Q4_K GEMV (4096 x 4096) parity + speed (full 0xFF scale bytes testing upper 2 bits!) */
    constexpr int kQM = 4096, kQK = 4096, kQBlk = kQK / 256;
    std::vector<BlockQ4_K> h_qw(static_cast<size_t>(kQM) * kQBlk);
    std::vector<BlockQ8_1> h_qx(kQBlk * 8);
    for (auto& b : h_qw) {
        b.d = f32_to_f16_host(0.02f); b.dmin = f32_to_f16_host(0.005f);
        for (int i = 0; i < 12; ++i) b.scales[i] = static_cast<uint8_t>(udist(rng) & 0xFFu);
        for (int i = 0; i < 128; ++i) b.qs[i] = static_cast<uint8_t>(udist(rng) & 0xFFu);
    }
    for (auto& b : h_qx) {
        b.d_f16 = f32_to_f16_host(0.025f);
        float s = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const int8_t q = static_cast<int8_t>((i * 5 + static_cast<int>(udist(rng) & 15u)) % 25 - 12);
            b.qs[i] = q; s += static_cast<float>(q) * 0.025f;
        }
        b.s_f16 = f32_to_f16_host(s);
    }
    auto d_qw = eng.alloc(h_qw.size() * sizeof(BlockQ4_K));
    auto d_qx = eng.alloc(h_qx.size() * sizeof(BlockQ8_1));
    auto d_qo = eng.alloc(kQM * 2);
    chk(d_qw && d_qx && d_qo, "alloc q4k buffers");
    chk(eng.memcpy_htod(d_qw, h_qw.data(), h_qw.size() * sizeof(BlockQ4_K)), "htod qw");
    chk(eng.memcpy_htod(d_qx, h_qx.data(), h_qx.size() * sizeof(BlockQ8_1)), "htod qx");
    int qm_arg = kQM, qb_arg = kQBlk;
    void* q_args[] = { &d_qw, &d_qx, &d_qo, &qm_arg, &qb_arg };
    const uint32_t q_grid = static_cast<uint32_t>((kQM + 3) / 4);
    const double q_us = measure_median_us(eng, st, [&]() {
        chk(eng.launch(fn_q4k, q_grid, 1, 1, 128, 1, 1, 0, st, q_args), "launch q4k");
    }, 20, 100);
    std::vector<uint16_t> h_qo(kQM);
    chk(eng.memcpy_dtoh(h_qo.data(), d_qo, kQM * 2), "dtoh q4k");
    /* Verify first 64 rows vs CPU oracle */
    std::vector<float> cpu_q(64), gpu_q(64);
    for (int r = 0; r < 64; ++r) {
        double acc = 0.0;
        for (int b = 0; b < kQBlk; ++b) {
            const BlockQ4_K& blk = h_qw[static_cast<size_t>(r) * kQBlk + b];
            const float d = f16_to_f32_host(blk.d), dm = f16_to_f32_host(blk.dmin);
            for (int c = 0; c < 4; ++c) {
                for (int h = 0; h < 2; ++h) {
                    const int j = 2 * c + h;
                    const int sc = (j < 4) ? (blk.scales[j] & 63)
                        : ((blk.scales[j + 4] & 0x0F) | ((blk.scales[j - 4] >> 6) << 4));
                    const int mn = (j < 4) ? (blk.scales[j + 4] & 63)
                        : ((blk.scales[j + 4] >> 4) | ((blk.scales[j] >> 6) << 4));
                    const BlockQ8_1& xq = h_qx[b * 8 + j];
                    int32_t dot = 0;
                    for (int i = 0; i < 32; ++i) {
                        const uint8_t qv = blk.qs[c * 32 + i];
                        dot += static_cast<int32_t>(h ? (qv >> 4) : (qv & 0x0F)) * static_cast<int32_t>(xq.qs[i]);
                    }
                    acc += static_cast<double>(d * sc * f16_to_f32_host(xq.d_f16) * dot - dm * mn * f16_to_f32_host(xq.s_f16));
                }
            }
        }
        cpu_q[r] = static_cast<float>(acc);
        gpu_q[r] = bf16_to_f32_host(h_qo[r]);
    }
    const double cos_q = cosine_f32(gpu_q.data(), cpu_q.data(), 64);
    const double q_gb = (static_cast<double>(h_qw.size() * sizeof(BlockQ4_K)) / 1.0e9) / (q_us * 1.0e-6);
    std::printf("[CUBIN Q4_K GEMV]     cos=%.7f | cuLaunch=%.2f us (%.2f GB/s, %.1f%%)\n",
                cos_q, q_us, q_gb, 100.0 * q_gb / stream_gb_s);

    eng.free(d_wg); eng.free(d_wu); eng.free(d_sg); eng.free(d_zg);
    eng.free(d_su); eng.free(d_zu); eng.free(d_x); eng.free(d_out);
    eng.free(d_qw); eng.free(d_qx); eng.free(d_qo);
    eng.destroy_stream(st);

    if (cos_sw < 0.99995 || cos_q < 0.99995) {
        std::fprintf(stderr, "FAIL: CUBIN parity below threshold (sw=%.6f q4k=%.6f)\n", cos_sw, cos_q);
        return 1;
    }

    if (!json_path.empty()) {
        std::ofstream ofs(json_path);
        ofs << "{\n";
        ofs << "  \"gpu\": \"" << eng.device_name() << "\",\n";
        ofs << "  \"cubin_bytes\": " << ult::bin::kUltCubinSm86Size << ",\n";
        ofs << "  \"cubin_sha256\": \"" << ult::bin::kUltCubinSm86Sha256 << "\",\n";
        ofs << "  \"cold_load_us\": " << load_us << ",\n";
        ofs << "  \"stream_read_gb_s\": " << stream_gb_s << ",\n";
        ofs << "  \"w4a16_swiglu_cos\": " << cos_sw << ",\n";
        ofs << "  \"w4a16_swiglu_direct_us\": " << sw_direct_us << ",\n";
        ofs << "  \"w4a16_swiglu_direct_gb_s\": " << sw_direct_gb << ",\n";
        ofs << "  \"w4a16_swiglu_graph_us\": " << sw_graph_us << ",\n";
        ofs << "  \"w4a16_swiglu_graph_gb_s\": " << sw_graph_gb << ",\n";
        ofs << "  \"w4a16_gemv_direct_us\": " << w4_us << ",\n";
        ofs << "  \"w4a16_gemv_direct_gb_s\": " << w4_gb << ",\n";
        ofs << "  \"q4k_gemv_cos\": " << cos_q << ",\n";
        ofs << "  \"q4k_gemv_direct_us\": " << q_us << ",\n";
        ofs << "  \"q4k_gemv_direct_gb_s\": " << q_gb << "\n";
        ofs << "}\n";
    }
    std::printf("PASS: Zero-cudart raw sm_86 CUBIN engine verified!\n");
    return 0;
}

/* ult_bin2h.cpp — Zero-Python C++20 binary-to-constexpr-header embedder with built-in FIPS 180-4 SHA-256.
 * Replaces Python3 + scripts/embed_cubin.py in CMakeLists.txt for a 100% pure C++20/CUDA build! */
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

static constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

std::string sha256_hex(const std::vector<uint8_t>& data) {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    const uint64_t bit_len = static_cast<uint64_t>(data.size()) * 8ULL;
    const size_t pad_len = ((data.size() + 9u + 63u) / 64u) * 64u;
    std::vector<uint8_t> buf(pad_len, 0u);
    if (!data.empty()) std::memcpy(buf.data(), data.data(), data.size());
    buf[data.size()] = 0x80u;
    for (int i = 0; i < 8; ++i) {
        buf[pad_len - 1u - static_cast<size_t>(i)] = static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu);
    }
    for (size_t off = 0; off < pad_len; off += 64u) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            const uint8_t* p = buf.data() + off + static_cast<size_t>(i) * 4u;
            w[i] = (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + kSha256K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    char hex[65];
    for (int i = 0; i < 8; ++i) std::snprintf(hex + i * 8, 9, "%08x", h[i]);
    hex[64] = '\0';
    return std::string(hex);
}

} /* namespace */

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "Usage: ult_bin2h <input.cubin> <output.hpp>\n");
        return 2;
    }
    const std::filesystem::path in_path(argv[1]);
    const std::filesystem::path out_path(argv[2]);

    std::ifstream ifs(in_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::fprintf(stderr, "ERROR: Failed to open %s\n", argv[1]);
        return 1;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz < 64) {
        std::fprintf(stderr, "ERROR: %s is too small (%lld bytes)\n", argv[1], static_cast<long long>(sz));
        return 1;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> data(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(data.data()), sz)) {
        std::fprintf(stderr, "ERROR: Failed to read %s\n", argv[1]);
        return 1;
    }
    if (data[0] != 0x7Fu || data[1] != 'E' || data[2] != 'L' || data[3] != 'F') {
        std::fprintf(stderr, "ERROR: %s is not a valid ELF CUBIN\n", argv[1]);
        return 1;
    }

    const std::string sha = sha256_hex(data);
    if (out_path.has_parent_path()) {
        std::filesystem::create_directories(out_path.parent_path());
    }
    std::ofstream ofs(out_path, std::ios::binary);
    if (!ofs) {
        std::fprintf(stderr, "ERROR: Failed to create %s\n", argv[2]);
        return 1;
    }
    ofs << "#ifndef ULT_CUBIN_SM86_EMBEDDED_HPP\n"
        << "#define ULT_CUBIN_SM86_EMBEDDED_HPP\n\n"
        << "#include <cstddef>\n"
        << "#include <cstdint>\n\n"
        << "namespace ult::bin {\n\n"
        << "static constexpr const char* kUltCubinSm86Sha256 = \"" << sha << "\";\n"
        << "static constexpr size_t      kUltCubinSm86Size   = " << data.size() << "u;\n"
        << "alignas(16) static constexpr uint8_t kUltCubinSm86[] = {\n";

    char line_buf[256];
    for (size_t i = 0; i < data.size(); i += 16u) {
        int pos = std::snprintf(line_buf, sizeof(line_buf), "    ");
        const size_t end = (i + 16u < data.size()) ? (i + 16u) : data.size();
        for (size_t j = i; j < end; ++j) {
            pos += std::snprintf(line_buf + pos, sizeof(line_buf) - static_cast<size_t>(pos),
                                 "0x%02X%s", data[j], (j + 1u < end) ? ", " : ",");
        }
        line_buf[pos++] = '\n';
        ofs.write(line_buf, pos);
    }
    ofs << "};\n\n"
        << "} /* namespace ult::bin */\n\n"
        << "#endif /* ULT_CUBIN_SM86_EMBEDDED_HPP */\n";
    ofs.flush();
    if (!ofs) {
        std::fprintf(stderr, "ERROR: Failed to write %s\n", argv[2]);
        return 1;
    }
    std::printf("[ult_bin2h] Embedded %s (%zu B, sha256=%.16s...) -> %s\n",
                in_path.filename().string().c_str(), data.size(), sha.c_str(),
                out_path.filename().string().c_str());
    return 0;
}

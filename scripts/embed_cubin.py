"""Embed a compiled sm_86 NVIDIA CUBIN ELF binary into a C++20 constexpr header."""
import hashlib
import pathlib
import sys


def main() -> int:
    if len(sys.argv) != 3:
        print("Usage: embed_cubin.py <input.cubin> <output.hpp>", file=sys.stderr)
        return 2

    in_path = pathlib.Path(sys.argv[1])
    out_path = pathlib.Path(sys.argv[2])
    data = in_path.read_bytes()

    if len(data) < 64 or data[:4] != b"\x7fELF":
        print(f"ERROR: {in_path} is not a valid ELF CUBIN (size={len(data)})", file=sys.stderr)
        return 1

    sha = hashlib.sha256(data).hexdigest()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "#ifndef ULT_CUBIN_SM86_EMBEDDED_HPP",
        "#define ULT_CUBIN_SM86_EMBEDDED_HPP",
        "",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        "namespace ult::bin {",
        "",
        f'static constexpr const char* kUltCubinSm86Sha256 = "{sha}";',
        f"static constexpr size_t      kUltCubinSm86Size   = {len(data)}u;",
        "alignas(16) static constexpr uint8_t kUltCubinSm86[] = {",
    ]

    for i in range(0, len(data), 16):
        chunk = data[i : i + 16]
        hex_vals = ", ".join(f"0x{b:02X}" for b in chunk)
        lines.append(f"    {hex_vals},")

    lines.extend([
        "};",
        "",
        "} /* namespace ult::bin */",
        "",
        "#endif /* ULT_CUBIN_SM86_EMBEDDED_HPP */",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Embedded CUBIN {in_path.name} ({len(data)} B, sha256={sha[:16]}...) -> {out_path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

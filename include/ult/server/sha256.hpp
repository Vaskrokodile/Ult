#ifndef ULT_SERVER_SHA256_HPP
#define ULT_SERVER_SHA256_HPP

#include <cstddef>
#include <cstdint>
#include <string>

namespace ult::server {

std::string sha256_hex(const void* data, size_t len);
std::string sha256_hex(const std::string& s);
bool        ct_equal(const std::string& a, const std::string& b);

} /* namespace ult::server */

#endif /* ULT_SERVER_SHA256_HPP */

#include "ult/server/http_server.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
#endif

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace ult::server {

namespace {

static std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static std::string trim(std::string s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

#ifdef _WIN32
static bool send_all(SOCKET s, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        const int chunk = static_cast<int>(std::min(len - sent, size_t(1u << 20)));
        const int n = ::send(s, data + sent, chunk, 0);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}
#endif

} /* namespace */

const char* HttpServer::status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        default:  return "OK";
    }
}

bool HttpServer::parse_request_head(const std::string& head, std::string& method, std::string& path,
                                    std::map<std::string, std::string>& headers, size_t& content_len,
                                    bool& too_large, size_t max_body) {
    method.clear();
    path.clear();
    headers.clear();
    content_len = 0;
    too_large = false;

    const size_t line_end = head.find("\r\n");
    const std::string req_line = (line_end == std::string::npos) ? head : head.substr(0, line_end);
    const size_t sp1 = req_line.find(' ');
    if (sp1 == std::string::npos || sp1 == 0) return false;
    const size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string::npos || sp2 <= sp1 + 1) return false;
    method = req_line.substr(0, sp1);
    path   = req_line.substr(sp1 + 1, sp2 - (sp1 + 1));
    /* Strip optional query string */
    const size_t qm = path.find('?');
    if (qm != std::string::npos) path.resize(qm);

    if (line_end == std::string::npos) return true;
    size_t pos = line_end + 2;
    while (pos < head.size()) {
        size_t next = head.find("\r\n", pos);
        std::string line = (next == std::string::npos) ? head.substr(pos) : head.substr(pos, next - pos);
        if (line.empty()) break;
        const size_t colon = line.find(':');
        if (colon == std::string::npos || colon == 0) return false;
        const std::string k = to_lower(trim(line.substr(0, colon)));
        const std::string v = trim(line.substr(colon + 1));
        headers[k] = v;
        if (k == "content-length") {
            if (v.empty()) return false;
            for (unsigned char ch : v) {
                if (ch < '0' || ch > '9') return false; /* reject '-', '+', spaces, non-digits */
            }
            char* end = nullptr;
            errno = 0;
            const unsigned long long cl = std::strtoull(v.c_str(), &end, 10);
            if (!end || *end != '\0' || errno == ERANGE) {
                too_large = (errno == ERANGE);
                return false;
            }
            if (cl > max_body) {
                too_large = true;
                return false;
            }
            content_len = static_cast<size_t>(cl);
        }
        if (next == std::string::npos) break;
        pos = next + 2;
    }
    return true;
}

HttpServer::HttpServer(ServerConfig cfg) : cfg_(std::move(cfg)) {}

HttpServer::~HttpServer() { stop(); }

bool HttpServer::start() {
#ifdef _WIN32
    WSADATA wsa{};
    if (::WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::fprintf(stderr, "[HttpServer] WSAStartup failed\n");
        return false;
    }
    wsa_init_ = true;

    SOCKET ls = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (ls == INVALID_SOCKET) return false;

    int opt = 1;
    ::setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg_.port);
    if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
        ::closesocket(ls);
        return false;
    }
    if (::bind(ls, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::fprintf(stderr, "[HttpServer] bind(%s:%u) failed: %d\n", cfg_.host.c_str(), cfg_.port, ::WSAGetLastError());
        ::closesocket(ls);
        return false;
    }
    if (::listen(ls, 16) != 0) {
        ::closesocket(ls);
        return false;
    }

    int alen = sizeof(addr);
    if (::getsockname(ls, reinterpret_cast<sockaddr*>(&addr), &alen) == 0) {
        bound_port_ = ntohs(addr.sin_port);
    } else {
        bound_port_ = cfg_.port;
    }

    listen_sock_ = static_cast<uintptr_t>(ls);
    running_ = true;
    std::printf("[ult_serve] Listening on http://%s:%u (pure C++20 Winsock2, ZERO Python)\n",
                cfg_.host.c_str(), bound_port_);
    std::fflush(stdout);

    while (running_) {
        SOCKET cs = ::accept(ls, nullptr, nullptr);
        if (cs == INVALID_SOCKET) {
            if (!running_) break;
            continue;
        }
        serve_client(static_cast<uintptr_t>(cs));
        ::closesocket(cs);
    }
    return true;
#else
    return false;
#endif
}

void HttpServer::stop() {
    running_ = false;
#ifdef _WIN32
    if (listen_sock_ != ~uintptr_t(0)) {
        ::closesocket(static_cast<SOCKET>(listen_sock_));
        listen_sock_ = ~uintptr_t(0);
    }
    if (wsa_init_) {
        ::WSACleanup();
        wsa_init_ = false;
    }
#endif
}

void HttpServer::serve_client(uintptr_t sock_handle) {
#ifdef _WIN32
    SOCKET s = static_cast<SOCKET>(sock_handle);
    DWORD to = static_cast<DWORD>(cfg_.recv_timeout_ms);
    ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&to), sizeof(to));

    std::string buf;
    buf.reserve(4096);
    char tmp[4096];
    size_t hdr_end = std::string::npos;

    while (hdr_end == std::string::npos) {
        const int n = ::recv(s, tmp, sizeof(tmp), 0);
        if (n <= 0) return;
        buf.append(tmp, static_cast<size_t>(n));
        hdr_end = buf.find("\r\n\r\n");
        if (hdr_end == std::string::npos && buf.size() > cfg_.max_header_bytes) {
            const std::string resp =
                "HTTP/1.1 413 Payload Too Large\r\nContent-Type: application/json\r\nContent-Length: 35\r\nConnection: close\r\n\r\n"
                "{\"error\":\"headers exceed 64 KiB\"}";
            send_all(s, resp.data(), resp.size());
            return;
        }
    }

    const std::string head = buf.substr(0, hdr_end);
    HttpRequest req;
    size_t content_len = 0;
    bool too_large = false;
    if (!parse_request_head(head, req.method, req.path, req.headers, content_len, too_large, cfg_.max_body_bytes)) {
        const int code = too_large ? 413 : 400;
        const std::string body = too_large ? "{\"error\":\"request body too large\"}" : "{\"error\":\"malformed HTTP request\"}";
        std::ostringstream oss;
        oss << "HTTP/1.1 " << code << " " << status_text(code) << "\r\n"
            << "Content-Type: application/json\r\nContent-Length: " << body.size() << "\r\nConnection: close\r\n\r\n"
            << body;
        const std::string r = oss.str();
        send_all(s, r.data(), r.size());
        return;
    }

    req.body = buf.substr(hdr_end + 4);
    while (req.body.size() < content_len) {
        const size_t need = std::min(content_len - req.body.size(), sizeof(tmp));
        const int n = ::recv(s, tmp, static_cast<int>(need), 0);
        if (n <= 0) return;
        req.body.append(tmp, static_cast<size_t>(n));
    }
    if (req.body.size() > content_len) req.body.resize(content_len);

    if (req.method == "OPTIONS") {
        const std::string resp =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: http://127.0.0.1\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Connection: close\r\n\r\n";
        send_all(s, resp.data(), resp.size());
        return;
    }

    bool sse_started = false;
    StreamWriteFn write_fn = [&](const char* data, size_t len) -> bool {
        if (!sse_started) {
            const std::string sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Access-Control-Allow-Origin: http://127.0.0.1\r\n"
                "Connection: close\r\n\r\n";
            if (!send_all(s, sse_hdr.data(), sse_hdr.size())) return false;
            sse_started = true;
        }
        return send_all(s, data, len);
    };

    HttpResponse res;
    if (handler_) {
        res = handler_(req, write_fn);
    } else {
        res.status = 404;
        res.body = "{\"error\":\"no handler\"}";
    }

    if (res.streamed || sse_started) return;

    std::ostringstream oss;
    oss << "HTTP/1.1 " << res.status << " " << status_text(res.status) << "\r\n"
        << "Content-Type: " << res.content_type << "\r\n"
        << "Access-Control-Allow-Origin: http://127.0.0.1\r\n"
        << "Content-Length: " << res.body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << res.body;
    const std::string out = oss.str();
    send_all(s, out.data(), out.size());
#else
    (void)sock_handle;
#endif
}

} /* namespace ult::server */

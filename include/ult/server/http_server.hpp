#ifndef ULT_SERVER_HTTP_SERVER_HPP
#define ULT_SERVER_HTTP_SERVER_HPP

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>

namespace ult::server {

struct HttpRequest {
    std::string method;
    std::string path;
    std::map<std::string, std::string> headers; /* lowercased keys */
    std::string body;

    std::string header(const std::string& lower_key) const {
        auto it = headers.find(lower_key);
        return (it == headers.end()) ? std::string() : it->second;
    }
};

struct HttpResponse {
    int         status = 200;
    std::string content_type = "application/json";
    std::string body;
    bool        streamed = false;
};

/* Sends raw SSE chunk bytes (returns false if client disconnected). */
using StreamWriteFn = std::function<bool(const char* data, size_t len)>;
using RouteHandler  = std::function<HttpResponse(const HttpRequest&, const StreamWriteFn&)>;

struct ServerConfig {
    std::string host = "127.0.0.1";
    uint16_t    port = 8080;
    size_t      max_header_bytes = 64u * 1024u;
    size_t      max_body_bytes   = 4u * 1024u * 1024u;
    int         recv_timeout_ms  = 30000;
};

/* Pure C++20 zero-dependency single-client loopback HTTP/1.1 + SSE server (Winsock2 on Windows).
 * Intentionally single-threaded to serialize single-GPU inference cleanly with zero lock contention;
 * bind strictly to 127.0.0.1 for local desktop/harness use. */
class HttpServer {
public:
    explicit HttpServer(ServerConfig cfg = ServerConfig{});
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    void set_handler(RouteHandler h) { handler_ = std::move(h); }
    bool start();
    /* Async-signal-safe stop request; sockets/WSA are closed on the main thread after accept loop exits. */
    void request_stop() { stop_requested_.store(true, std::memory_order_relaxed); }
    void stop();
    uint16_t bound_port() const { return bound_port_; }
    bool running() const { return running_.load(std::memory_order_relaxed); }

    /* Parses HTTP request head; exposed for unit testing. */
    static bool parse_request_head(const std::string& head, std::string& method, std::string& path,
                                   std::map<std::string, std::string>& headers, size_t& content_len,
                                   bool& too_large, size_t max_body);
    static const char* status_text(int code);

private:
    void serve_client(uintptr_t sock_handle);

    ServerConfig      cfg_;
    RouteHandler      handler_;
    uintptr_t         listen_sock_    = ~uintptr_t(0);
    uint16_t          bound_port_     = 0;
    bool              wsa_init_       = false;
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};
};

} /* namespace ult::server */

#endif /* ULT_SERVER_HTTP_SERVER_HPP */

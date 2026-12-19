#ifndef ULT_SERVER_JSON_LITE_HPP
#define ULT_SERVER_JSON_LITE_HPP

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace ult::server {

/* Minimal strict RFC-8259 JSON parser & serializer (zero external deps). */
struct JsonVal {
    enum class Kind { Null, Bool, Number, String, Array, Object };

    Kind kind = Kind::Null;
    bool b = false;
    double n = 0.0;
    std::string s;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    bool is_null()   const { return kind == Kind::Null; }
    bool is_bool()   const { return kind == Kind::Bool; }
    bool is_number() const { return kind == Kind::Number; }
    bool is_string() const { return kind == Kind::String; }
    bool is_array()  const { return kind == Kind::Array; }
    bool is_object() const { return kind == Kind::Object; }

    const JsonVal* get(const std::string& key) const {
        if (kind != Kind::Object) return nullptr;
        auto it = obj.find(key);
        return (it == obj.end()) ? nullptr : &it->second;
    }
    std::string as_string(const std::string& def = "") const { return is_string() ? s : def; }
    bool        as_bool(bool def = false) const { return is_bool() ? b : def; }
    double      as_number(double def = 0.0) const { return is_number() ? n : def; }
    int64_t     as_int(int64_t def = 0) const { return is_number() ? static_cast<int64_t>(n) : def; }
};

bool        json_parse(const std::string& text, JsonVal& out, std::string& err);
std::string json_escape_string(const std::string& s);

} /* namespace ult::server */

#endif /* ULT_SERVER_JSON_LITE_HPP */

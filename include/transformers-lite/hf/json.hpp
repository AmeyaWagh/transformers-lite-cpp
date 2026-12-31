#pragma once
#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace transformers_lite {

/**
 * @brief A value in a JSON file. Only what is needed to read the files of Hugging Face models, not a general JSON library.
 *
 *     const Json config = readJson("config.json");
 *     const int layers = config["num_hidden_layers"].asInt();
 *
 * The as...() functions throw std::bad_variant_access if the value has another type.
 */
class Json {
 public:
    using Array = std::vector<Json>;
    using Object = std::map<std::string, Json, std::less<>>;

    Json() = default; // null
    template <class T>
    explicit Json(T value) : m_value(std::move(value)) {}

    [[nodiscard]] auto isNull() const -> bool { return std::holds_alternative<std::monostate>(m_value); }
    [[nodiscard]] auto isArray() const -> bool { return std::holds_alternative<Array>(m_value); }
    [[nodiscard]] auto isTrue() const -> bool { return !isNull() && std::get<bool>(m_value); }
    [[nodiscard]] auto is(std::string_view text) const -> bool { return std::holds_alternative<std::string>(m_value) && asString() == text; }

    [[nodiscard]] auto asFloat() const -> float { return static_cast<float>(std::get<double>(m_value)); }
    [[nodiscard]] auto asInt() const -> int { return static_cast<int>(std::get<double>(m_value)); }
    [[nodiscard]] auto asSize() const -> size_t { return static_cast<size_t>(std::get<double>(m_value)); }
    [[nodiscard]] auto asString() const -> const std::string & { return std::get<std::string>(m_value); }
    [[nodiscard]] auto asArray() const -> const Array & { return std::get<Array>(m_value); }
    [[nodiscard]] auto asObject() const -> const Object & { return std::get<Object>(m_value); }

    /** @brief The value of a key, or null if there is no such key or this is not an object. */
    [[nodiscard]] auto find(std::string_view key) const & -> const Json & {
        static const Json null;
        if (const Object *object = std::get_if<Object>(&m_value); object != nullptr) {
            const auto found = object->find(key);
            return found == object->end() ? null : found->second;
        }
        return null;
    }

    /** @brief The value of a key. Throws std::runtime_error if there is no such key. */
    [[nodiscard]] auto operator[](std::string_view key) const & -> const Json & {
        const Json &value = find(key);
        if (value.isNull()) {
            throw std::runtime_error("JSON: missing '" + std::string(key) + "'");
        }
        return value;
    }

    // The result would refer to an object that is already gone, as in readJson(path)["key"].
    auto find(std::string_view key) const && -> const Json & = delete;
    auto operator[](std::string_view key) const && -> const Json & = delete;

 private:
    std::variant<std::monostate, bool, double, std::string, Array, Object> m_value;
};

namespace detail {

/** @brief Reads JSON text from start to end. Each function reads one kind of value and moves m_pos behind it. */
class JsonParser {
 public:
    explicit JsonParser(std::string text) : m_text(std::move(text)) {}

    auto parseValue() -> Json {
        switch (peek()) {
        case '{':
            return Json(parseObject());
        case '[':
            return Json(parseArray());
        case '"':
            return Json(parseString());
        case 't':
            return parseWord("true", Json(true));
        case 'f':
            return parseWord("false", Json(false));
        case 'n':
            return parseWord("null", Json());
        default:
            return Json(parseNumber());
        }
    }

 private:
    /** The next character after any whitespace. */
    auto peek() -> char {
        m_pos = m_text.find_first_not_of(" \t\r\n", m_pos);
        return m_text.at(std::min(m_pos, m_text.size())); // throws at the end of the text
    }

    auto next() -> char { return m_text.at(m_pos++); }

    void expect(char c) {
        if (peek() != c) {
            throw std::runtime_error(std::string("JSON: expected '") + c + "' at byte " + std::to_string(m_pos));
        }
        ++m_pos;
    }

    auto skipIf(char c) -> bool {
        const bool is_next = peek() == c;
        m_pos += is_next ? 1 : 0;
        return is_next;
    }

    auto parseObject() -> Json::Object {
        Json::Object object;
        expect('{');
        while (!skipIf('}')) {
            std::string key = parseString();
            expect(':');
            object.emplace(std::move(key), parseValue());
            skipIf(',');
        }
        return object;
    }

    auto parseArray() -> Json::Array {
        Json::Array array;
        expect('[');
        while (!skipIf(']')) {
            array.push_back(parseValue());
            skipIf(',');
        }
        return array;
    }

    auto parseString() -> std::string {
        std::string text;
        expect('"');
        for (char c = next(); c != '"'; c = next()) {
            if (c != '\\') {
                text += c;
                continue;
            }
            c = next();
            constexpr std::string_view kNames = "bfnrt";
            constexpr std::string_view kValues = "\b\f\n\r\t";
            if (c == 'u') { // JSON needs this only for control characters, such as "\u001b"
                const auto code = std::stoul(m_text.substr(m_pos, 4), nullptr, 16);
                m_pos += 4;
                if (code >= 0x80) {
                    throw std::runtime_error("JSON: \\u escapes are only supported for ASCII characters");
                }
                text += static_cast<char>(code);
            } else if (const size_t i = kNames.find(c); i != std::string_view::npos) {
                text += kValues[i];
            } else {
                text += c; // \" \\ and \/
            }
        }
        return text;
    }

    auto parseNumber() -> double {
        const size_t end = std::min(m_text.find_first_not_of("+-.0123456789eE", m_pos), m_text.size());
        const double value = std::stod(m_text.substr(m_pos, end - m_pos)); // throws if there is no number
        m_pos = end;
        return value;
    }

    auto parseWord(std::string_view word, Json value) -> Json {
        for (const char c : word) {
            expect(c);
        }
        return value;
    }

    std::string m_text;
    size_t m_pos = 0;
};

} // namespace detail

/** @brief The content of a file. Throws std::runtime_error if it can't be read. */
[[nodiscard]] inline auto readFile(const std::filesystem::path &path) -> std::string {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("cannot read " + path.string());
    }
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

/** @brief Read JSON text. Throws an exception if it is incomplete; doesn't find every other mistake. */
[[nodiscard]] inline auto parseJson(std::string text) -> Json {
    return detail::JsonParser(std::move(text)).parseValue();
}

/** @brief Read a JSON file. */
[[nodiscard]] inline auto readJson(const std::filesystem::path &path) -> Json {
    std::string text = readFile(path);
    try {
        return parseJson(std::move(text));
    } catch (const std::runtime_error &error) {
        throw std::runtime_error(path.string() + ": " + error.what());
    } catch (const std::exception &) {
        throw std::runtime_error(path.string() + " is incomplete or not valid JSON");
    }
}

} // namespace transformers_lite

#pragma once
// Minimal parser for arguments in the `--key value` format.
// Unknown keys and incomplete numbers are rejected, so a typo cannot change the experiment.

#include <cmath>
#include <initializer_list>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

class Args {
 public:
  Args(int argc, char** argv) {
    for (int i = 1; i < argc; i += 2) {
      const std::string key = argv[i];
      if (key.rfind("--", 0) != 0 || i + 1 >= argc) {
        throw std::runtime_error("expected `--key value`, got: " + key);
      }
      values_[key.substr(2)] = argv[i + 1];
    }
  }

  void reject_unknown(std::initializer_list<const char*> known,
                      std::initializer_list<const char*> extra = {}) const {
    for (const auto& entry : values_) {
      bool ok = false;
      for (const char* key : known) ok = ok || entry.first == key;
      for (const char* key : extra) ok = ok || entry.first == key;
      if (!ok) throw std::invalid_argument("unknown argument: --" + entry.first);
    }
  }

  std::string get(const std::string& key, const std::string& def) const {
    const auto it = values_.find(key);
    return it == values_.end() ? def : it->second;
  }
  int get_int(const std::string& key, int def) const {
    const auto it = values_.find(key);
    return it == values_.end() ? def : parse_int(it->second, key);
  }
  float get_float(const std::string& key, float def) const {
    const auto it = values_.find(key);
    return it == values_.end() ? def : parse_float(it->second, key);
  }
  // "256,128" → {256, 128}
  std::vector<int> get_int_list(const std::string& key, const std::string& def) const {
    const std::string text = get(key, def);
    if (text.empty() || text.back() == ',') throw std::invalid_argument("empty list for --" + key);
    std::vector<int> out;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) {
      if (item.empty()) throw std::invalid_argument("empty list element for --" + key);
      out.push_back(parse_int(item, key));
    }
    if (out.empty()) throw std::invalid_argument("empty list for --" + key);
    return out;
  }

 private:
  static int parse_int(const std::string& text, const std::string& key) {
    size_t pos = 0;
    int value = 0;
    try {
      value = std::stoi(text, &pos);
    } catch (const std::exception&) {
      throw std::invalid_argument("invalid integer for --" + key + ": " + text);
    }
    if (pos != text.size())
      throw std::invalid_argument("invalid integer for --" + key + ": " + text);
    return value;
  }

  static float parse_float(const std::string& text, const std::string& key) {
    size_t pos = 0;
    float value = 0.0f;
    try {
      value = std::stof(text, &pos);
    } catch (const std::exception&) {
      throw std::invalid_argument("invalid number for --" + key + ": " + text);
    }
    if (pos != text.size() || !std::isfinite(value))
      throw std::invalid_argument("invalid number for --" + key + ": " + text);
    return value;
  }

  std::map<std::string, std::string> values_;
};

#pragma once
// Minimalny parser argumentów w formacie `--klucz wartość`.
// Programy wypisują użytą konfigurację na starcie, więc literówka w kluczu jest od razu widoczna.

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
        throw std::runtime_error("oczekiwano `--klucz wartość`, dostałem: " + key);
      }
      values_[key.substr(2)] = argv[i + 1];
    }
  }

  std::string get(const std::string& key, const std::string& def) const {
    const auto it = values_.find(key);
    return it == values_.end() ? def : it->second;
  }
  int get_int(const std::string& key, int def) const {
    const auto it = values_.find(key);
    return it == values_.end() ? def : std::stoi(it->second);
  }
  float get_float(const std::string& key, float def) const {
    const auto it = values_.find(key);
    return it == values_.end() ? def : std::stof(it->second);
  }
  // "256,128" → {256, 128}
  std::vector<int> get_int_list(const std::string& key, const std::string& def) const {
    std::vector<int> out;
    std::stringstream ss(get(key, def));
    for (std::string item; std::getline(ss, item, ',');) out.push_back(std::stoi(item));
    return out;
  }

 private:
  std::map<std::string, std::string> values_;
};

#pragma once
// Zegar ścienny dla kodu CPU. steady_clock, bo jest monotoniczny
// (system_clock może skakać przy synchronizacji czasu).

#include <chrono>

class CpuTimer {
 public:
  CpuTimer() : start_(Clock::now()) {}
  void reset() { start_ = Clock::now(); }
  double seconds() const {
    return std::chrono::duration<double>(Clock::now() - start_).count();
  }

 private:
  using Clock = std::chrono::steady_clock;
  Clock::time_point start_;
};

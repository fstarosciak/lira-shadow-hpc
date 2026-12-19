#pragma once
// Wall-clock timer for CPU code. steady_clock, because it is monotonic
// (system_clock can jump during time synchronization).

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

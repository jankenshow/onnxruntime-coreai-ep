// FP32 evidence is stored in canonical little-endian logical tensor order.
#pragma once
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace coreai_validation {
enum class Mode { numeric, bits };

inline double numeric_limit(double reference, double atol, double rtol) {
  // Match the separate binary64 rounding of the Python collector even with FMA enabled.
  const volatile double scaled = rtol * std::abs(reference);
  return atol + scaled;
}

inline nlohmann::json compare_files(const std::filesystem::path& actual,
                                    const std::filesystem::path& reference, size_t count, Mode mode,
                                    double atol, double rtol) {
  static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
  if (!std::isfinite(atol) || !std::isfinite(rtol) || atol < 0 || rtol < 0 ||
      std::fegetround() != FE_TONEAREST) {
    throw std::runtime_error("invalid comparison profile or rounding mode");
  }
  if (count > SIZE_MAX / 4 || std::filesystem::file_size(actual) != count * 4 ||
      std::filesystem::file_size(reference) != count * 4) {
    throw std::runtime_error("tensor byte count mismatch");
  }

  std::ifstream a(actual, std::ios::binary), r(reference, std::ios::binary);
  if (!a || !r) {
    throw std::runtime_error("cannot open tensor");
  }
  std::array<uint32_t, 8192> abits, rbits;
  size_t failures = 0, nonfinite = 0;
  double max_ratio = 0, max_absolute_error = 0;
  bool unbounded = false;
  nlohmann::json first = nullptr;

  for (size_t offset = 0; offset < count;) {
    const size_t n = std::min(count - offset, abits.size());
    if (!a.read(reinterpret_cast<char*>(abits.data()), n * 4) ||
        !r.read(reinterpret_cast<char*>(rbits.data()), n * 4)) {
      throw std::runtime_error("short tensor read");
    }
    for (size_t i = 0; i < n; ++i) {
      const double x = std::bit_cast<float>(abits[i]), y = std::bit_cast<float>(rbits[i]);
      const bool finite = std::isfinite(x) && std::isfinite(y);
      const double delta = std::abs(x - y);
      const double limit = numeric_limit(y, atol, rtol);
      if (finite) {
        max_absolute_error = std::max(max_absolute_error, delta);
      }
      if (!finite) {
        ++nonfinite;
      } else if (limit > 0) {
        max_ratio = std::max(max_ratio, delta / limit);
      } else if (delta > 0) {
        unbounded = true;
      }
      if (!finite || (mode == Mode::bits ? abits[i] != rbits[i] : delta > limit)) {
        if (failures++ == 0) {
          first = {{"index", offset + i}, {"actual_bits", abits[i]}, {"reference_bits", rbits[i]}};
        }
      }
    }
    offset += n;
  }
  return {{"status", failures ? "fail" : "pass"},
          {"elements", count},
          {"failed_elements", failures},
          {"nonfinite_elements", nonfinite},
          {"first_failure", first},
          {"max_absolute_error", mode == Mode::bits || nonfinite
                                     ? nlohmann::json(nullptr)
                                     : nlohmann::json(max_absolute_error)},
          {"max_tolerance_ratio", mode == Mode::bits || nonfinite || unbounded
                                      ? nlohmann::json(nullptr)
                                      : nlohmann::json(max_ratio)}};
}
} // namespace coreai_validation

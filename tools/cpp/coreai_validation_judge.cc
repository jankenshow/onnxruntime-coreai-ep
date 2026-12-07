#include "ValidationCompare.h"
#include "ValidationVerdict.h"
#include <charconv>
#include <iostream>

template <class T> T number(std::string_view arg) {
  T value{};
  const auto end = arg.data() + arg.size();
  auto parsed = std::from_chars(arg.data(), end, value);
  if (parsed.ec != std::errc{} || parsed.ptr != end) {
    throw std::runtime_error("invalid numeric argument");
  }
  return value;
}

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string_view(argv[1]) == "case") {
      const auto document = nlohmann::json::parse(std::cin);
      return coreai_validation::case_verdict(document.at("expected"), document.at("evidence"));
    }
    if (argc != 7) {
      throw std::runtime_error(
          "usage: coreai_validation_judge numeric|bits COUNT ATOL RTOL ACTUAL REFERENCE");
    }
    const std::string mode = argv[1];
    if (mode != "numeric" && mode != "bits") {
      throw std::runtime_error("invalid comparison mode");
    }

    auto result = coreai_validation::compare_files(
        argv[5], argv[6], number<size_t>(argv[2]),
        mode == "bits" ? coreai_validation::Mode::bits : coreai_validation::Mode::numeric,
        number<double>(argv[3]), number<double>(argv[4]));
    std::cout << result.dump() << '\n';
    return result.at("status") == "pass" ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 2;
  }
}

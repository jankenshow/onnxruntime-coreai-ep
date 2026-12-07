#include "ValidationCompare.h"
#include <iostream>
#include <unistd.h>

int main(int argc, char** argv) {
  if (argc != 2) {
    return 2;
  }
  try {
    auto temp = (std::filesystem::temp_directory_path() / "coreai-v2-vectors-XXXXXX").string();
    if (!mkdtemp(temp.data())) {
      throw std::runtime_error("cannot create vector directory");
    }

    struct Cleanup {
      std::filesystem::path root;

      ~Cleanup() {
        std::error_code ec;
        std::filesystem::remove_all(root, ec);
      }
    } cleanup{temp};

    const auto vectors = nlohmann::json::parse(std::ifstream(argv[1]));

    for (const auto& v : vectors) {
      for (const std::string field : {"actual", "reference"}) {
        const uint32_t bits = std::stoul(v.at(field).get<std::string>(), nullptr, 16);
        std::ofstream(cleanup.root / field, std::ios::binary)
            .write(reinterpret_cast<const char*>(&bits), sizeof(bits));
      }
      for (const std::string mode : {"numeric", "bits"}) {
        const auto result = coreai_validation::compare_files(
            cleanup.root / "actual", cleanup.root / "reference", 1,
            mode == "bits" ? coreai_validation::Mode::bits : coreai_validation::Mode::numeric,
            v.at("atol"), v.at("rtol"));
        if ((result.at("status") == "pass") != v.at(mode).get<bool>()) {
          throw std::runtime_error(v.at("name"));
        }
        auto scalar = [&](const char* field) {
          return static_cast<double>(std::bit_cast<float>(
              static_cast<uint32_t>(std::stoul(v.at(field).get<std::string>(), nullptr, 16))));
        };
        double x = scalar("actual"), y = scalar("reference");
        const auto& maximum = result.at("max_absolute_error");
        if (mode == "bits" || !std::isfinite(x) || !std::isfinite(y)) {
          if (!maximum.is_null()) {
            throw std::runtime_error("unexpected absolute error");
          }
        } else if (maximum != std::abs(x - y)) {
          throw std::runtime_error("incorrect maximum absolute error");
        }
      }
    }
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}

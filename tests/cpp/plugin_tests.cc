#include <iostream>
#include <onnxruntime_cxx_api.h>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
  try {
    if (argc != 2) {
      throw std::runtime_error("plugin path required");
    }

    // Registration calls factory callbacks before any model exists. Exercise the
    // real ORT ABI here so missing required callbacks fail the default test suite.
    for (int iteration = 0; iteration < 2; ++iteration) {
      Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "coreai-plugin-test");
      const auto& api = Ort::GetApi();
      Ort::ThrowOnError(api.RegisterExecutionProviderLibrary(env, "coreai-test", argv[1]));

      struct Registration {
        const OrtApi& api;
        OrtEnv* env;

        ~Registration() {
          if (auto* status = api.UnregisterExecutionProviderLibrary(env, "coreai-test")) {
            api.ReleaseStatus(status);
          }
        }
      } registration{api, env};

      const OrtEpDevice* const* devices = nullptr;
      size_t count = 0, matches = 0;
      Ort::ThrowOnError(api.GetEpDevices(env, &devices, &count));
      Ort::SessionOptions options;
      for (size_t i = 0; i < count; ++i) {
        if (std::string(api.EpDevice_EpName(devices[i])) != "CoreAIExecutionProvider") {
          continue;
        }
        ++matches;
        Ort::ThrowOnError(api.SessionOptionsAppendExecutionProvider_V2(options, env, &devices[i], 1,
                                                                       nullptr, nullptr, 0));
      }

      if (matches != 1) {
        throw std::runtime_error("expected one Core AI host device");
      }
    }
    std::cout << "PASS: repeated registration, device enumeration, provider V2 options; ORT "
              << OrtGetApiBase()->GetVersionString() << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

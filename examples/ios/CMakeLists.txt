set(COREAI_IOS_FIXTURES "${PROJECT_SOURCE_DIR}/build/ios-fixtures/fixtures" CACHE PATH "Prepared iOS validation fixtures")
set(COREAI_IOS_ORT_FRAMEWORK "" CACHE PATH "Device slice onnxruntime.framework (optional for Core AI-only validation)")
set(COREAI_IOS_BUNDLE_ID "org.onnxruntime.coreai.validation" CACHE STRING "Validation app bundle identifier")
option(COREAI_IOS_INCREASED_MEMORY_LIMIT "Request a higher app memory limit on supported devices" OFF)
if(NOT EXISTS "${COREAI_IOS_FIXTURES}/suite.json")
  message(FATAL_ERROR "Prepare fixtures first: uv run python tools/fixtures/prepare_ios_validation.py")
endif()
add_executable(coreai_ios_validation MACOSX_BUNDLE ValidationApp.swift Validation.cc)
target_include_directories(coreai_ios_validation PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_options(coreai_ios_validation PRIVATE "$<$<COMPILE_LANGUAGE:Swift>:-parse-as-library;-I${CMAKE_CURRENT_SOURCE_DIR}/include>")
target_link_libraries(coreai_ios_validation PRIVATE coreai_runtime "-framework UIKit")
set(embedded_frameworks coreai_bridge)
if(COREAI_IOS_ORT_FRAMEWORK)
  get_filename_component(COREAI_IOS_ORT_FRAMEWORK "${COREAI_IOS_ORT_FRAMEWORK}" ABSOLUTE BASE_DIR "${PROJECT_SOURCE_DIR}")
  if(NOT EXISTS "${COREAI_IOS_ORT_FRAMEWORK}/onnxruntime")
    message(FATAL_ERROR "COREAI_IOS_ORT_FRAMEWORK must be the iOS device onnxruntime.framework slice")
  endif()
  if(EXISTS "${COREAI_IOS_ORT_FRAMEWORK}/Headers/onnxruntime_c_api.h")
    file(STRINGS "${COREAI_IOS_ORT_FRAMEWORK}/Headers/onnxruntime_c_api.h" framework_api_define REGEX "^#define ORT_API_VERSION [0-9]+")
    if(NOT framework_api_define STREQUAL COREAI_ORT_API_DEFINE)
      message(FATAL_ERROR "ORT_INCLUDE_DIR must match the ORT framework's API version")
    endif()
  endif()
  # Reject simulator/macOS binaries, including arm64 binaries for the wrong platform.
  execute_process(COMMAND xcrun otool -l -arch arm64 "${COREAI_IOS_ORT_FRAMEWORK}/onnxruntime"
    OUTPUT_VARIABLE ort_platform ERROR_VARIABLE ort_platform_error RESULT_VARIABLE ort_platform_result)
  if(NOT ort_platform_result EQUAL 0 OR NOT (ort_platform MATCHES "platform (2|IOS)[\r\n]" OR ort_platform MATCHES "LC_VERSION_MIN_IPHONEOS")
      OR ort_platform MATCHES "platform (1|7|MACOS|IOSSIMULATOR)[\r\n]")
    message(FATAL_ERROR "ORT must contain iOS device code: ${ort_platform_error}")
  endif()
  execute_process(COMMAND xcrun lipo -verify_arch arm64 "${COREAI_IOS_ORT_FRAMEWORK}/onnxruntime" RESULT_VARIABLE ort_arch_result)
  if(NOT ort_arch_result EQUAL 0)
    message(FATAL_ERROR "ORT framework does not contain arm64")
  endif()
  execute_process(COMMAND file -b "${COREAI_IOS_ORT_FRAMEWORK}/onnxruntime" OUTPUT_VARIABLE ort_binary_kind)
  if(ort_binary_kind MATCHES "dynamically linked shared library")
    add_library(coreai_ios_ort SHARED IMPORTED)
    list(APPEND embedded_frameworks "${COREAI_IOS_ORT_FRAMEWORK}")
  elseif(ort_binary_kind MATCHES "archive")
    add_library(coreai_ios_ort STATIC IMPORTED)
  else()
    message(FATAL_ERROR "Unsupported ORT framework binary: ${ort_binary_kind}")
  endif()
  set_target_properties(coreai_ios_ort PROPERTIES FRAMEWORK TRUE
    IMPORTED_LOCATION "${COREAI_IOS_ORT_FRAMEWORK}/onnxruntime")
  target_sources(coreai_ios_validation PRIVATE OrtValidation.cc)
  target_include_directories(coreai_ios_validation PRIVATE "${ORT_INCLUDE_DIR}")
  target_compile_definitions(coreai_ios_validation PRIVATE COREAI_IOS_HAS_ORT=1 ORT_API_MANUAL_INIT)
  target_link_libraries(coreai_ios_validation PRIVATE coreai_ios_ort
    "-framework Foundation" "-framework Accelerate" "-framework CoreML")
  add_dependencies(coreai_ios_validation coreai_ep)
  list(APPEND embedded_frameworks coreai_ep)
endif()
# Copy raw .aimodel directories as resources, without Xcode's model compilation step.
# Mirror raw .aimodel resources in a script phase before app signing. Replacing
# the directory in the same phase avoids stale weights and incremental-copy gaps.
add_custom_command(TARGET coreai_ios_validation POST_BUILD
  COMMAND "${CMAKE_COMMAND}" "-DFIXTURE_SOURCE=${COREAI_IOS_FIXTURES}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/CopyFixtures.cmake"
  VERBATIM)
set_target_properties(coreai_ios_validation PROPERTIES
  Swift_LANGUAGE_VERSION 6
  XCODE_ATTRIBUTE_SWIFT_VERSION 6.0
  MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/Info.plist.in"
  MACOSX_BUNDLE_GUI_IDENTIFIER "${COREAI_IOS_BUNDLE_ID}"
  MACOSX_BUNDLE_BUNDLE_NAME CoreAIValidation
  XCODE_ATTRIBUTE_PRODUCT_BUNDLE_IDENTIFIER "${COREAI_IOS_BUNDLE_ID}"
  XCODE_ATTRIBUTE_TARGETED_DEVICE_FAMILY "1,2"
  XCODE_ATTRIBUTE_CODE_SIGN_STYLE Automatic
  XCODE_ATTRIBUTE_CODE_SIGN_ENTITLEMENTS ""
  XCODE_ATTRIBUTE_CODE_SIGNING_ALLOWED YES
  XCODE_ATTRIBUTE_CODE_SIGNING_REQUIRED YES
  XCODE_ATTRIBUTE_LD_RUNPATH_SEARCH_PATHS "@executable_path/Frameworks"
  XCODE_GENERATE_SCHEME TRUE
  XCODE_EMBED_FRAMEWORKS "${embedded_frameworks}"
  XCODE_EMBED_FRAMEWORKS_CODE_SIGN_ON_COPY TRUE
  XCODE_EMBED_FRAMEWORKS_REMOVE_HEADERS_ON_COPY TRUE)
if(COREAI_IOS_INCREASED_MEMORY_LIMIT)
  set_target_properties(coreai_ios_validation PROPERTIES
    XCODE_ATTRIBUTE_CODE_SIGN_ENTITLEMENTS "${CMAKE_CURRENT_SOURCE_DIR}/Validation.entitlements")
endif()

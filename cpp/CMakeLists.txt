cmake_minimum_required(VERSION 3.16)
project(humanlike-cpp CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT SHERPA_ROOT)
  message(FATAL_ERROR "Set -DSHERPA_ROOT= to the sherpa_onnx package directory")
endif()

find_package(OpenSSL REQUIRED)
add_executable(humanlike-cpp main.cpp)
target_compile_definitions(humanlike-cpp PRIVATE _GLIBCXX_USE_CXX11_ABI=0)
target_include_directories(humanlike-cpp PRIVATE "${SHERPA_ROOT}/include")
target_link_directories(humanlike-cpp PRIVATE "${SHERPA_ROOT}/lib")
target_link_libraries(humanlike-cpp PRIVATE sherpa-onnx-cxx-api sherpa-onnx-c-api OpenSSL::SSL OpenSSL::Crypto pthread)
set_target_properties(humanlike-cpp PROPERTIES
  BUILD_RPATH "${SHERPA_ROOT}/lib"
  INSTALL_RPATH "${SHERPA_ROOT}/lib")

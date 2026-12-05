cmake_minimum_required(VERSION 3.16)
project(opalrig VERSION 0.1.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(OPALRIG_WITH_TLS "Enable stratum+ssl:// via OpenSSL" ON)
option(OPALRIG_PORTABLE "Link libstdc++, libgcc and OpenSSL statically (release packages, e.g. HiveOS)" OFF)

find_package(Threads REQUIRED)
find_package(OpenCL REQUIRED)

# ---------------------------------------------------------------------------
# Embed every kernels/*.cl file into the binary (kernels are compiled at
# runtime by the OpenCL driver, exactly like wildrig/teamredminer do).
# ---------------------------------------------------------------------------
file(GLOB OPALRIG_KERNELS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/kernels/*.cl ${CMAKE_SOURCE_DIR}/kernels/*.h)
set(EMBED_OUT ${CMAKE_BINARY_DIR}/generated/embedded_kernels.cpp)
add_custom_command(
  OUTPUT ${EMBED_OUT}
  COMMAND ${CMAKE_COMMAND} -DOUT=${EMBED_OUT} -DSRC_DIR=${CMAKE_SOURCE_DIR}/kernels
          -P ${CMAKE_SOURCE_DIR}/cmake/embed_kernels.cmake
  DEPENDS ${OPALRIG_KERNELS} ${CMAKE_SOURCE_DIR}/cmake/embed_kernels.cmake
  COMMENT "Embedding OpenCL kernels")

file(GLOB_RECURSE OPALRIG_LIB_SOURCES CONFIGURE_DEPENDS
  ${CMAKE_SOURCE_DIR}/src/core/*.cpp
  ${CMAKE_SOURCE_DIR}/src/crypto/*.cpp
  ${CMAKE_SOURCE_DIR}/src/ocl/*.cpp
  ${CMAKE_SOURCE_DIR}/src/net/*.cpp
  ${CMAKE_SOURCE_DIR}/src/miner/*.cpp
  ${CMAKE_SOURCE_DIR}/src/algos/*.cpp)

# Algorithms register themselves through static initialisers, so the library
# is an OBJECT library: nothing gets dropped by the linker.
add_library(opalrig_core OBJECT ${OPALRIG_LIB_SOURCES} ${EMBED_OUT})
target_include_directories(opalrig_core PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_compile_definitions(opalrig_core PUBLIC CL_TARGET_OPENCL_VERSION=120 OPALRIG_VERSION="${PROJECT_VERSION}")
target_link_libraries(opalrig_core PUBLIC OpenCL::OpenCL Threads::Threads)

if(OPALRIG_WITH_TLS)
  if(OPALRIG_PORTABLE)
    set(OPENSSL_USE_STATIC_LIBS TRUE)
  endif()
  find_package(OpenSSL)
  if(OpenSSL_FOUND)
    target_compile_definitions(opalrig_core PUBLIC OPALRIG_TLS=1)
    target_link_libraries(opalrig_core PUBLIC OpenSSL::SSL OpenSSL::Crypto)
    if(OPALRIG_PORTABLE)
      target_link_libraries(opalrig_core PUBLIC ${CMAKE_DL_LIBS})
    endif()
  else()
    message(WARNING "OpenSSL not found: stratum+ssl:// will be unavailable")
  endif()
endif()

if(MSVC)
  target_compile_options(opalrig_core PUBLIC /W3 /O2)
else()
  target_compile_options(opalrig_core PUBLIC -Wall -Wextra -Wno-unused-parameter)
endif()
if(WIN32)
  target_link_libraries(opalrig_core PUBLIC ws2_32)
endif()

add_executable(opalrig src/main.cpp)
target_link_libraries(opalrig PRIVATE opalrig_core)

enable_testing()
add_executable(opalrig_tests tests/test_main.cpp)
target_link_libraries(opalrig_tests PRIVATE opalrig_core)
add_test(NAME unit COMMAND opalrig_tests)

if(OPALRIG_PORTABLE AND NOT WIN32)
  # Only glibc and the system OpenCL ICD loader remain dynamic dependencies.
  target_link_options(opalrig PRIVATE -static-libstdc++ -static-libgcc)
  target_link_options(opalrig_tests PRIVATE -static-libstdc++ -static-libgcc)
endif()

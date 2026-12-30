cmake_minimum_required(VERSION 3.20)

project(
  roadnet_l1
  VERSION 4.2.0
  DESCRIPTION "L1 Macro SD Road-Network Geometric Engine (C++20)"
  LANGUAGES CXX
)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (Release, Debug, RelWithDebInfo)" FORCE)
endif()

option(ROADNET_WITH_OPENMP "Enable OpenMP multi-threading when supported by the toolchain" ON)
option(ROADNET_WITH_PARQUET "Enable optional Apache Arrow/Parquet trajectory ingestion" OFF)
option(ROADNET_BUILD_CLI "Build the roadnet_l1_cli command-line executable" ON)
option(ROADNET_BUILD_TESTS "Build the CTest verification suite" ON)
option(ROADNET_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

find_package(Threads REQUIRED)

add_library(
  roadnet_l1
  src/spatial_index.cpp
  src/refine.cpp
  src/detect.cpp
  src/clip.cpp
  src/fit.cpp
  src/network.cpp
  src/io.cpp
  src/pipeline.cpp
)
add_library(roadnet::l1 ALIAS roadnet_l1)

target_compile_features(roadnet_l1 PUBLIC cxx_std_20)
set_target_properties(
  roadnet_l1
  PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

target_include_directories(
  roadnet_l1
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(roadnet_l1 PUBLIC Threads::Threads)

function(roadnet_configure_warnings target_name)
  if(MSVC)
    target_compile_options(${target_name} PRIVATE /W4 /O2 /permissive-)
    if(ROADNET_WARNINGS_AS_ERRORS)
      target_compile_options(${target_name} PRIVATE /WX)
    endif()
  else()
    target_compile_options(${target_name} PRIVATE -O3 -Wall -Wextra -Wpedantic)
    if(ROADNET_WARNINGS_AS_ERRORS)
      target_compile_options(${target_name} PRIVATE -Werror)
    endif()
  endif()
endfunction()

roadnet_configure_warnings(roadnet_l1)

if(ROADNET_WITH_OPENMP)
  find_package(OpenMP QUIET)
  if(OpenMP_CXX_FOUND)
    message(STATUS "roadnet_l1: OpenMP found; enabling parallel crossing scan")
    target_link_libraries(roadnet_l1 PUBLIC OpenMP::OpenMP_CXX)
    target_compile_definitions(roadnet_l1 PUBLIC ROADNET_HAS_OPENMP=1)
  else()
    message(STATUS "roadnet_l1: OpenMP not found; using standard C++20 thread fallback")
  endif()
endif()

if(ROADNET_WITH_PARQUET)
  find_package(Arrow REQUIRED)
  find_package(Parquet REQUIRED)
  target_link_libraries(roadnet_l1 PUBLIC Arrow::arrow_shared Parquet::parquet_shared)
  target_compile_definitions(roadnet_l1 PUBLIC ROADNET_HAS_PARQUET=1)
endif()

if(ROADNET_BUILD_CLI)
  add_executable(roadnet_l1_cli apps/roadnet_l1_cli.cpp)
  target_link_libraries(roadnet_l1_cli PRIVATE roadnet_l1)
  roadnet_configure_warnings(roadnet_l1_cli)
endif()

if(ROADNET_BUILD_TESTS)
  enable_testing()
  add_executable(test_roadnet_l1 tests/test_roadnet_l1.cpp)
  target_link_libraries(test_roadnet_l1 PRIVATE roadnet_l1)
  roadnet_configure_warnings(test_roadnet_l1)

  add_test(NAME directional_saturation_k12 COMMAND test_roadnet_l1 directional_saturation_k12)
  add_test(NAME v42_turning_chord_and_angle_purification COMMAND test_roadnet_l1 v42_turning_chord_and_angle_purification)
  add_test(NAME rule1_corridor_split_and_rule2_huber_recenter COMMAND test_roadnet_l1 rule1_corridor_split_and_rule2_huber_recenter)
  add_test(NAME grade_separated_overpass_zero_leakage COMMAND test_roadnet_l1 grade_separated_overpass_zero_leakage)
  add_test(NAME end_to_end_corridor_and_geojson COMMAND test_roadnet_l1 end_to_end_corridor_and_geojson)
  add_test(NAME county_scale_fit_and_endpoint_lock COMMAND test_roadnet_l1 county_scale_fit_and_endpoint_lock)
endif()

cmake_minimum_required(VERSION 3.28)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()
project(peach_featherstone LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(GNUInstallDirs)

find_package(peach_math REQUIRED)

add_library(peach_featherstone INTERFACE)
add_library(peach_featherstone::peach_featherstone ALIAS peach_featherstone)

target_include_directories(peach_featherstone INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(peach_featherstone INTERFACE peach_math::peach_math)
target_compile_features(peach_featherstone INTERFACE cxx_std_20 cuda_std_20)

install(TARGETS peach_featherstone
  EXPORT peach_featherstoneTargets
)
install(DIRECTORY include/
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(EXPORT peach_featherstoneTargets
  FILE peach_featherstoneTargets.cmake
  NAMESPACE peach_featherstone::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/peach_featherstone
)
file(CONFIGURE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/peach_featherstoneConfig.cmake CONTENT [[
include(CMakeFindDependencyMacro)
find_dependency(peach_math)
include("${CMAKE_CURRENT_LIST_DIR}/peach_featherstoneTargets.cmake")
]] @ONLY)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/peach_featherstoneConfig.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/peach_featherstone
)

include(CTest)
if(BUILD_TESTING)
  find_package(GTest REQUIRED)

  add_executable(peach_featherstone_tests
      tests/rigid_body_inertia.cu

      tests/adjoint/base.cu
      tests/adjoint/joint.cu
      tests/adjoint/terrain.cu

      tests/joint.cu
      tests/terrain.cu
      tests/terrain/distance_field.cu

      tests/contact/contact.cu
      tests/contact/huntcrossley.cu
      tests/contact/adjoint/huntcrossley.cu

      tests/quadruped.cu

      tests/quadruped/adjoint/bodies.cu
      tests/quadruped/adjoint/foot.cu
      tests/quadruped/adjoint/model.cu

      tests/quadruped/bodies.cu
      tests/quadruped/foot.cu
      tests/quadruped/mass.cu
      tests/quadruped/model.cu
      tests/quadruped/models.cu
      tests/quadruped/sphere.cu
      tests/quadruped/wrench.cu
      tests/quadruped/state.cu

      tests/quadruped/models/unitree_go2.cu
  )
  target_include_directories(peach_featherstone_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_link_libraries(peach_featherstone_tests PRIVATE peach_featherstone::peach_featherstone GTest::gtest_main)

  include(GoogleTest)
  gtest_discover_tests(peach_featherstone_tests)
endif()

option(PEACH_FEATHERSTONE_VERIFICATION "Build the verification suites against MuJoCo" OFF)
if(PEACH_FEATHERSTONE_VERIFICATION)
  find_package(CUDAToolkit REQUIRED)
  add_executable(peach_featherstone_verification
    verification/featherstone/main.cu
    verification/featherstone/metadata.cu
    verification/featherstone/step.cu
    verification/featherstone/contact.cu
    verification/featherstone/flight.cu
    verification/featherstone/accuracy.cu
    verification/featherstone/energy.cu
    verification/featherstone/rollouts.cu
  )
  target_compile_definitions(peach_featherstone_verification PRIVATE
    PEACH_FEATHERSTONE_VERIFICATION_DIR="${CMAKE_CURRENT_SOURCE_DIR}/verification"
  )
  target_link_libraries(peach_featherstone_verification PRIVATE peach_featherstone::peach_featherstone CUDA::cudart)
  if(BUILD_TESTING)
    add_test(
      NAME peach_featherstone_verification_accuracy
      COMMAND peach_featherstone_verification
        --suites accuracy
        --output "${CMAKE_CURRENT_BINARY_DIR}/verification_test"
    )
  endif()
endif()

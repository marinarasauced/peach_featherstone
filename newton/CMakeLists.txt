cmake_minimum_required(VERSION 3.24)
project(newton_peach_ext LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    if(DEFINED ENV{CMAKE_CUDA_ARCHITECTURES} AND NOT "$ENV{CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
        set(CMAKE_CUDA_ARCHITECTURES "$ENV{CMAKE_CUDA_ARCHITECTURES}")
    else()
        set(CMAKE_CUDA_ARCHITECTURES "native")
    endif()
endif()

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)

set(PEACH_FEATHERSTONE_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/../include" CACHE PATH "Path to peach_featherstone/include")
if(NOT DEFINED PEACH_MATH_INCLUDE OR PEACH_MATH_INCLUDE STREQUAL "")
    if(DEFINED ENV{PEACH_MATH_INCLUDE} AND NOT "$ENV{PEACH_MATH_INCLUDE}" STREQUAL "")
        set(PEACH_MATH_INCLUDE "$ENV{PEACH_MATH_INCLUDE}" CACHE PATH "Path to peach_math/include")
    else()
        set(PEACH_MATH_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/../../peach_math/include" CACHE PATH "Path to peach_math/include")
    endif()
endif()

pybind11_add_module(newton_peach_ext MODULE
    native/bindings.cpp
    native/newton_peach.cu
)

target_include_directories(newton_peach_ext PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/native
    ${PEACH_FEATHERSTONE_INCLUDE}
    ${PEACH_MATH_INCLUDE}
)

target_compile_options(newton_peach_ext PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
)

target_link_libraries(newton_peach_ext PRIVATE CUDA::cudart)

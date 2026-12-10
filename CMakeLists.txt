cmake_minimum_required(VERSION 3.25)
project(adaptive_hgks LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
option(SAMURAI_WITH_MPI "Enable MPI (requires parallel HDF5 and Boost.MPI)" OFF)
# samurai's exported targets reference OpenMP before its config searches for it.
find_package(OpenMP REQUIRED)
find_package(samurai 0.33.0 EXACT CONFIG REQUIRED)
# Some 0.33.0 exports omit the installed include directory.
find_path(SAMURAI_INCLUDE_DIR samurai/samurai.hpp
  HINTS "${samurai_DIR}/../../include" "${samurai_DIR}/../../../include"
  REQUIRED)
add_executable(hgks_2d_samurai src/hgks_2d_samurai.cpp)
target_include_directories(hgks_2d_samurai SYSTEM PRIVATE "${SAMURAI_INCLUDE_DIR}")
target_compile_definitions(hgks_2d_samurai PRIVATE PRED_RADIUS=2 HGKS_FORCE_INLINE_KERNELS)
target_link_libraries(hgks_2d_samurai PRIVATE samurai::samurai OpenMP::OpenMP_CXX)
# Same GNU inlining parameters as the production binaries; no fast-math.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  target_compile_options(hgks_2d_samurai PRIVATE
    --param=max-inline-insns-single=2500 --param=max-inline-insns-auto=400
    --param=inline-unit-growth=250 --param=large-function-growth=600
    --param=large-function-insns=15000 --param=large-unit-insns=100000)
else()
  message(WARNING "Paper bitwise gates require the same GNU compiler as the reference binary")
endif()
install(TARGETS hgks_2d_samurai RUNTIME DESTINATION bin)

cmake_minimum_required(VERSION 3.15)
project(
    PaillierSOM 
    VERSION 0.0.1
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_subdirectory(libs/paillier)
add_subdirectory(libs/som)

add_subdirectory(pailliersom)

option(BUILD_TEST "Build tests" OFF)
if (BUILD_TEST)
    enable_testing()
    add_subdirectory(test)
endif()

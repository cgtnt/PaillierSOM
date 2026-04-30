cmake_minimum_required(VERSION 3.15)
project(
    PaillierSOM 
    VERSION 0.0.1
    LANGUAGES CXX
)

set(EXE_NAME temp)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_executable(${EXE_NAME} src/main.cpp)

find_path(GMP_INCLUDE_DIR gmpxx.h)

find_library(GMP_LIB gmp)
find_library(GMPXX_LIB gmpxx)

target_include_directories(${EXE_NAME} PRIVATE ${GMP_INCLUDE_DIR})
target_link_libraries(${EXE_NAME} PRIVATE ${GMPXX_LIB} ${GMP_LIB})

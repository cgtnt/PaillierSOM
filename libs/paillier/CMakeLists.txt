add_library(paillier STATIC
    src/paillier.cpp
    src/math_util.h
    src/math_util.cpp
    include/paillier/paillier.h
)

find_path(GMP_INCLUDE_DIR gmpxx.h)

find_library(GMP_LIB gmp)
find_library(GMPXX_LIB gmpxx)

target_include_directories(paillier PRIVATE ${GMP_INCLUDE_DIR})
target_link_libraries(paillier PRIVATE ${GMPXX_LIB} ${GMP_LIB})

target_include_directories(paillier PUBLIC include)

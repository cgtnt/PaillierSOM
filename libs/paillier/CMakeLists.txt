add_library(paillier STATIC
    include/paillier/paillier.h

    src/paillier_math_core.h
    src/utils.h
    src/utils.cpp
)
target_clangformat_setup(paillier)

find_path(GMP_INCLUDE_DIR gmpxx.h)

find_library(GMP_LIB gmp)
find_library(GMPXX_LIB gmpxx)

target_include_directories(paillier PRIVATE ${GMP_INCLUDE_DIR})
target_link_libraries(paillier PRIVATE ${GMPXX_LIB} ${GMP_LIB})

target_include_directories(paillier PUBLIC include)

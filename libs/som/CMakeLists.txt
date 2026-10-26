add_library(som STATIC
    include/som/coordinator.h
    include/som/data_host.h
    include/som/paillier_util.h
    include/som/quantization.h
    include/som/som_math.h

    src/coordinator.cpp
    src/paillier_util.cpp
    src/quantization.cpp
    src/som_math.cpp
)
target_clangformat_setup(som)

target_include_directories(som PUBLIC include)

target_link_libraries(som PUBLIC paillier)

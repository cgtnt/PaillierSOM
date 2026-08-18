add_library(som STATIC
    src/coordinator.cpp
    src/paillier_util.cpp
    src/quantization.cpp
    src/som_math.cpp
)

target_include_directories(som PUBLIC include)

target_link_libraries(som PUBLIC paillier)

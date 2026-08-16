add_library(som STATIC
    include/som/federated_som.h
    src/federated_som.cpp
)

target_include_directories(som PUBLIC include)

target_link_libraries(som PUBLIC paillier)

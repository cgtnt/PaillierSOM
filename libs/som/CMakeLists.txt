add_library(som STATIC
    include/som/encrypted_som.h
    src/encrypted_som.cpp
)

target_include_directories(som PUBLIC include)

target_link_libraries(som PUBLIC paillier)

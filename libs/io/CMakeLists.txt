add_library(io STATIC
    include/io/io_utils.h

    src/io_utils.cpp
)
target_clangformat_setup(io)

target_include_directories(io PUBLIC include)

add_executable(pailliersom 
    src/https_networking.h
    src/io.h

    src/main.cpp
    src/https_networking.cpp
    src/io.cpp
        src/configs.h
        src/logging.h
)
target_clangformat_setup(pailliersom)

include(FetchContent)

FetchContent_Declare(
        yaml-cpp
        GIT_REPOSITORY https://github.com/jbeder/yaml-cpp.git
        GIT_TAG yaml-cpp-0.9.0
)
FetchContent_MakeAvailable(yaml-cpp)

target_link_libraries(pailliersom PRIVATE yaml-cpp::yaml-cpp)

FetchContent_Declare(
    json 
    URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
)
FetchContent_MakeAvailable(json)

find_package(OpenSSL REQUIRED)
    
set(HTTPLIB_REQUIRE_OPENSSL TRUE)

FetchContent_Declare(
    httplib
    GIT_REPOSITORY https://github.com/yhirose/cpp-httplib.git
    GIT_TAG v0.52.0
)
FetchContent_MakeAvailable(httplib)

target_compile_definitions(pailliersom PRIVATE CPPHTTPLIB_OPENSSL_SUPPORT)

target_link_libraries(pailliersom PRIVATE 
    paillier
    som
    io
    nlohmann_json::nlohmann_json
    httplib::httplib
    OpenSSL::SSL
    OpenSSL::Crypto
)


# TEMP EXECUTABLES -- REMOVE BELOW THIS LINE
add_executable(client
    src/temp_client_main.cpp
    src/https_networking.cpp
    src/io.cpp
)

target_compile_definitions(client PUBLIC CPPHTTPLIB_OPENSSL_SUPPORT)
target_link_libraries(client PRIVATE 
    paillier
    som
    io
    nlohmann_json::nlohmann_json
    httplib::httplib
    OpenSSL::SSL
    OpenSSL::Crypto
)

add_executable(server
    src/temp_server_main.cpp
    src/https_networking.cpp
    src/io.cpp
)

target_compile_definitions(server PUBLIC CPPHTTPLIB_OPENSSL_SUPPORT)
target_link_libraries(server PRIVATE 
    paillier
    som
    io
    nlohmann_json::nlohmann_json
    httplib::httplib
    OpenSSL::SSL
    OpenSSL::Crypto
)

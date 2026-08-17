add_executable(pailliersom 
    src/main.cpp
    src/https_networking.cpp
    src/io.cpp
)

target_link_libraries(pailliersom PRIVATE paillier)
target_link_libraries(pailliersom PRIVATE som)
target_link_libraries(pailliersom PRIVATE io)

include(FetchContent)

FetchContent_Declare(
    json 
    URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
)
FetchContent_MakeAvailable(json)

target_link_libraries(pailliersom PRIVATE nlohmann_json::nlohmann_json)


find_package(OpenSSL REQUIRED)
    
set(HTTPLIB_REQUIRE_OPENSSL TRUE)

FetchContent_Declare(
    httplib
    GIT_REPOSITORY https://github.com/yhirose/cpp-httplib.git
    GIT_TAG v0.52.0
)
FetchContent_MakeAvailable(httplib)

target_link_libraries(pailliersom PRIVATE httplib::httplib)

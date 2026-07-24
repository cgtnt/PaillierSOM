add_executable(pailliersom src/main.cpp)

target_link_libraries(pailliersom PRIVATE paillier)
target_link_libraries(pailliersom PRIVATE som)

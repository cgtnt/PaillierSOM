cmake_minimum_required(VERSION 3.14)

include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/03597a01ee50ed33e9dfd640b249b4be3799d395.zip
)
FetchContent_MakeAvailable(googletest)

include(GoogleTest)
enable_testing()

add_executable(unit_tests
    unit/packing_policy.cc
        unit/paillier.cc
        unit/quantization_policy.cc
)

target_link_libraries(unit_tests
  PRIVATE
  GTest::gtest_main
  som
  paillier
)

gtest_discover_tests(unit_tests)


add_executable(integration_tests
        integration/training_mocked_network.cc
)

target_link_libraries(integration_tests
        PRIVATE
        GTest::gtest_main
        som
        paillier
)

gtest_discover_tests(integration_tests)
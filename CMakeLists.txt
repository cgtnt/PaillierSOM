cmake_minimum_required(VERSION 3.15)
project(
    PaillierSOM 
    VERSION 0.0.1
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_subdirectory(libs/paillier)
add_subdirectory(libs/som)
add_subdirectory(libs/io)

add_subdirectory(pailliersom)

option(BUILD_TEST "Build tests" OFF)
if (BUILD_TEST)
    enable_testing()
    add_subdirectory(test)
    file(COPY "${CMAKE_CURRENT_SOURCE_DIR}/test/data" DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/test")
endif()

option(BUILD_DOCS "Builds Doxygen docs" ON)
if (BUILD_DOCS)
    find_package(Doxygen COMPONENTS dot)

    if (DOXYGEN_FOUND)
        set(DOXYGEN_OUTPUT_DIRECTORY docs)
        set(DOXYGEN_GENERATE_HTML YES)
        set(DOXYGEN_GENERATE_LATEX NO)

        set( DOXYGEN_EXTRACT_STATIC YES )

        set(DOXYGEN_HAVE_DOT YES)
        set( DOXYGEN_CLASS_DIAGRAMS YES )
        set( DOXYGEN_CLASS_GRAPH YES )

        set( DOXYGEN_UML_LOOK YES )

        doxygen_add_docs(docs 
            src
            libs/paillier
            libs/som
            libs/io
        )
    else()
        message("Doxygen not found. Documentation has not been generated.")
    endif()
endif()

cmake_minimum_required(VERSION 3.16)
project(external_pagerank CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP)
add_executable(pagerank_external src/main.cpp)

target_compile_options(pagerank_external PRIVATE -O3 -Wall -Wextra -pedantic)
if(OpenMP_CXX_FOUND)
    target_link_libraries(pagerank_external PRIVATE OpenMP::OpenMP_CXX)
endif()

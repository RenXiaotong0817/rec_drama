cmake_minimum_required(VERSION 3.16)
project(rec_server_cpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Threads REQUIRED)

file(GLOB REC_CORE_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp)
list(REMOVE_ITEM REC_CORE_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp)

add_library(rec_core STATIC ${REC_CORE_SOURCES})
target_include_directories(rec_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(rec_core PUBLIC Threads::Threads)

add_executable(rec-server-cpp src/main.cpp)
target_link_libraries(rec-server-cpp PRIVATE rec_core)

enable_testing()
add_executable(test_core tests/test_core.cpp)
target_link_libraries(test_core PRIVATE rec_core)
add_test(NAME test_core COMMAND test_core)

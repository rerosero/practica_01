cmake_minimum_required(VERSION 3.16)

project(Practica01)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx2 -fopenmp")

find_package(fmt CONFIG REQUIRED)

add_executable(practica01 main.cpp)

target_link_libraries(practica01 PRIVATE fmt::fmt)
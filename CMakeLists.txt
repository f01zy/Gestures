cmake_minimum_required(VERSION 3.5)
project(
  gestures
  VERSION 1.0.0
  DESCRIPTION ""
  HOMEPAGE_URL ""
  LANGUAGES C
)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/$<CONFIGURATION>")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/$<CONFIGURATION>")
set(TARGET gestures)

file(GLOB SOURCE ./src/*.c)
add_executable(${TARGET} ${SOURCE})
find_package(SDL3 REQUIRED)
find_package(onnxruntime REQUIRED)

target_include_directories(${TARGET} PRIVATE 
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb
)

target_link_libraries(${TARGET} PRIVATE 
  SDL3::SDL3
  onnxruntime
)

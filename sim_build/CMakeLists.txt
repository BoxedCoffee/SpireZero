cmake_minimum_required(VERSION 3.15)

project(lightspeed_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(pybind11 CONFIG REQUIRED)

set(LIGHTSPEED_ROOT "${CMAKE_CURRENT_LIST_DIR}/../external/sts_lightspeed")

if(NOT EXISTS "${LIGHTSPEED_ROOT}/include/game/GameContext.h")
  message(FATAL_ERROR "sts_lightspeed not found at ${LIGHTSPEED_ROOT}")
endif()

file(GLOB_RECURSE STS_LIGHTSPEED_SOURCES CONFIGURE_DEPENDS
  "${LIGHTSPEED_ROOT}/src/game/*.cpp"
  "${LIGHTSPEED_ROOT}/src/combat/*.cpp"
  "${LIGHTSPEED_ROOT}/src/sim/SimHelpers.cpp"
  "${LIGHTSPEED_ROOT}/src/sim/PrintHelpers.cpp"
  "${LIGHTSPEED_ROOT}/src/sim/search/Action.cpp"
  "${LIGHTSPEED_ROOT}/src/sim/search/GameAction.cpp"
)

list(FILTER STS_LIGHTSPEED_SOURCES EXCLUDE REGEX "CombatReward\\.cpp$")

add_library(sts_lightspeed_lib STATIC ${STS_LIGHTSPEED_SOURCES})
target_sources(sts_lightspeed_lib PRIVATE "${CMAKE_CURRENT_LIST_DIR}/sts_compat.cpp")
target_sources(sts_lightspeed_lib PRIVATE "${CMAKE_CURRENT_LIST_DIR}/sts_patches/CombatReward.cpp")
target_compile_features(sts_lightspeed_lib PUBLIC cxx_std_17)
target_include_directories(sts_lightspeed_lib PUBLIC
  "${CMAKE_CURRENT_LIST_DIR}/third_party/sts_lightspeed"
  "${LIGHTSPEED_ROOT}/include"
  "${LIGHTSPEED_ROOT}/json/single_include"
)

pybind11_add_module(lightspeed_core MODULE lightspeed_core.cpp)
target_compile_features(lightspeed_core PRIVATE cxx_std_17)
target_include_directories(lightspeed_core PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/third_party/sts_lightspeed"
  "${LIGHTSPEED_ROOT}/include"
  "${LIGHTSPEED_ROOT}/json/single_include"
)
target_link_libraries(lightspeed_core PRIVATE sts_lightspeed_lib)

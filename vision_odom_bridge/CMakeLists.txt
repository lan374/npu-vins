cmake_minimum_required(VERSION 3.0.2)
project(vision_odom_bridge)

add_compile_options(-std=c++14)

find_package(catkin REQUIRED COMPONENTS
  geometry_msgs
  nav_msgs
  roscpp
  sensor_msgs
  std_msgs
)

find_package(Boost REQUIRED COMPONENTS system)
find_package(Eigen3 REQUIRED)

catkin_package(
  CATKIN_DEPENDS geometry_msgs nav_msgs roscpp sensor_msgs std_msgs
)

# MAVLink 头文件 (pymavlink mavgen 生成, v2.0) - 位于本包 third_party/
# include <mavlink/common/mavlink.h> 需要 -I 指向 third_party
set(MAVLINK_INCLUDE_DIR ${PROJECT_SOURCE_DIR}/third_party)

include_directories(
  include
  ${catkin_INCLUDE_DIRS}
  ${Boost_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
  ${MAVLINK_INCLUDE_DIR}
)

add_executable(vision_odom_bridge_node
  src/vision_odom_bridge_node.cpp
)

add_dependencies(vision_odom_bridge_node ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})

target_link_libraries(vision_odom_bridge_node
  ${catkin_LIBRARIES}
  ${Boost_LIBRARIES}
  pthread
)

install(TARGETS vision_odom_bridge_node
  RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

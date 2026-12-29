cmake_minimum_required(VERSION 3.8)
project(k1_mocap_interfaces)
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/ReferenceWindow.msg" "msg/RobotState.msg" "msg/PolicyTarget.msg" "msg/PolicyTrace.msg"
  "msg/ControllerStatus.msg" "msg/SourceStatus.msg" "srv/Control.srv" "srv/TimeSync.srv" DEPENDENCIES std_msgs)
ament_export_dependencies(rosidl_default_runtime)
ament_package()

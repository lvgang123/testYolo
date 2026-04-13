# 这个 CMake 文件为 qt_test 提供独立的 Qt Widgets + OpenCV 构建入口，
# 依赖组织方式参考 VisionPro2：直接复用现有 Qt 与 OpenCV 安装目录，
# 方便在同一台开发机上同时维护 qmake 与 CMake 两套构建方式。

cmake_minimum_required(VERSION 3.16)

project(qt_test VERSION 0.1.0 LANGUAGES CXX)

# 生成 compile_commands.json，便于 IDE 与 clangd 做跳转和补全。
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# 让 CMake 自动处理 Qt 的 MOC / UIC，避免手写额外生成步骤。
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTORCC ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# OpenCV 这里回退到 VisionPro2 原有的 4.7 依赖，只保留 ONNX Runtime 负责推理。
set(VISIONPRO_ROOT "D:/Qt_pro/Work/tool/VisionPro/VisionPro2" CACHE PATH "VisionPro2 root")
set(ORT_ROOT "${CMAKE_SOURCE_DIR}/third_party/onnxruntime-gpu/onnxruntime-win-x64-gpu-1.23.2" CACHE PATH "ONNX Runtime GPU root")

# 默认优先使用与 VisionPro2 一致的 Qt MSVC 套件，保证 OpenCV 库和 Qt ABI 保持一致。
set(QT_MSVC_ROOT "D:/soft/Qt/Qt5.12.12/5.12.12/msvc2017_64" CACHE PATH "Qt MSVC kit root")

if (NOT EXISTS "${VISIONPRO_ROOT}/Include/opencv2")
    message(FATAL_ERROR "未找到 VisionPro2 OpenCV 头文件目录: ${VISIONPRO_ROOT}/Include/opencv2")
endif()

if (NOT EXISTS "${VISIONPRO_ROOT}/Depends/opencv/opencv_world470.lib")
    message(FATAL_ERROR "未找到 VisionPro2 OpenCV Release 导入库: ${VISIONPRO_ROOT}/Depends/opencv/opencv_world470.lib")
endif()

if (NOT EXISTS "${VISIONPRO_ROOT}/Depends/opencv/opencv_world470d.lib")
    message(WARNING "未找到 VisionPro2 OpenCV Debug 导入库: ${VISIONPRO_ROOT}/Depends/opencv/opencv_world470d.lib，Debug 配置可能无法链接。")
endif()

if (NOT EXISTS "${ORT_ROOT}/include/onnxruntime_cxx_api.h")
    message(FATAL_ERROR "未找到 ONNX Runtime 头文件: ${ORT_ROOT}/include/onnxruntime_cxx_api.h")
endif()

if (NOT EXISTS "${ORT_ROOT}/lib/onnxruntime.lib")
    message(FATAL_ERROR "未找到 ONNX Runtime 导入库: ${ORT_ROOT}/lib/onnxruntime.lib")
endif()

if (EXISTS "${QT_MSVC_ROOT}/lib/cmake")
    list(PREPEND CMAKE_PREFIX_PATH "${QT_MSVC_ROOT}/lib/cmake")
endif()

find_package(Qt5 5.12 REQUIRED COMPONENTS Core Gui Widgets)

set(PROJECT_SOURCES
    main.cpp
    mainwindow.cpp
    mainwindow.h
    mainwindow.ui
    yolo_onnx_detector.cpp
    yolo_onnx_detector.h
)

add_executable(${PROJECT_NAME} WIN32
    ${PROJECT_SOURCES}
)

target_include_directories(${PROJECT_NAME} PRIVATE
    "${CMAKE_SOURCE_DIR}"
    "${CMAKE_CURRENT_BINARY_DIR}"
    "${VISIONPRO_ROOT}/Include"
    "${ORT_ROOT}/include"
)

target_link_directories(${PROJECT_NAME} PRIVATE
    "${VISIONPRO_ROOT}/Depends/opencv"
    "${ORT_ROOT}/lib"
)

target_link_libraries(${PROJECT_NAME} PRIVATE
    Qt5::Core
    Qt5::Gui
    Qt5::Widgets
    debug opencv_world470d
    optimized opencv_world470
    onnxruntime
)

set_target_properties(${PROJECT_NAME} PROPERTIES
    AUTOUIC_SEARCH_PATHS "${CMAKE_SOURCE_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG   "${CMAKE_SOURCE_DIR}/bin/Debug"
    LIBRARY_OUTPUT_DIRECTORY_DEBUG   "${CMAKE_SOURCE_DIR}/bin/Debug"
    ARCHIVE_OUTPUT_DIRECTORY_DEBUG   "${CMAKE_SOURCE_DIR}/bin/Debug"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_SOURCE_DIR}/bin/Release"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_SOURCE_DIR}/bin/Release"
    ARCHIVE_OUTPUT_DIRECTORY_RELEASE "${CMAKE_SOURCE_DIR}/bin/Release"
    VS_DEBUGGER_WORKING_DIRECTORY    "${CMAKE_SOURCE_DIR}"
)

if (MSVC)
    # 与 VisionPro2 保持一致，让源码中的中文注释和字符串按 UTF-8 解释。
    target_compile_options(${PROJECT_NAME} PRIVATE /utf-8)
endif()

message(STATUS "VISIONPRO_ROOT = ${VISIONPRO_ROOT}")
message(STATUS "ORT_ROOT      = ${ORT_ROOT}")
message(STATUS "QT_MSVC_ROOT  = ${QT_MSVC_ROOT}")

if (WIN32)
    # 把 ORT / OpenCV DLL 复制到输出目录，避免直接运行 exe 时依赖搜索路径不完整。
    add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ORT_ROOT}/lib/onnxruntime.dll"
            "$<TARGET_FILE_DIR:${PROJECT_NAME}>/onnxruntime.dll"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ORT_ROOT}/lib/onnxruntime_providers_shared.dll"
            "$<TARGET_FILE_DIR:${PROJECT_NAME}>/onnxruntime_providers_shared.dll"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ORT_ROOT}/lib/onnxruntime_providers_cuda.dll"
            "$<TARGET_FILE_DIR:${PROJECT_NAME}>/onnxruntime_providers_cuda.dll"
    )
    if (EXISTS "${VISIONPRO_ROOT}/build/Bin/x64/Release/opencv_world470.dll")
        add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${VISIONPRO_ROOT}/build/Bin/x64/Release/opencv_world470.dll"
                "$<TARGET_FILE_DIR:${PROJECT_NAME}>/opencv_world470.dll"
        )
    endif()
endif()

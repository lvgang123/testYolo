QT += core gui widgets

TEMPLATE = app
TARGET = qt_test

CONFIG += c++17
DEFINES += QT_DEPRECATED_WARNINGS

# OpenCV 这里回退到 VisionPro2 自带的 4.7 依赖，模型推理由 ONNX Runtime 负责。
VISIONPRO_ROOT = D:/Qt_pro/Work/tool/VisionPro/VisionPro2
ORT_ROOT = $$PWD/third_party/onnxruntime-gpu/onnxruntime-win-x64-gpu-1.23.2

SOURCES += \
    main.cpp \
    mainwindow.cpp \
    yolo_onnx_detector.cpp

HEADERS += \
    mainwindow.h \
    yolo_onnx_detector.h

FORMS += \
    mainwindow.ui

INCLUDEPATH += \
    $$VISIONPRO_ROOT/Include \
    $$ORT_ROOT/include

CONFIG(debug, debug|release) {
    LIBS += -L$$VISIONPRO_ROOT/Depends/opencv -lopencv_world470d
    LIBS += -L$$ORT_ROOT/lib -lonnxruntime
    DESTDIR = $$PWD/bin/Debug
} else {
    LIBS += -L$$VISIONPRO_ROOT/Depends/opencv -lopencv_world470
    LIBS += -L$$ORT_ROOT/lib -lonnxruntime
    DESTDIR = $$PWD/bin/Release
}

MOC_DIR = $$PWD/build/moc
RCC_DIR = $$PWD/build/rcc
UI_DIR = $$PWD/build/ui
OBJECTS_DIR = $$PWD/build/obj

win32:msvc {
    # 与 VisionPro2 保持一致，让源码中的中文注释和字符串按 UTF-8 解释。
    QMAKE_CFLAGS += /utf-8
    QMAKE_CXXFLAGS += /utf-8
}

win32 {
    # 运行期必须把 ORT / OpenCV DLL 放到输出目录，否则双击 exe 时会因找不到依赖而失败。
    QMAKE_POST_LINK += $$quote(cmd /c copy /Y \"$$replace(ORT_ROOT,/,\\)\\lib\\onnxruntime.dll\" \"$$replace(DESTDIR,/,\\)\\\") $$escape_expand(\\n\\t)
    QMAKE_POST_LINK += $$quote(cmd /c copy /Y \"$$replace(ORT_ROOT,/,\\)\\lib\\onnxruntime_providers_shared.dll\" \"$$replace(DESTDIR,/,\\)\\\") $$escape_expand(\\n\\t)
    QMAKE_POST_LINK += $$quote(cmd /c copy /Y \"$$replace(ORT_ROOT,/,\\)\\lib\\onnxruntime_providers_cuda.dll\" \"$$replace(DESTDIR,/,\\)\\\") $$escape_expand(\\n\\t)
    exists($$VISIONPRO_ROOT/build/Bin/x64/Release/opencv_world470.dll) {
        QMAKE_POST_LINK += $$quote(cmd /c copy /Y \"$$replace(VISIONPRO_ROOT,/,\\)\\build\\Bin\\x64\\Release\\opencv_world470.dll\" \"$$replace(DESTDIR,/,\\)\\\") $$escape_expand(\\n\\t)
    }
}

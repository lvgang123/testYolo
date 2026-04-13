# Qt YOLO ONNX Demo

这个目录是一个独立的 Qt Widgets + C++ 演示工程，用来加载 `D:\lv\yolo\exp-6.onnx`，通过 `ONNX Runtime C++` 做目标检测，并用 OpenCV 负责图像读取、绘制和界面显示。

## 工程说明

- 工程文件：`qt_test.pro`
- 推理后端：`ONNX Runtime C++`
- 默认模型：`D:/lv/yolo/exp-6.onnx`
- 默认测试图：`D:/Qt_pro/Work/tool/VisionPro/VisionPro2/build/Bin/x64/Release/data/img/pcb/00.jpg`
- 默认类别名：`mark1`、`test`

> 说明：当前 `exp-6.onnx` 已基于 `exp-6.pt` 重新导出为 `opset=12` 版本，方便 OpenCV 侧继续尝试加载。

## 依赖来源

本 demo 当前使用 `VisionPro2` 自带的 OpenCV 4.7 SDK：

- `D:/Qt_pro/Work/tool/VisionPro/VisionPro2/Include`
- `D:/Qt_pro/Work/tool/VisionPro/VisionPro2/Depends/opencv/opencv_world470.lib`
- `D:/Qt_pro/Work/tool/VisionPro/VisionPro2/Depends/opencv/opencv_world470d.lib`

因为当前工程的模型推理已经切到 `ONNX Runtime C++`，所以 OpenCV 这里只负责图像读取、缩放、绘制与界面显示，不再承担 ONNX 解析。

同时工程也会使用：

- `D:/lv/yolo/qt_test/third_party/onnxruntime/onnxruntime-win-x64-1.23.2/include`
- `D:/lv/yolo/qt_test/third_party/onnxruntime/onnxruntime-win-x64-1.23.2/lib/onnxruntime.lib`

## 运行步骤

1. 用 Qt Creator 打开 `qt_test.pro`。
2. 选择与 `VisionPro2` 一致的 MSVC + Qt Kit。
3. 编译并运行程序。
4. 在界面中确认模型路径、图片路径、`conf`、`iou` 参数。
5. 点击“加载模型”，再点击“开始推理”。

## CMake 构建

当前目录已补充 `CMakeLists.txt`，默认会使用：

- `D:/soft/Qt/Qt5.12.12/5.12.12/msvc2017_64`
- `D:/Qt_pro/Work/tool/VisionPro/VisionPro2`

推荐在 Developer Command Prompt 或已加载 VS 编译环境的终端中执行：

```powershell
cmake -S . -B build/cmake -G "Visual Studio 17 2022" -A x64
cmake --build build/cmake --config Release
```

当前工程已在本机用以下组合验证通过 `CMake configure + Release build`：

- `CMake`: `D:/soft/CMake/bin/cmake.exe`
- `Generator`: `Visual Studio 17 2022`
- `Qt`: `D:/soft/Qt/Qt5.12.12/5.12.12/msvc2017_64`
- 输出程序：`D:/lv/yolo/qt_test/bin/Release/qt_test.exe`

如果你的 Qt 或 OpenCV 路径不同，可以在配置时覆盖：

```powershell
cmake -S . -B build/cmake -G "Visual Studio 17 2022" -A x64 `
  -DQT_MSVC_ROOT="D:/soft/Qt/Qt5.12.12/5.12.12/msvc2017_64" `
  -DVISIONPRO_ROOT="D:/Qt_pro/Work/tool/VisionPro/VisionPro2"
```

## 界面功能

- 左侧显示原图。
- 右侧显示叠加检测框后的结果图。
- 下方日志区显示类别名、类别 id、置信度和 `xyxy` 坐标。

## 兼容性说明

当前代码按 Ultralytics 导出的 YOLO 检测模型格式实现了解码，并兼容常见的 `[1,C,N]` / `[1,N,C]` 输出排布。

如果点击“加载模型”时提示 OpenCV 无法解析 ONNX，或者程序虽然能加载模型但框位明显异常，通常不是 Qt 界面问题，而是该 `ONNX` 导出图与 OpenCV DNN 的兼容性不足。此时建议从 `exp-6.pt` 重新导出一份更适合 OpenCV 的模型，例如：

```python
from ultralytics import YOLO

model = YOLO(r"D:\lv\yolo\exp-6.pt")
model.export(
    format="onnx",
    imgsz=1280,
    opset=12,
    simplify=False,
    dynamic=False,
)
```

重新导出后，再把界面中的模型路径切到新的 `.onnx` 文件即可。

## OpenCV 4.7 运行时

如果程序编译通过但运行时报缺少 `opencv_world470.dll` 或 `onnxruntime.dll`，说明运行时 DLL 没有进入可执行文件搜索路径，还需要把对应文件放到以下任一位置：

- `D:/Qt_pro/Work/tool/VisionPro/VisionPro2/build/Bin/x64/Release`
- `D:/lv/yolo/qt_test/bin/Release`

## 当前验证结论

- `exp-6.pt` 与 `exp-6.onnx` 的类别名一致，均为 `mark1` / `test`。
- 按当前工程里的坐标回算逻辑，`onnxruntime` 原始输出已经能复现 Python 脚本的 3 个检测框。
- 当前工程中的 OpenCV 支持已回退到 `VisionPro2` 自带的 4.7 版本。
- 当前工程已切换到 `ONNX Runtime C++` 推理后端，不再依赖 `OpenCV DNN` 去直接解析当前 YOLO ONNX。

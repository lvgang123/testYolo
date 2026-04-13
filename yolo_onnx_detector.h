// 这个文件封装 ONNX Runtime 版 YOLO ONNX 推理入口，
// 负责把模型加载、输出解码和可视化绘制集中到一个类里，
// 避免界面层同时处理算法细节与坐标换算。

#ifndef YOLO_ONNX_DETECTOR_H
#define YOLO_ONNX_DETECTOR_H

#include <opencv2/core.hpp>
#include <onnxruntime_cxx_api.h>

#include <string>
#include <memory>
#include <vector>

enum class InferenceDevice
{
    Cpu,
    Cuda
};

struct Detection
{
    int classId = -1;
    std::string className;
    float confidence = 0.0F;
    cv::Rect box;
};

class YoloOnnxDetector
{
public:
    // 构造检测器并写入默认输入尺寸，便于直接匹配当前模型的导出参数。
    YoloOnnxDetector();

    // 加载 ONNX 模型，并保存类别名列表供后处理和界面展示复用。
    bool loadModel(const std::string &modelPath,
                   const std::vector<std::string> &classNames,
                   InferenceDevice device);

    // 返回当前是否已有可用网络，界面层可据此决定是否允许推理。
    bool isModelLoaded() const;

    // 返回最近一次加载或推理失败的原因，便于界面直接提示用户。
    const std::string &lastError() const;

    // 返回当前已加载的模型路径，避免界面和算法层各自保存一份状态。
    const std::string &modelPath() const;

    // 返回最近一次推理耗时（毫秒），供界面日志展示性能信息。
    double lastInferenceMs() const;

    // 返回最近一次加载时请求的设备类型，界面层可据此判断是否需要重新建会话。
    InferenceDevice requestedDevice() const;

    // 返回当前会话实际使用的执行后端，便于在日志中区分 GPU 成功与 CPU 回退。
    const std::string &activeExecutionProvider() const;

    // 对单张图片执行检测，并可选输出一张已经叠加检测框的可视化图。
    std::vector<Detection> infer(const cv::Mat &image,
                                 float confThreshold,
                                 float iouThreshold,
                                 cv::Mat *visualizedImage);

private:
    // 把类别编号转换成人可读文本；未提供映射时退化为数字字符串。
    std::string resolveClassName(int classId) const;

    // 从 ONNX Runtime 的原始输出张量中解析检测框，并统一做坐标还原。
    std::vector<Detection> decodeOutputs(const float *outputData,
                                         std::size_t outputCount,
                                         const std::vector<int64_t> &outputShape,
                                         const cv::Size &originalSize,
                                         float scale,
                                         int padLeft,
                                         int padTop,
                                         float confThreshold) const;

    // 在原图上绘制类别与置信度，供界面层直接显示推理结果。
    cv::Mat drawDetections(const cv::Mat &image, const std::vector<Detection> &detections) const;

private:
    // ORT 环境在进程内可复用，这里做成成员避免每次推理都重新初始化。
    Ort::Env env_;
    std::unique_ptr<Ort::Session> session_;
    cv::Size inputSize_;
    std::vector<std::string> classNames_;
    std::string inputName_;
    std::vector<std::string> outputNames_;
    std::string lastError_;
    std::string modelPath_;
    std::string activeExecutionProvider_ = "CPUExecutionProvider";
    double lastInferenceMs_ = 0.0;
    InferenceDevice requestedDevice_ = InferenceDevice::Cpu;
    bool isLoaded_ = false;
};

#endif // YOLO_ONNX_DETECTOR_H

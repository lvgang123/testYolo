// 这个文件实现 ONNX Runtime 版 YOLO ONNX 推理细节，
// 包括 letterbox 预处理、输出张量解析与结果绘制，
// 让主窗口只关心“加载模型、传入图片、拿到结果”这条主流程。

#include "yolo_onnx_detector.h"

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace
{
struct LetterBoxInfo
{
    float scale = 1.0F;
    int padLeft = 0;
    int padTop = 0;
};

// 当前工程中的模型路径为 ASCII，可直接按字节扩成宽字符供 Windows 版 ORT Session 使用。
std::wstring toWidePath(const std::string &path)
{
    return std::wstring(path.begin(), path.end());
}

// 按 YOLO 常见做法把原图等比缩放到目标尺寸，并记录缩放和补边参数以便回算坐标。
cv::Mat letterBoxImage(const cv::Mat &image, const cv::Size &targetSize, LetterBoxInfo &info)
{
    const float scaleX = static_cast<float>(targetSize.width) / static_cast<float>(image.cols);
    const float scaleY = static_cast<float>(targetSize.height) / static_cast<float>(image.rows);
    info.scale = std::min(scaleX, scaleY);

    const int resizedWidth = static_cast<int>(std::round(image.cols * info.scale));
    const int resizedHeight = static_cast<int>(std::round(image.rows * info.scale));
    info.padLeft = (targetSize.width - resizedWidth) / 2;
    info.padTop = (targetSize.height - resizedHeight) / 2;

    cv::Mat resized;
    cv::resize(image, resized, cv::Size(resizedWidth, resizedHeight));

    cv::Mat canvas(targetSize, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(canvas(cv::Rect(info.padLeft, info.padTop, resizedWidth, resizedHeight)));
    return canvas;
}

// ORT 输出可能是 [1,N,6]、[1,6,N] 或 [N,6]，这里统一成逐行一条预测的二维矩阵。
cv::Mat normalizePredictionMat(const float *outputData, const std::vector<int64_t> &outputShape)
{
    if (outputData == nullptr || outputShape.empty()) {
        return cv::Mat();
    }

    if (outputShape.size() == 2) {
        return cv::Mat(static_cast<int>(outputShape[0]),
                       static_cast<int>(outputShape[1]),
                       CV_32F,
                       const_cast<float *>(outputData)).clone();
    }

    if (outputShape.size() != 3) {
        throw std::runtime_error("暂不支持当前 ONNX 输出维度。");
    }

    const int dim1 = static_cast<int>(outputShape[1]);
    const int dim2 = static_cast<int>(outputShape[2]);
    cv::Mat view(dim1, dim2, CV_32F, const_cast<float *>(outputData));

    if (dim1 <= dim2) {
        cv::Mat transposed;
        cv::transpose(view, transposed);
        return transposed;
    }

    return view.clone();
}

// 把浮点坐标压回原图范围，避免绘制与裁剪时越界。
cv::Rect clampRect(float left, float top, float right, float bottom, const cv::Size &imageSize)
{
    left = std::clamp(left, 0.0F, static_cast<float>(imageSize.width - 1));
    top = std::clamp(top, 0.0F, static_cast<float>(imageSize.height - 1));
    right = std::clamp(right, 0.0F, static_cast<float>(imageSize.width - 1));
    bottom = std::clamp(bottom, 0.0F, static_cast<float>(imageSize.height - 1));

    const int x = static_cast<int>(std::floor(left));
    const int y = static_cast<int>(std::floor(top));
    const int width = std::max(1, static_cast<int>(std::ceil(right - left)));
    const int height = std::max(1, static_cast<int>(std::ceil(bottom - top)));
    return cv::Rect(x, y, width, height);
}

// ORT 输入要求 NCHW float32，这里把 RGB 图像按通道连续方式展开成 1x3xHxW。
std::vector<float> buildInputTensorValues(const cv::Mat &rgbImage)
{
    const int channels = rgbImage.channels();
    const int rows = rgbImage.rows;
    const int cols = rgbImage.cols;
    std::vector<float> inputValues(static_cast<std::size_t>(channels * rows * cols));

    for (int channel = 0; channel < channels; ++channel) {
        float *dst = inputValues.data() + (static_cast<std::size_t>(channel) * rows * cols);
        for (int row = 0; row < rows; ++row) {
            const cv::Vec3f *srcRow = rgbImage.ptr<cv::Vec3f>(row);
            for (int col = 0; col < cols; ++col) {
                dst[row * cols + col] = srcRow[col][channel];
            }
        }
    }

    return inputValues;
}
} // namespace

YoloOnnxDetector::YoloOnnxDetector()
    : env_(ORT_LOGGING_LEVEL_WARNING, "qt_test")
    , inputSize_(640, 640)
{
}

bool YoloOnnxDetector::loadModel(const std::string &modelPath,
                                const std::vector<std::string> &classNames,
                                InferenceDevice device)
{
    lastError_.clear();

    try {
        std::wstring widePath = toWidePath(modelPath);
        session_.reset();
        requestedDevice_ = device;
        activeExecutionProvider_ = "CPUExecutionProvider";

        auto makeSessionOptions = []() {
            Ort::SessionOptions options;
            options.SetIntraOpNumThreads(1);
            options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
            return options;
        };

        std::string cudaFallbackReason;
        if (device == InferenceDevice::Cuda) {
            try {
                Ort::SessionOptions cudaOptions = makeSessionOptions();
                OrtCUDAProviderOptions cudaProviderOptions{};
                cudaProviderOptions.device_id = 0;
                cudaProviderOptions.do_copy_in_default_stream = 1;
                cudaOptions.AppendExecutionProvider_CUDA(cudaProviderOptions);
                session_ = std::make_unique<Ort::Session>(env_, widePath.c_str(), cudaOptions);
                activeExecutionProvider_ = "CUDAExecutionProvider";
            } catch (const Ort::Exception &ex) {
                // GPU 初始化失败时自动回退 CPU，避免用户只因本机少 CUDA/cuDNN 运行库而完全无法推理。
                cudaFallbackReason = ex.what();
                session_.reset();
            }
        }

        if (!session_) {
            Ort::SessionOptions cpuOptions = makeSessionOptions();
            session_ = std::make_unique<Ort::Session>(env_, widePath.c_str(), cpuOptions);
            if (device == InferenceDevice::Cuda && !cudaFallbackReason.empty()) {
                activeExecutionProvider_ = "CPUExecutionProvider (CUDA fallback)";
            } else {
                activeExecutionProvider_ = "CPUExecutionProvider";
            }
        }

        Ort::AllocatorWithDefaultOptions allocator;
        Ort::AllocatedStringPtr inputName = session_->GetInputNameAllocated(0, allocator);
        inputName_ = inputName.get();

        outputNames_.clear();
        const std::size_t outputCount = session_->GetOutputCount();
        outputNames_.reserve(outputCount);
        for (std::size_t index = 0; index < outputCount; ++index) {
            Ort::AllocatedStringPtr outputName = session_->GetOutputNameAllocated(index, allocator);
            outputNames_.push_back(outputName.get());
        }

        std::vector<int64_t> inputShape = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (inputShape.size() >= 4 && inputShape[2] > 0 && inputShape[3] > 0) {
            // ONNX 输入通常是 NCHW，第三、四维分别对应模型的高和宽。
            inputSize_ = cv::Size(static_cast<int>(inputShape[3]), static_cast<int>(inputShape[2]));
        }

        classNames_ = classNames;
        modelPath_ = modelPath;
        isLoaded_ = true;
        if (device == InferenceDevice::Cuda && activeExecutionProvider_ != "CUDAExecutionProvider") {
            lastError_ = "CUDAExecutionProvider 初始化失败，已自动回退到 CPU。\n"
                "若需真正启用 GPU，请确认本机已安装与 ONNX Runtime GPU 匹配的 CUDA/cuDNN 运行库。";
        }
        return true;
    } catch (const Ort::Exception &ex) {
        isLoaded_ = false;
        modelPath_.clear();
        session_.reset();
        inputName_.clear();
        outputNames_.clear();
        std::ostringstream oss;
        oss << "ONNX Runtime 无法加载该 ONNX 模型: " << ex.what();
        lastError_ = oss.str();
        return false;
    }
}

bool YoloOnnxDetector::isModelLoaded() const
{
    return isLoaded_;
}

double YoloOnnxDetector::lastInferenceMs() const
{
    return lastInferenceMs_;
}

InferenceDevice YoloOnnxDetector::requestedDevice() const
{
    return requestedDevice_;
}

const std::string &YoloOnnxDetector::activeExecutionProvider() const
{
    return activeExecutionProvider_;
}

const std::string &YoloOnnxDetector::lastError() const
{
    return lastError_;
}

const std::string &YoloOnnxDetector::modelPath() const
{
    return modelPath_;
}

std::vector<Detection> YoloOnnxDetector::infer(const cv::Mat &image,
                                               float confThreshold,
                                               float iouThreshold,
                                               cv::Mat *visualizedImage)
{
    lastError_.clear();
    (void)iouThreshold;
    lastInferenceMs_ = 0.0;

    if (!isLoaded_) {
        lastError_ = "模型尚未加载。";
        return {};
    }
    if (image.empty()) {
        lastError_ = "输入图片为空。";
        return {};
    }

    try {
        const auto startTime = std::chrono::steady_clock::now();
        LetterBoxInfo info;
        cv::Mat letterboxed = letterBoxImage(image, inputSize_, info);
        cv::Mat rgbImage;
        cv::cvtColor(letterboxed, rgbImage, cv::COLOR_BGR2RGB);
        rgbImage.convertTo(rgbImage, CV_32FC3, 1.0 / 255.0);
        std::vector<float> inputValues = buildInputTensorValues(rgbImage);

        const std::array<int64_t, 4> inputShape{
            1,
            3,
            static_cast<int64_t>(inputSize_.height),
            static_cast<int64_t>(inputSize_.width)
        };

        Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value inputTensor = Ort::Value::CreateTensor<float>(memoryInfo,
                                                                 inputValues.data(),
                                                                 inputValues.size(),
                                                                 inputShape.data(),
                                                                 inputShape.size());

        std::vector<const char *> outputNames;
        outputNames.reserve(outputNames_.size());
        for (const std::string &name : outputNames_) {
            outputNames.push_back(name.c_str());
        }

        const char *inputNames[] = {inputName_.c_str()};
        std::vector<Ort::Value> outputTensors = session_->Run(Ort::RunOptions{nullptr},
                                                              inputNames,
                                                              &inputTensor,
                                                              1,
                                                              outputNames.data(),
                                                              outputNames.size());
        if (outputTensors.empty() || !outputTensors.front().IsTensor()) {
            throw std::runtime_error("ONNX Runtime 未返回有效张量。");
        }

        Ort::Value &outputTensor = outputTensors.front();
        std::vector<int64_t> outputShape = outputTensor.GetTensorTypeAndShapeInfo().GetShape();
        float *outputData = outputTensor.GetTensorMutableData<float>();
        const std::size_t outputCount = outputTensor.GetTensorTypeAndShapeInfo().GetElementCount();

        std::vector<Detection> detections = decodeOutputs(outputData,
                                                          outputCount,
                                                          outputShape,
                                                          image.size(),
                                                          info.scale,
                                                          info.padLeft,
                                                          info.padTop,
                                                          confThreshold);
        const auto endTime = std::chrono::steady_clock::now();
        lastInferenceMs_ = std::chrono::duration<double, std::milli>(endTime - startTime).count();

        if (visualizedImage != nullptr) {
            *visualizedImage = drawDetections(image, detections);
        }
        return detections;
    } catch (const std::exception &ex) {
        lastError_ = std::string("推理失败: ") + ex.what();
        return {};
    }
}

std::string YoloOnnxDetector::resolveClassName(int classId) const
{
    if (classId >= 0 && classId < static_cast<int>(classNames_.size())) {
        return classNames_[classId];
    }
    return std::to_string(classId);
}

std::vector<Detection> YoloOnnxDetector::decodeOutputs(const float *outputData,
                                                       std::size_t outputCount,
                                                       const std::vector<int64_t> &outputShape,
                                                       const cv::Size &originalSize,
                                                       float scale,
                                                       int padLeft,
                                                       int padTop,
                                                       float confThreshold) const
{
    (void)outputCount;
    if (outputData == nullptr || outputCount == 0) {
        throw std::runtime_error("网络未返回任何输出张量。");
    }

    cv::Mat predictions = normalizePredictionMat(outputData, outputShape);
    if (predictions.empty() || predictions.cols < 6) {
        throw std::runtime_error("输出张量列数异常，无法解析检测框。");
    }

    // 部分 Ultralytics ONNX 导出会直接输出 top-K 检测结果，格式通常是
    // [x1, y1, x2, y2, score, classId]；这时不应再把后两列当作分类分数重新做一次 argmax。
    const bool isEndToEndDetections = predictions.cols == 6 && predictions.rows <= 1000;
    if (isEndToEndDetections) {
        std::vector<Detection> detections;
        for (int rowIndex = 0; rowIndex < predictions.rows; ++rowIndex) {
            const float *row = predictions.ptr<float>(rowIndex);
            const float confidence = row[4];
            if (confidence < confThreshold) {
                continue;
            }

            const int classId = static_cast<int>(std::round(row[5]));
            const float left = (row[0] - static_cast<float>(padLeft)) / scale;
            const float top = (row[1] - static_cast<float>(padTop)) / scale;
            const float right = (row[2] - static_cast<float>(padLeft)) / scale;
            const float bottom = (row[3] - static_cast<float>(padTop)) / scale;

            Detection detection;
            detection.classId = classId;
            detection.className = resolveClassName(classId);
            detection.confidence = confidence;
            detection.box = clampRect(left, top, right, bottom, originalSize);
            detections.push_back(detection);
        }
        std::sort(detections.begin(), detections.end(), [](const Detection &left, const Detection &right) {
            return left.confidence > right.confidence;
        });
        return detections;
    }

    const bool hasObjectness = !classNames_.empty()
        ? predictions.cols == static_cast<int>(classNames_.size()) + 5
        : false;
    const int classStart = hasObjectness ? 5 : 4;
    const int classCount = predictions.cols - classStart;
    if (classCount <= 0) {
        throw std::runtime_error("输出张量中未找到类别分数。");
    }

    std::vector<int> classIds;
    std::vector<float> confidences;
    std::vector<cv::Rect> boxes;

    for (int rowIndex = 0; rowIndex < predictions.rows; ++rowIndex) {
        const float *row = predictions.ptr<float>(rowIndex);
        const float centerX = row[0];
        const float centerY = row[1];
        const float width = row[2];
        const float height = row[3];

        float objectness = 1.0F;
        if (hasObjectness) {
            objectness = row[4];
            if (objectness < confThreshold) {
                continue;
            }
        }

        int bestClassId = 0;
        float bestClassScore = row[classStart];
        for (int classIndex = 1; classIndex < classCount; ++classIndex) {
            const float score = row[classStart + classIndex];
            if (score > bestClassScore) {
                bestClassScore = score;
                bestClassId = classIndex;
            }
        }

        const float confidence = hasObjectness ? (objectness * bestClassScore) : bestClassScore;
        if (confidence < confThreshold) {
            continue;
        }

        // YOLO 输出是基于 letterbox 后输入图的中心点宽高，这里要减去补边再缩回原图坐标。
        const float left = (centerX - (width * 0.5F) - static_cast<float>(padLeft)) / scale;
        const float top = (centerY - (height * 0.5F) - static_cast<float>(padTop)) / scale;
        const float right = (centerX + (width * 0.5F) - static_cast<float>(padLeft)) / scale;
        const float bottom = (centerY + (height * 0.5F) - static_cast<float>(padTop)) / scale;

        classIds.push_back(bestClassId);
        confidences.push_back(confidence);
        boxes.push_back(clampRect(left, top, right, bottom, originalSize));
    }

    std::vector<int> keptIndices;
    cv::dnn::NMSBoxes(boxes, confidences, confThreshold, 0.45F, keptIndices);

    std::vector<Detection> detections;
    detections.reserve(keptIndices.size());
    for (int index : keptIndices) {
        Detection detection;
        detection.classId = classIds[index];
        detection.className = resolveClassName(classIds[index]);
        detection.confidence = confidences[index];
        detection.box = boxes[index];
        detections.push_back(detection);
    }

    std::sort(detections.begin(), detections.end(), [](const Detection &left, const Detection &right) {
        return left.confidence > right.confidence;
    });
    return detections;
}

cv::Mat YoloOnnxDetector::drawDetections(const cv::Mat &image, const std::vector<Detection> &detections) const
{
    cv::Mat visualized = image.clone();

    for (const Detection &detection : detections) {
        cv::rectangle(visualized, detection.box, cv::Scalar(0, 255, 0), 2);

        std::ostringstream oss;
        oss << detection.className << " " << std::fixed << std::setprecision(3) << detection.confidence;
        const std::string label = oss.str();

        int baseline = 0;
        const cv::Size textSize = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.6, 1, &baseline);
        const int textLeft = detection.box.x;
        const int textTop = std::max(0, detection.box.y - textSize.height - 6);
        const cv::Rect bgRect(textLeft,
                              textTop,
                              textSize.width + 8,
                              textSize.height + baseline + 8);
        cv::rectangle(visualized, bgRect, cv::Scalar(0, 255, 0), cv::FILLED);
        cv::putText(visualized,
                    label,
                    cv::Point(textLeft + 4, textTop + textSize.height + 1),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.6,
                    cv::Scalar(0, 0, 0),
                    1,
                    cv::LINE_AA);
    }

    return visualized;
}

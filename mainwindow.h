// 这个文件定义 demo 主窗口，
// 负责组织模型路径、图片路径、阈值参数和结果展示控件，
// 把“用户交互”和“YOLO 推理”之间的衔接固定在一个清晰入口里。

#ifndef MAINWINDOW_H
#define MAINWINDOW_H

#include "yolo_onnx_detector.h"

#include <QImage>
#include <QMainWindow>

QT_BEGIN_NAMESPACE
namespace Ui {
class MainWindow;
}
QT_END_NAMESPACE

class QPixmap;
class QResizeEvent;
class QSize;
class QString;
class QStringList;

class MainWindow : public QMainWindow
{
    Q_OBJECT

public:
    // 创建主窗口并完成界面初始化、默认路径填充和信号连接。
    explicit MainWindow(QWidget *parent = nullptr);

    // 释放 UI 对象，避免窗口销毁时遗留界面资源。
    ~MainWindow() override;

protected:
    // 窗口尺寸变化后重新缩放预览图，保证左右图窗始终可读。
    void resizeEvent(QResizeEvent *event) override;

private slots:
    // 选择 ONNX 模型文件并写回模型路径输入框。
    void browseModelPath();

    // 选择待检测图片目录，并把预览切到目录中的第一张图片。
    void browseImagePath();

    // 按当前路径加载 ONNX 模型，并把结果写到日志区。
    void loadModel();

    // 对当前输入框里的单张图片执行一次推理，并把框图和文本结果显示到界面中。
    void runSingleInference();

    // 对当前输入框里的图片目录逐张循环推理，并汇总整批日志。
    void runBatchInference();

private:
    // 返回当前界面中选定的推理设备，用于决定创建 CPU 还是 CUDA 会话。
    InferenceDevice selectedInferenceDevice() const;

    // 写入当前 demo 的默认模型路径、图片路径和阈值参数。
    void initializeDefaults();

    // 统一连接按钮点击等界面信号，避免构造函数堆太多细节。
    void bindSignals();

    // 按图片目录中的首张图片读取原图，并同步清空上一次推理结果。
    void loadSourceImage();

    // 根据输入框里的目录收集待推理图片，并按文件名顺序返回稳定列表。
    QStringList collectImagePaths(const QString &path) const;

    // 读取指定图片并刷新左右预览，供目录循环推理时逐张复用。
    bool loadImageFromPath(const QString &imagePath);

    // 把单张图片的推理结果拼成日志文本，便于目录模式按块输出。
    QString buildInferenceLog(const QString &imagePath,
                              const std::vector<Detection> &detections,
                              float confThreshold,
                              float iouThreshold,
                              InferenceDevice device) const;

    // 统一检查模型是否已按当前设备正确加载，避免单张/批量入口重复写相同前置逻辑。
    bool ensureModelLoaded(InferenceDevice device);

    // 当目录变更时重置“单张执行”的游标，确保每次都从目录首张重新开始。
    void resetSingleInferenceSequence(const QString &directoryPath);

    // 根据当前窗口大小重绘原图和结果图预览。
    void refreshImageViews();

    // 用一整段文本覆盖日志区，适合显示一次完整推理结果。
    void setLogText(const QString &text);

    // 在日志区末尾追加一行信息，适合显示加载过程提示。
    void appendLogLine(const QString &line);

    // 把图像按控件可视区域等比缩放成 pixmap，避免直接拉伸失真。
    QPixmap buildPixmap(const QImage &image, const QSize &targetSize) const;

    // 把 OpenCV Mat 转成 Qt 可显示的 QImage，统一处理通道顺序差异。
    QImage matToQImage(const cv::Mat &image) const;

private:
    Ui::MainWindow *ui;
    YoloOnnxDetector detector_;
    cv::Mat sourceMat_;
    cv::Mat resultMat_;
    QImage sourceImage_;
    QImage resultImage_;
    QString currentImageDirectory_;
    int nextSingleImageIndex_ = 0;
};

#endif // MAINWINDOW_H

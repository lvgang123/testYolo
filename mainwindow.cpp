// 这个文件实现 demo 主窗口行为，
// 包括默认路径初始化、图片显示、参数收集和推理结果格式化输出，
// 让界面层能直接复现 Python 脚本里“类别、置信度、坐标”的展示语义。

#include "mainwindow.h"
#include "ui_mainwindow.h"

#include <QCoreApplication>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QComboBox>
#include <QPixmap>
#include <QPushButton>
#include <QResizeEvent>
#include <QStringList>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace
{
// 统一生成与 Python 脚本相近的结果行格式，便于两边输出直接对照。
QString formatDetectionLine(int index, const Detection &detection)
{
    return QStringLiteral("[%1] 类别=%2 (id=%3)  置信度=%4  xyxy=(%5, %6, %7, %8)")
        .arg(index)
        .arg(QString::fromStdString(detection.className))
        .arg(detection.classId)
        .arg(detection.confidence, 0, 'f', 4)
        .arg(detection.box.x)
        .arg(detection.box.y)
        .arg(detection.box.x + detection.box.width)
        .arg(detection.box.y + detection.box.height);
}
} // namespace

MainWindow::MainWindow(QWidget *parent)
    : QMainWindow(parent)
    , ui(new Ui::MainWindow)
{
    ui->setupUi(this);
    initializeDefaults();
    bindSignals();
    loadSourceImage();
}

MainWindow::~MainWindow()
{
    delete ui;
}

void MainWindow::resizeEvent(QResizeEvent *event)
{
    QMainWindow::resizeEvent(event);
    refreshImageViews();
}

void MainWindow::browseModelPath()
{
    const QString path = QFileDialog::getOpenFileName(this,
                                                      QStringLiteral("选择 ONNX 模型"),
                                                      ui->lineEditModelPath->text(),
                                                      QStringLiteral("ONNX Model (*.onnx)"));
    if (path.isEmpty()) {
        return;
    }

    ui->lineEditModelPath->setText(path);
}

void MainWindow::browseImagePath()
{
    const QString path = QFileDialog::getExistingDirectory(this,
                                                           QStringLiteral("选择待检测图片目录"),
                                                           ui->lineEditImagePath->text());
    if (path.isEmpty()) {
        return;
    }

    ui->lineEditImagePath->setText(path);
    // 用户重新选目录时应从目录首张重新开始单张执行，避免沿用旧目录的游标。
    resetSingleInferenceSequence(path);
    loadSourceImage();
}

void MainWindow::loadModel()
{
    const QString modelPath = ui->lineEditModelPath->text().trimmed();
    if (modelPath.isEmpty()) {
        QMessageBox::warning(this, QStringLiteral("提示"), QStringLiteral("请先选择 ONNX 模型文件。"));
        return;
    }

    // 当前模型来自同一份训练权重，类别名直接沿用 Python 侧读取到的定义。
    const std::vector<std::string> classNames = {"mark1", "test"};
    const InferenceDevice device = selectedInferenceDevice();
    if (!detector_.loadModel(modelPath.toStdString(), classNames, device)) {
        setLogText(QString::fromStdString(detector_.lastError()));
        QMessageBox::critical(this,
                              QStringLiteral("模型加载失败"),
                              QString::fromStdString(detector_.lastError()));
        return;
    }

    appendLogLine(QStringLiteral("模型加载成功：%1").arg(modelPath));
    appendLogLine(QStringLiteral("请求设备：%1，实际后端：%2")
                      .arg(device == InferenceDevice::Cuda ? QStringLiteral("GPU (CUDA)") : QStringLiteral("CPU"))
                      .arg(QString::fromStdString(detector_.activeExecutionProvider())));
}

void MainWindow::runSingleInference()
{
    const InferenceDevice device = selectedInferenceDevice();
    if (!ensureModelLoaded(device)) {
        return;
    }

    const QString directoryPath = ui->lineEditImagePath->text().trimmed();
    const QFileInfo directoryInfo(directoryPath);
    if (directoryPath.isEmpty() || !directoryInfo.exists() || !directoryInfo.isDir()) {
        resultMat_.release();
        sourceImage_ = QImage();
        resultImage_ = QImage();
        refreshImageViews();
        setLogText(QStringLiteral("单张执行需要选择图片目录。"));
        QMessageBox::warning(this,
                             QStringLiteral("提示"),
                             QStringLiteral("单张执行需要选择图片目录。"));
        return;
    }

    const QStringList imagePaths = collectImagePaths(directoryInfo.absoluteFilePath());
    if (imagePaths.isEmpty()) {
        resultMat_.release();
        sourceImage_ = QImage();
        resultImage_ = QImage();
        refreshImageViews();
        setLogText(QStringLiteral("图片目录下未找到可推理的图片。"));
        QMessageBox::warning(this, QStringLiteral("提示"), QStringLiteral("图片目录下未找到可推理的图片。"));
        return;
    }

    if (currentImageDirectory_ != directoryInfo.absoluteFilePath()) {
        resetSingleInferenceSequence(directoryInfo.absoluteFilePath());
    }

    const int imageIndex = nextSingleImageIndex_ % imagePaths.size();
    const QString imagePath = imagePaths.at(imageIndex);
    if (!loadImageFromPath(imagePath)) {
        QMessageBox::critical(this,
                              QStringLiteral("图片读取失败"),
                              QStringLiteral("无法读取图片：%1").arg(imagePath));
        return;
    }

    const float confThreshold = static_cast<float>(ui->doubleSpinBoxConf->value());
    const float iouThreshold = static_cast<float>(ui->doubleSpinBoxIou->value());
    cv::Mat visualized;
    const std::vector<Detection> detections = detector_.infer(sourceMat_, confThreshold, iouThreshold, &visualized);
    if (!detector_.lastError().empty()) {
        setLogText(QString::fromStdString(detector_.lastError()));
        QMessageBox::critical(this,
                              QStringLiteral("推理失败"),
                              QString::fromStdString(detector_.lastError()));
        return;
    }

    resultMat_ = visualized.empty() ? sourceMat_.clone() : visualized;
    resultImage_ = matToQImage(resultMat_);
    refreshImageViews();
    nextSingleImageIndex_ = (imageIndex + 1) % imagePaths.size();

    QStringList lines;
    lines << QStringLiteral("模型: %1").arg(ui->lineEditModelPath->text().trimmed());
    lines << QStringLiteral("图片目录: %1").arg(directoryInfo.absoluteFilePath());
    lines << QStringLiteral("单张执行进度: 第 %1/%2 张，下次将执行第 %3 张")
                 .arg(imageIndex + 1)
                 .arg(imagePaths.size())
                 .arg(nextSingleImageIndex_ + 1);
    lines << buildInferenceLog(imagePath, detections, confThreshold, iouThreshold, device);
    setLogText(lines.join(QLatin1Char('\n')));
}

void MainWindow::runBatchInference()
{
    const InferenceDevice device = selectedInferenceDevice();
    if (!ensureModelLoaded(device)) {
        return;
    }

    const QString inputPath = ui->lineEditImagePath->text().trimmed();
    const QFileInfo inputInfo(inputPath);
    if (inputPath.isEmpty() || !inputInfo.exists() || !inputInfo.isDir()) {
        resultMat_.release();
        sourceImage_ = QImage();
        resultImage_ = QImage();
        refreshImageViews();
        setLogText(QStringLiteral("全部执行需要选择图片目录。"));
        QMessageBox::warning(this, QStringLiteral("提示"), QStringLiteral("全部执行需要选择图片目录。"));
        return;
    }

    const QStringList imagePaths = collectImagePaths(inputInfo.absoluteFilePath());
    if (imagePaths.isEmpty()) {
        resultMat_.release();
        sourceImage_ = QImage();
        resultImage_ = QImage();
        refreshImageViews();
        setLogText(QStringLiteral("图片目录下未找到可推理的图片。"));
        QMessageBox::warning(this, QStringLiteral("提示"), QStringLiteral("图片目录下未找到可推理的图片。"));
        return;
    }

    const float confThreshold = static_cast<float>(ui->doubleSpinBoxConf->value());
    const float iouThreshold = static_cast<float>(ui->doubleSpinBoxIou->value());
    QStringList lines;
    lines << QStringLiteral("模型: %1").arg(ui->lineEditModelPath->text().trimmed());
    lines << QStringLiteral("图片目录: %1").arg(inputInfo.absoluteFilePath());
    lines << QStringLiteral("待推理图片数: %1").arg(imagePaths.size());
    lines << QStringLiteral("请求设备: %1")
                 .arg(device == InferenceDevice::Cuda ? QStringLiteral("GPU (CUDA)") : QStringLiteral("CPU"));

    int totalDetections = 0;
    double totalInferenceMs = 0.0;
    for (int index = 0; index < imagePaths.size(); ++index) {
        const QString &imagePath = imagePaths.at(index);
        if (!loadImageFromPath(imagePath)) {
            lines << QStringLiteral("");
            lines << QStringLiteral("第 %1 张失败: %2").arg(index + 1).arg(imagePath);
            lines << QStringLiteral("原因: 无法读取图片。");
            continue;
        }

        cv::Mat visualized;
        const std::vector<Detection> detections = detector_.infer(sourceMat_, confThreshold, iouThreshold, &visualized);
        if (!detector_.lastError().empty()) {
            setLogText(QString::fromStdString(detector_.lastError()));
            QMessageBox::critical(this,
                                  QStringLiteral("推理失败"),
                                  QString::fromStdString(detector_.lastError()));
            return;
        }

        resultMat_ = visualized.empty() ? sourceMat_.clone() : visualized;
        resultImage_ = matToQImage(resultMat_);
        refreshImageViews();
        // 批量模式每张结束后让界面处理事件，便于用户看到当前进度与最后一张结果。
        QCoreApplication::processEvents();

        totalDetections += static_cast<int>(detections.size());
        totalInferenceMs += detector_.lastInferenceMs();

        lines << QStringLiteral("");
        lines << QStringLiteral("===== 第 %1/%2 张 =====").arg(index + 1).arg(imagePaths.size());
        lines << buildInferenceLog(imagePath, detections, confThreshold, iouThreshold, device);
    }

    lines << QStringLiteral("");
    lines << QStringLiteral("批量推理完成：共 %1 张，累计 %2 个检测框，总耗时 %3 ms，平均 %4 ms/张")
                 .arg(imagePaths.size())
                 .arg(totalDetections)
                 .arg(totalInferenceMs, 0, 'f', 2)
                 .arg(imagePaths.isEmpty() ? 0.0 : totalInferenceMs / imagePaths.size(), 0, 'f', 2);
    setLogText(lines.join(QLatin1Char('\n')));
}

InferenceDevice MainWindow::selectedInferenceDevice() const
{
    return ui->comboBoxDevice->currentIndex() == 1 ? InferenceDevice::Cuda : InferenceDevice::Cpu;
}

void MainWindow::initializeDefaults()
{
    ui->lineEditModelPath->setText(QStringLiteral("D:/lv/yolo/exp-6.onnx"));
    ui->lineEditImagePath->setText(QStringLiteral("D:/Qt_pro/Work/tool/VisionPro/VisionPro2/build/Bin/x64/Release/data/img/pcb"));
    ui->doubleSpinBoxConf->setValue(0.25);
    ui->doubleSpinBoxIou->setValue(0.45);
    ui->comboBoxDevice->setCurrentIndex(0);
    setWindowTitle(QStringLiteral("Qt YOLO ONNX Demo"));
    setLogText(QStringLiteral("请选择模型和图片目录；“单张执行”会按目录顺序逐张推进，“全部执行”会一次处理完整目录。"));
}

void MainWindow::bindSignals()
{
    connect(ui->pushButtonBrowseModel, &QPushButton::clicked, this, &MainWindow::browseModelPath);
    connect(ui->pushButtonBrowseImage, &QPushButton::clicked, this, &MainWindow::browseImagePath);
    connect(ui->pushButtonLoadModel, &QPushButton::clicked, this, &MainWindow::loadModel);
    connect(ui->pushButtonInferSingle, &QPushButton::clicked, this, &MainWindow::runSingleInference);
    connect(ui->pushButtonInferAll, &QPushButton::clicked, this, &MainWindow::runBatchInference);
}

void MainWindow::loadSourceImage()
{
    const QStringList imagePaths = collectImagePaths(ui->lineEditImagePath->text().trimmed());
    if (imagePaths.isEmpty()) {
        QMessageBox::warning(this, QStringLiteral("提示"), QStringLiteral("请先选择待检测图片目录。"));
        return;
    }

    loadImageFromPath(imagePaths.front());
}

QStringList MainWindow::collectImagePaths(const QString &path) const
{
    const QFileInfo pathInfo(path);
    if (!pathInfo.exists()) {
        return {};
    }

    if (!pathInfo.isDir()) {
        return {};
    }

    const QDir directory(pathInfo.absoluteFilePath());
    // 目录模式按文件名排序，保证多次批量推理的图片顺序稳定可复现。
    const QFileInfoList imageInfos =
        directory.entryInfoList(QStringList() << "*.jpg" << "*.jpeg" << "*.png" << "*.bmp",
                                QDir::Files | QDir::Readable,
                                QDir::Name | QDir::IgnoreCase);

    QStringList imagePaths;
    imagePaths.reserve(imageInfos.size());
    for (const QFileInfo &imageInfo : imageInfos) {
        imagePaths << imageInfo.absoluteFilePath();
    }
    return imagePaths;
}

bool MainWindow::loadImageFromPath(const QString &imagePath)
{
    sourceMat_ = cv::imread(imagePath.toStdString(), cv::IMREAD_COLOR);
    if (sourceMat_.empty()) {
        resultMat_.release();
        sourceImage_ = QImage();
        resultImage_ = QImage();
        refreshImageViews();
        setLogText(QStringLiteral("读取图片失败：%1").arg(imagePath));
        return false;
    }

    resultMat_ = sourceMat_.clone();
    sourceImage_ = matToQImage(sourceMat_);
    resultImage_ = matToQImage(resultMat_);
    refreshImageViews();
    return true;
}

QString MainWindow::buildInferenceLog(const QString &imagePath,
                                      const std::vector<Detection> &detections,
                                      float confThreshold,
                                      float iouThreshold,
                                      InferenceDevice device) const
{
    QStringList lines;
    lines << QStringLiteral("图片: %1").arg(imagePath);
    lines << QStringLiteral("请求设备: %1")
                 .arg(device == InferenceDevice::Cuda ? QStringLiteral("GPU (CUDA)") : QStringLiteral("CPU"));
    lines << QStringLiteral("实际后端: %1").arg(QString::fromStdString(detector_.activeExecutionProvider()));
    lines << QStringLiteral("conf=%1, iou=%2")
                 .arg(confThreshold, 0, 'f', 2)
                 .arg(iouThreshold, 0, 'f', 2);
    lines << QStringLiteral("推理耗时: %1 ms").arg(detector_.lastInferenceMs(), 0, 'f', 2);
    lines << QStringLiteral("原图尺寸: 宽=%1, 高=%2").arg(sourceMat_.cols).arg(sourceMat_.rows);

    if (detections.empty()) {
        lines << QStringLiteral("未检测到目标。");
    } else {
        for (int index = 0; index < static_cast<int>(detections.size()); ++index) {
            lines << formatDetectionLine(index + 1, detections[static_cast<std::size_t>(index)]);
        }
    }

    lines << QStringLiteral("共 %1 个检测框。").arg(static_cast<int>(detections.size()));
    return lines.join(QLatin1Char('\n'));
}

bool MainWindow::ensureModelLoaded(InferenceDevice device)
{
    if (!detector_.isModelLoaded()
        || detector_.modelPath() != ui->lineEditModelPath->text().trimmed().toStdString()
        || detector_.requestedDevice() != device) {
        loadModel();
    }
    return detector_.isModelLoaded();
}

void MainWindow::resetSingleInferenceSequence(const QString &directoryPath)
{
    currentImageDirectory_ = directoryPath;
    nextSingleImageIndex_ = 0;
}

void MainWindow::refreshImageViews()
{
    ui->labelSourceImage->setPixmap(buildPixmap(sourceImage_, ui->labelSourceImage->size()));
    ui->labelResultImage->setPixmap(buildPixmap(resultImage_, ui->labelResultImage->size()));
}

void MainWindow::setLogText(const QString &text)
{
    ui->plainTextEditResult->setPlainText(text);
}

void MainWindow::appendLogLine(const QString &line)
{
    ui->plainTextEditResult->appendPlainText(line);
}

QPixmap MainWindow::buildPixmap(const QImage &image, const QSize &targetSize) const
{
    if (image.isNull() || !targetSize.isValid()) {
        return QPixmap();
    }
    return QPixmap::fromImage(image).scaled(targetSize, Qt::KeepAspectRatio, Qt::SmoothTransformation);
}

QImage MainWindow::matToQImage(const cv::Mat &image) const
{
    if (image.empty()) {
        return QImage();
    }

    if (image.type() == CV_8UC1) {
        return QImage(image.data, image.cols, image.rows, image.step, QImage::Format_Grayscale8).copy();
    }
    if (image.type() == CV_8UC3) {
        // Qt 5.12 没有 Format_BGR888，这里先转成 RGB，再交给 QImage 显示。
        cv::Mat rgbImage;
        cv::cvtColor(image, rgbImage, cv::COLOR_BGR2RGB);
        return QImage(rgbImage.data, rgbImage.cols, rgbImage.rows, rgbImage.step, QImage::Format_RGB888).copy();
    }
    if (image.type() == CV_8UC4) {
        return QImage(image.data, image.cols, image.rows, image.step, QImage::Format_ARGB32).copy();
    }

    cv::Mat converted;
    image.convertTo(converted, CV_8U);
    return QImage(converted.data, converted.cols, converted.rows, converted.step, QImage::Format_Grayscale8).copy();
}

// 这个入口文件只负责启动 Qt Widgets 应用，
// 业务逻辑全部放在主窗口与 YOLO 检测器类里，便于后续继续扩展。

#include "mainwindow.h"

#include <QApplication>

int main(int argc, char *argv[])
{
    QApplication app(argc, argv);
    MainWindow window;
    window.show();
    return app.exec();
}

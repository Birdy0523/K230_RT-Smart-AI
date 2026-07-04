// face_recognition_process.cpp
// K230 人脸识别进程（进程2）
// 功能：接收检测进程发送的人脸框+关键点 → 人脸对齐 → 特征提取 → 人脸比对 → 发送结果
// 编译：与 face_recognition.elf 类似，链接 libfacerecognition.a

#include <iostream>
#include <vector>
#include <cstring>
#include <cmath>
#include "utils.h"
#include "face_recognition.h"
#include "face_msg.h"

using std::cerr;
using std::cout;
using std::endl;

void print_usage(const char *name) {
    cout << "Usage: " << name << " <kmodel_recg> <max_register_face> <recg_thres> <debug_mode> <db_dir> <det_mq_name> [<recog_mq_name>]" << endl
         << "Options:" << endl
         << "  kmodel_recg          人脸识别kmodel路径 (e.g. /sdcard/face_recognition.kmodel)" << endl
         << "  max_register_face    人脸数据库最大容量 (e.g. 100)" << endl
         << "  recg_thres           识别阈值 (e.g. 0.6)" << endl
         << "  debug_mode           0=无调试, 1=耗时统计, 2=全部调试" << endl
         << "  db_dir               人脸数据库目录 (e.g. /sdcard/face_db)" << endl
         << "  det_mq_name          检测进程消息队列名称 (e.g. face_det2recog)" << endl
         << "  recog_mq_name        识别结果消息队列名称 (可选, e.g. face_recog2det)" << endl
         << endl;
}

// 接收检测结果并处理的线程函数
void recognition_proc(char *argv[]) {
    // 创建FaceRecognition对象（需要ISP参数，但实际预处理用affine，不需要ISP）
    // 注意：这里我们用图像模式，因为需要从检测到的人脸区域做仿射变换
    // 实际部署时，需要共享摄像头帧数据（通过共享内存或再次捕获）
    // 简化版：假设检测进程同时发送了人脸图像区域，或者我们重新捕获帧

    float recg_thres = atof(argv[3]);
    int debug_mode = atoi(argv[4]);
    const char *db_dir = argv[5];
    const char *det_mq_name = argv[6];
    const char *recog_mq_name = (argc > 7) ? argv[7] : nullptr;

    // 初始化人脸识别对象（图像模式，不需要ISP）
    // 注意：需要先知道输入大小，从kmodel读取
    // 这里先用112x112（MobileFaceNet标准输入）
    FaceRecognition fr(argv[1], atoi(argv[2]), recg_thres, debug_mode);

    // 加载人脸数据库
    cout << "[INFO] Initializing face database from: " << db_dir << endl;
    fr.database_init(const_cast<char*>(db_dir));
    cout << "[INFO] Database loaded, valid faces: " << fr.valid_register_face_ << endl;

    // 打开检测消息队列（接收检测结果）
    rt_mq_t det_mq = face_mq_open(det_mq_name, sizeof(face_detect_msg_t));
    if (!det_mq) {
        cout << "[ERROR] Failed to open detection MQ: " << det_mq_name << endl;
        return;
    }

    // 创建识别结果消息队列（可选，发送结果给检测进程）
    rt_mq_t recog_mq = nullptr;
    if (recog_mq_name) {
        recog_mq = face_mq_create(recog_mq_name, 10, sizeof(face_recog_msg_t));
        if (!recog_mq) {
            cout << "[WARN] Failed to create recog MQ: " << recog_mq_name << endl;
        }
    }

    cout << "[INFO] Recognition process started, waiting for detection results..." << endl;

    // 主循环：接收检测结果并处理
    while (true) {
        face_detect_msg_t det_msg;
        rt_err_t ret = face_mq_recv_detect(det_mq, &det_msg, RT_WAITING_FOREVER);
        if (ret != RT_EOK) {
            cout << "[ERROR] Failed to recv detect msg, ret=" << ret << endl;
            continue;
        }

        cout << "[INFO] Frame " << det_msg.frame_id << ": detected " << det_msg.face_count << " faces" << endl;

        // 注意：这里需要从共享内存或重新捕获的帧中获取人脸图像
        // 简化方案：检测进程通过共享内存发送整帧图像，或者我们重新捕获
        // 由于跨进程共享帧数据较复杂，这里先打印检测结果，后续再完善

        // TODO: 从共享内存读取帧数据，或者重新捕获帧
        // 这里简化为：假设我们有帧数据在共享内存中

        for (int i = 0; i < det_msg.face_count; i++) {
            cout << "  Face " << i << ": score=" << det_msg.faces[i].score
                 << ", bbox=(" << det_msg.faces[i].x << "," << det_msg.faces[i].y
                 << "," << det_msg.faces[i].w << "," << det_msg.faces[i].h << ")" << endl;

            // TODO: 从帧中提取人脸区域，做仿射变换，提取特征，比对数据库
            // 这需要访问摄像头帧数据，需要通过共享内存或IPC传递图像数据

            // 简化：先只打印landmarks
            cout << "    Landmarks: ";
            for (int j = 0; j < 5; j++) {
                cout << "(" << det_msg.landmarks[i].points[2*j] << ","
                     << det_msg.landmarks[i].points[2*j+1] << ") ";
            }
            cout << endl;
        }

        // TODO: 发送识别结果到检测进程（用于OSD显示）
        // if (recog_mq) { ... }
    }

    // 清理
    if (det_mq) rt_mq_close(det_mq);
    if (recog_mq) rt_mq_delete(recog_mq);
}

int main(int argc, char *argv[]) {
    cout << "========================================" << endl;
    cout << "  K230 Face Recognition Process (Process 2)" << endl;
    cout << "  Built at " << __DATE__ << " " << __TIME__ << endl;
    cout << "========================================" << endl;

    if (argc < 7 || argc > 8) {
        print_usage(argv[0]);
        return -1;
    }

    cout << "[INFO] kmodel: " << argv[1] << endl;
    cout << "[INFO] max_register_face: " << argv[2] << endl;
    cout << "[INFO] recg_thres: " << argv[3] << endl;
    cout << "[INFO] db_dir: " << argv[5] << endl;
    cout << "[INFO] det_mq_name: " << argv[6] << endl;
    if (argc > 7) cout << "[INFO] recog_mq_name: " << argv[7] << endl;
    cout << "========================================" << endl;

    // 启动识别处理线程
    std::thread recog_thread(recognition_proc, argv);

    cout << "[INFO] Recognition process started. Press 'q' to stop." << endl;

    // 处理键盘输入（注册、重置等）
    // TODO: 实现命令行交互

    while (getchar() != 'q') {
        usleep(10000);
    }

    cout << "[INFO] Recognition process exited." << endl;
    recog_thread.join();
    return 0;
}

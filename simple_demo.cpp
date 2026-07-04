// simple_demo.cpp
// K230 人脸识别系统 - 单进程完整Demo
// 功能：摄像头捕获 → 人脸检测 → 人脸识别 → OSD显示
// 基于官方 face_recognition/main.cc，简化为单文件，可直接编译部署
//
// 编译（在K230 SDK环境下）：
//   riscv64-unknown-linux-gnu-g++ -o simple_demo simple_demo.cpp \
//     -I. -I../utils -I../vi_vo -I../face_detection -I../face_recognition \
//     -L. -lface_detection -lface_recognition -lutils -lvivcap -lvovo -lnncase \
//     -std=c++17 -O2 -lpthread
//
// 运行（在K230板子上）：
//   ./simple_demo /sdcard/face_detection.kmodel 0.5 0.4 \
//                  /sdcard/face_recognition.kmodel 100 0.6 \
//                  None 1 /sdcard/face_db

#include <iostream>
#include <vector>
#include <cstring>
#include <cmath>
#include <thread>
#include <chrono>
#include <dirent.h>
#include <fstream>
#include "utils.h"
#include "vi_vo.h"
#include "face_detection.h"
#include "face_recognition.h"

using std::cerr;
using std::cout;
using std::endl;
using std::string;
using std::vector;

std::atomic<bool> isp_stop(false);
std::atomic<bool> reg_stop(false);

// 终端设置（用于非阻塞键盘输入）
int flags;
void set_terminal_mode(bool buffered) {
    struct termios t;
    tcgetattr(STDIN_FILENO, &t);
    if (buffered) {
        t.c_lflag |= ICANON | ECHO;
    } else {
        t.c_lflag &= ~(ICANON | ECHO);
    }
    tcsetattr(STDIN_FILENO, TCSANOW, &t);
}
void set_read_block_mode(bool blocked) {
    if (flags != -1) {
        if (blocked) flags &= ~O_NONBLOCK;
        else flags |= O_NONBLOCK;
        fcntl(STDIN_FILENO, F_SETFL, flags);
    }
}

void print_usage(const char *name) {
    cout << "\nUsage: " << name
         << " <kmodel_det> <det_thres> <nms_thres>"
         << " <kmodel_recg> <max_reg> <recg_thres>"
         << " <input_mode> <debug_mode> <db_dir>" << endl
         << "\nOptions:" << endl
         << "  kmodel_det   人脸检测kmodel路径" << endl
         << "  det_thres    检测阈值 (0.5)" << endl
         << "  nms_thres    NMS阈值 (0.4)" << endl
         << "  kmodel_recg  识别kmodel路径" << endl
         << "  max_reg      最大注册人脸数 (100)" << endl
         << "  recg_thres   识别阈值 (0.6)" << endl
         << "  input_mode   None(摄像头) 或 图片路径" << endl
         << "  debug_mode   0/1/2" << endl
         << "  db_dir       人脸数据库目录" << endl
         << "\nPress 'i' to register face, 'r' to reset DB, ESC to exit\n" << endl;
}

// ============ 视频处理主函数 ============
void video_proc(char *argv[]) {
    vivcap_start();

    // OSD设置
    k_video_frame_info vf_info;
    void *pic_vaddr = NULL;
    memset(&vf_info, 0, sizeof(vf_info));
    vf_info.v_frame.width = osd_width;
    vf_info.v_frame.height = osd_height;
    vf_info.v_frame.stride[0] = osd_width;
    vf_info.v_frame.pixel_format = PIXEL_PIXEL_FORMAT_ARGB_8888;
    block = vo_insert_frame(&vf_info, &pic_vaddr);

    // 分配ISP内存
    size_t paddr = 0;
    void *vaddr = nullptr;
    size_t size = SENSOR_CHANNEL * SENSOR_HEIGHT * SENSOR_WIDTH;
    int ret = kd_mpi_sys_mmz_alloc_cached(&paddr, &vaddr, "isp_buf", "anonymous", size);
    if (ret) {
        cerr << "[ERROR] ISP memory alloc failed, ret=" << ret << endl;
        std::abort();
    }

    // 初始化检测器和识别器（视频模式，传入ISP参数）
    FaceDetection face_det(argv[1], atof(argv[2]), atof(argv[3]),
                          {SENSOR_CHANNEL, SENSOR_HEIGHT, SENSOR_WIDTH},
                          reinterpret_cast<uintptr_t>(vaddr),
                          reinterpret_cast<uintptr_t>(paddr),
                          atoi(argv[8]));

    FaceRecognition face_recg(argv[4], atoi(argv[5]), atof(argv[6]),
                            {SENSOR_CHANNEL, SENSOR_HEIGHT, SENSOR_WIDTH},
                            reinterpret_cast<uintptr_t>(vaddr),
                            reinterpret_cast<uintptr_t>(paddr),
                            atoi(argv[8]));

    // 加载人脸数据库
    cout << "[INFO] Loading face database: " << argv[9] << endl;
    face_recg.database_init(argv[9]);
    cout << "[INFO] Database loaded, " << face_recg.valid_register_face_ << " faces" << endl;

    // 键盘设置
    flags = fcntl(STDIN_FILENO, F_GETFL, 0);
    set_terminal_mode(false);
    set_read_block_mode(false);

    vector<FaceDetectionInfo> det_results;
    int frame_count = 0;

    while (!isp_stop) {
        ScopedTiming st("frame", atoi(argv[8]));

        // 1. 捕获帧
        {
            ScopedTiming st("capture", atoi(argv[8]));
            memset(&dump_info, 0, sizeof(k_video_frame_info));
            ret = kd_mpi_vicap_dump_frame(vicap_dev, VICAP_CHN_ID_1,
                                          VICAP_DUMP_YUV, &dump_info, 1000);
            if (ret) {
                printf("capture failed, ret=%d\n", ret);
                continue;
            }
        }

        // 2. 复制ISP数据
        {
            ScopedTiming st("isp_copy", atoi(argv[8]));
            auto vbvaddr = kd_mpi_sys_mmap_cached(dump_info.v_frame.phys_addr[0], size);
            memcpy(vaddr, (void *)vbvaddr, SENSOR_HEIGHT * SENSOR_WIDTH * 3);
            kd_mpi_sys_munmap(vbvaddr, size);
        }

        // 3. 人脸检测
        det_results.clear();
        face_det.pre_process();
        face_det.inference();
        face_det.post_process({SENSOR_WIDTH, SENSOR_HEIGHT}, det_results);

        // 4. 创建OSD帧
        cv::Mat osd_frame(osd_height, osd_width, CV_8UC4, cv::Scalar(0, 0, 0, 255));

        // 5. 处理键盘输入
        char ch;
        bool register_mode = false;
        int register_face_idx = -1;

        if (read(STDIN_FILENO, &ch, 1) > 0) {
            if (ch == 'i') {
                // 注册模式：选择最大人脸进行注册
                if (det_results.size() > 0) {
                    float max_area = 0;
                    register_face_idx = 0;
                    for (int i = 0; i < det_results.size(); i++) {
                        float area = det_results[i].bbox.w * det_results[i].bbox.h;
                        if (area > max_area) {
                            max_area = area;
                            register_face_idx = i;
                        }
                    }
                    register_mode = true;
                    cout << "[INFO] Registering face index " << register_face_idx << endl;
                }
            } else if (ch == 'r') {
                face_recg.database_reset(argv[9]);
                std::this_thread::sleep_for(std::chrono::seconds(2));
            } else if (ch == 27) {
                reg_stop = true;
            }
        }

        // 6. 对每个人脸进行识别并绘制结果
        {
            ScopedTiming st("recognition", atoi(argv[8]));
            for (int i = 0; i < det_results.size(); i++) {
                // 人脸对齐 + 特征提取 + 比对
                face_recg.pre_process(det_results[i].sparse_kps.points);
                face_recg.inference();

                FaceRecognitionInfo recg_result;
                face_recg.database_search(recg_result);

                // 如果是注册模式且是当前人脸，则注册
                if (register_mode && i == register_face_idx) {
                    set_terminal_mode(true);
                    set_read_block_mode(true);
                    cout << "Enter name to register: ";
                    string name;
                    cin >> name;
                    face_recg.database_insert(argv[9]);
                    set_read_block_mode(false);
                    set_terminal_mode(false);
                    register_mode = false;
                }

                // 绘制结果
                cv::rotate(osd_frame, osd_frame, cv::ROTATE_90_COUNTERCLOCKWISE);
                face_recg.draw_result(osd_frame, det_results[i].bbox, recg_result, false);
                cv::rotate(osd_frame, osd_frame, cv::ROTATE_90_CLOCKWISE);
            }
        }

        // 7. 显示
        {
            ScopedTiming st("display", atoi(argv[8]));
            memcpy(pic_vaddr, osd_frame.data, osd_width * osd_height * 4);
            kd_mpi_vo_chn_insert_frame(osd_id + 3, &vf_info);
            ret = kd_mpi_vicap_dump_release(vicap_dev, VICAP_CHN_ID_1, &dump_info);
            if (ret) printf("release failed\n");
        }

        frame_count++;
        if (frame_count % 30 == 0) {
            cout << "[INFO] Frame " << frame_count
                 << ", faces=" << det_results.size() << endl;
        }
    }

    // 清理
    vo_osd_release_block();
    vivcap_stop();
    ret = kd_mpi_sys_mmz_free(paddr, vaddr);
    if (ret) cerr << "[ERROR] Free ISP memory failed" << endl;

    set_read_block_mode(true);
    set_terminal_mode(true);
}

int main(int argc, char *argv[]) {
    cout << "========================================" << endl;
    cout << "  K230 Face Recognition System" << endl;
    cout << "  Built: " << __DATE__ << " " << __TIME__ << endl;
    cout << "========================================" << endl;

    if (argc != 10) {
        print_usage(argv[0]);
        return -1;
    }

    cout << "\n[CONFIG]" << endl;
    cout << "  Detection kmodel: " << argv[1] << endl;
    cout << "  Detection thresh: " << argv[2] << endl;
    cout << "  NMS thresh:       " << argv[3] << endl;
    cout << "  Recognition kmodel: " << argv[4] << endl;
    cout << "  Max faces:        " << argv[5] << endl;
    cout << "  Recognition thresh: " << argv[6] << endl;
    cout << "  Input mode:       " << argv[7] << endl;
    cout << "  Debug mode:       " << argv[8] << endl;
    cout << "  Database dir:     " << argv[9] << endl;
    cout << "========================================" << endl;
    cout << "\nControls:" << endl;
    cout << "  'i' - Register face (press when face is detected)" << endl;
    cout << "  'r' - Reset face database" << endl;
    cout << "  ESC - Exit" << endl;
    cout << "========================================" << endl;

    if (strcmp(argv[7], "None") == 0) {
        // 摄像头模式
        std::thread thread_isp(video_proc, argv);
        while (!reg_stop) {
            usleep(10000);
        }
        isp_stop = true;
        thread_isp.join();
    } else {
        // 图片模式（测试用）
        cout << "[INFO] Image mode: " << argv[7] << endl;
        // TODO: 实现图片模式
        cerr << "[ERROR] Image mode not implemented yet" << endl;
        return -1;
    }

    cout << "[INFO] Exited cleanly" << endl;
    return 0;
}

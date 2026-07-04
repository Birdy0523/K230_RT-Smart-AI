// face_detection_process.cpp
// K230 人脸检测进程（进程1）
// 功能：捕获摄像头帧 → 人脸检测 → 发送结果到识别进程 → OSD显示
// 编译：与 face_detection.elf 类似，链接 libfacedetection.a

#include <iostream>
#include <vector>
#include <thread>
#include <cstring>
#include "utils.h"
#include "vi_vo.h"
#include "face_detection.h"
#include "face_msg.h"

using std::cerr;
using std::cout;
using std::endl;

std::atomic<bool> isp_stop(false);

void print_usage(const char *name) {
    cout << "Usage: " << name << " <kmodel_det> <obj_thres> <nms_thres> <debug_mode> <recog_mq_name>" << endl
         << "Options:" << endl
         << "  kmodel_det     人脸检测kmodel路径 (e.g. /sdcard/face_detection.kmodel)" << endl
         << "  obj_thres      人脸检测阈值 (e.g. 0.5)" << endl
         << "  nms_thres      NMS阈值 (e.g. 0.4)" << endl
         << "  debug_mode     0=无调试, 1=耗时统计, 2=全部调试" << endl
         << "  recog_mq_name  识别进程消息队列名称 (e.g. face_det2recog)" << endl
         << endl;
}

void video_proc(char *argv[]) {
    vivcap_start();

    // 设置OSD参数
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
    int ret = kd_mpi_sys_mmz_alloc_cached(&paddr, &vaddr, "allocate", "anonymous", size);
    if (ret) {
        std::cerr << "allocate ISP memory failed: ret=" << ret << endl;
        std::abort();
    }

    // 创建人脸检测对象（视频模式）
    FaceDetection fd(argv[1], atof(argv[2]), atof(argv[3]),
                      {SENSOR_CHANNEL, SENSOR_HEIGHT, SENSOR_WIDTH},
                      reinterpret_cast<uintptr_t>(vaddr),
                      reinterpret_cast<uintptr_t>(paddr),
                      atoi(argv[4]));

    // 创建消息队列（发送到识别进程）
    rt_mq_t det2recog_mq = face_mq_create(argv[5], 10, sizeof(face_detect_msg_t));
    if (!det2recog_mq) {
        cout << "[ERROR] Failed to create MQ: " << argv[5] << endl;
        // 继续执行，只是无法发送识别请求
    }

    vector<FaceDetectionInfo> det_results;
    int frame_id = 0;

    while (!isp_stop) {
        ScopedTiming st("detection total", atoi(argv[4]));

        // 1. 捕获摄像头帧
        {
            ScopedTiming st("capture", atoi(argv[4]));
            memset(&dump_info, 0, sizeof(k_video_frame_info));
            ret = kd_mpi_vicap_dump_frame(vicap_dev, VICAP_CHN_ID_1,
                                          VICAP_DUMP_YUV, &dump_info, 1000);
            if (ret) {
                printf("kd_mpi_vicap_dump_frame failed, ret=%d\n", ret);
                continue;
            }
        }

        // 2. 复制ISP数据
        {
            ScopedTiming st("isp_copy", atoi(argv[4]));
            auto vbvaddr = kd_mpi_sys_mmap_cached(dump_info.v_frame.phys_addr[0], size);
            memcpy(vaddr, (void *)vbvaddr, SENSOR_HEIGHT * SENSOR_WIDTH * 3);
            kd_mpi_sys_munmap(vbvaddr, size);
        }

        // 3. 人脸检测
        det_results.clear();
        fd.pre_process();
        fd.inference();
        fd.post_process({SENSOR_WIDTH, SENSOR_HEIGHT}, det_results);

        // 4. 发送检测结果到识别进程（通过消息队列）
        if (det2recog_mq && det_results.size() > 0) {
            face_detect_msg_t det_msg;
            memset(&det_msg, 0, sizeof(det_msg));
            det_msg.frame_id = frame_id;
            det_msg.timestamp = (uint64_t)time(nullptr);
            det_msg.face_count = std::min((int)det_results.size(), 10);

            for (int i = 0; i < det_msg.face_count; i++) {
                // 复制bbox
                det_msg.faces[i].x = det_results[i].bbox.x;
                det_msg.faces[i].y = det_results[i].bbox.y;
                det_msg.faces[i].w = det_results[i].bbox.w;
                det_msg.faces[i].h = det_results[i].bbox.h;
                det_msg.faces[i].score = det_results[i].score;

                // 复制landmarks（5个点，10个float）
                for (int j = 0; j < 10; j++) {
                    det_msg.landmarks[i].points[j] = det_results[i].sparse_kps.points[j];
                }
            }

            ret = face_mq_send_detect(det2recog_mq, &det_msg);
            if (ret != RT_EOK) {
                cout << "[WARN] Failed to send detect msg, ret=" << ret << endl;
            }
        }

        // 5. OSD绘制检测结果
        cv::Mat osd_frame(osd_height, osd_width, CV_8UC4, cv::Scalar(0, 0, 0, 0));
        {
            ScopedTiming st("osd_draw", atoi(argv[4]));
            cv::rotate(osd_frame, osd_frame, cv::ROTATE_90_COUNTERCLOCKWISE);
            fd.draw_result(osd_frame, det_results, false);
            cv::rotate(osd_frame, osd_frame, cv::ROTATE_90_CLOCKWISE);
        }

        // 6. 显示
        {
            ScopedTiming st("osd_copy", atoi(argv[4]));
            memcpy(pic_vaddr, osd_frame.data, osd_width * osd_height * 4);
            kd_mpi_vo_chn_insert_frame(osd_id + 3, &vf_info);
            ret = kd_mpi_vicap_dump_release(vicap_dev, VICAP_CHN_ID_1, &dump_info);
            if (ret) {
                printf("kd_mpi_vicap_dump_release failed\n");
            }
        }

        frame_id++;
    }

    // 清理
    if (det2recog_mq) {
        rt_mq_delete(det2recog_mq);
    }
    vo_osd_release_block();
    vivcap_stop();

    ret = kd_mpi_sys_mmz_free(paddr, vaddr);
    if (ret) {
        std::cerr << "free ISP memory failed: ret=" << ret << endl;
    }
}

int main(int argc, char *argv[]) {
    cout << "========================================" << endl;
    cout << "  K230 Face Detection Process (Process 1)" << endl;
    cout << "  Built at " << __DATE__ << " " << __TIME__ << endl;
    cout << "========================================" << endl;

    if (argc != 6) {
        print_usage(argv[0]);
        return -1;
    }

    cout << "[INFO] kmodel: " << argv[1] << endl;
    cout << "[INFO] obj_thres: " << argv[2] << endl;
    cout << "[INFO] nms_thres: " << argv[3] << endl;
    cout << "[INFO] debug_mode: " << argv[4] << endl;
    cout << "[INFO] recog_mq: " << argv[5] << endl;
    cout << "========================================" << endl;

    // 启动视频处理线程
    std::thread thread_isp(video_proc, argv);

    cout << "[INFO] Detection process started. Press 'q' to stop." << endl;

    while (getchar() != 'q') {
        usleep(10000);
    }

    isp_stop = true;
    thread_isp.join();

    cout << "[INFO] Detection process exited." << endl;
    return 0;
}

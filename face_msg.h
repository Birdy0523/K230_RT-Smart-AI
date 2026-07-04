/**
 * @file face_msg.h
 * @brief 双进程人脸识别系统 - 进程间通信消息定义
 * @date 2026-07-02
 * 
 * 基于RT-Smart消息队列（rt_mq）实现进程间通信
 * 进程1（人脸检测）→ 进程2（人脸识别）
 */

#ifndef FACE_MSG_H
#define FACE_MSG_H

#include <rtthread.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 消息队列配置 */
#define FACE_MQ_NAME        "face_mq"       /* 消息队列名称 */
#define FACE_MQ_SIZE        1024            /* 消息队列长度（条） */
#define FACE_MQ_MSG_SIZE    512             /* 单条消息最大长度（字节） */

/* 最大人脸数 */
#define MAX_FACES           10

/* 人脸框结构体 */
typedef struct {
    int x1;                 /* 左上角x */
    int y1;                 /* 左上角y */
    int x2;                 /* 右下角x */
    int y2;                 /* 右下角y */
    float score;            /* 置信度 */
} face_box_t;

/* 人脸关键点结构体（5点） */
typedef struct {
    int x[5];               /* 左眼球、右眼球、鼻尖、左嘴角、右嘴角 */
    int y[5];
} face_landmarks_t;

/* 人脸检测结果消息 */
typedef struct {
    uint32_t frame_id;      /* 帧ID（用于同步） */
    uint32_t timestamp;     /* 时间戳（ms） */
    uint32_t face_count;    /* 检测到的人脸数 */
    face_box_t faces[MAX_FACES];           /* 人脸框列表 */
    face_landmarks_t landmarks[MAX_FACES]; /* 关键点列表 */
    uint8_t reserved[64];   /* 保留字段（对齐用） */
} face_detect_msg_t;

/* 人脸识别结果消息 */
typedef struct {
    uint32_t frame_id;      /* 帧ID（与检测结果对应） */
    uint32_t face_id;       /* 人脸ID（在faces[]中的索引） */
    char name[64];          /* 识别结果（人名或"Unknown"） */
    float similarity;       /* 相似度（0.0~1.0） */
    uint8_t feature[128];   /* 人脸特征向量（128维） */
} face_recog_msg_t;

/* 消息类型 */
typedef enum {
    MSG_TYPE_DETECT = 0,    /* 检测结果消息 */
    MSG_TYPE_RECOG = 1,     /* 识别结果消息 */
    MSG_TYPE_CMD = 2,       /* 控制命令消息 */
} msg_type_t;

/* 控制命令 */
typedef enum {
    CMD_REGISTER = 0,       /* 注册新人脸 */
    CMD_DELETE = 1,         /* 删除人脸 */
    CMD_QUIT = 2,           /* 退出程序 */
} cmd_t;

/* 通用消息头 */
typedef struct {
    msg_type_t type;        /* 消息类型 */
    uint32_t length;        /* 消息体长度 */
    uint8_t data[0];        /* 消息体（柔性数组） */
} face_msg_header_t;

/* 完整消息（用于发送） */
typedef struct {
    face_msg_header_t header;
    union {
        face_detect_msg_t detect;
        face_recog_msg_t recog;
        cmd_t cmd;
    } body;
} face_msg_t;

/* 消息队列操作接口 */

/**
 * @brief 创建消息队列（仅需调用一次）
 * @return rt_err_t: RT_EOK成功，其他失败
 */
rt_err_t face_mq_create(void);

/**
 * @brief 删除消息队列
 * @return rt_err_t: RT_EOK成功，其他失败
 */
rt_err_t face_mq_delete(void);

/**
 * @brief 发送检测结果消息
 * @param msg 检测结果消息指针
 * @return rt_err_t: RT_EOK成功，其他失败
 */
rt_err_t face_mq_send_detect(face_detect_msg_t *msg);

/**
 * @brief 接收检测结果消息
 * @param msg 检测结果消息指针（输出）
 * @param timeout 超时时间（tick），RT_WAITING_FOREVER表示永久等待
 * @return rt_err_t: RT_EOK成功，其他失败
 */
rt_err_t face_mq_recv_detect(face_detect_msg_t *msg, rt_int32_t timeout);

/**
 * @brief 发送识别结果消息
 * @param msg 识别结果消息指针
 * @return rt_err_t: RT_EOK成功，其他失败
 */
rt_err_t face_mq_send_recog(face_recog_msg_t *msg);

/**
 * @brief 接收识别结果消息
 * @param msg 识别结果消息指针（输出）
 * @param timeout 超时时间（tick）
 * @return rt_err_t: RT_EOK成功，其他失败
 */
rt_err_t face_mq_recv_recog(face_recog_msg_t *msg, rt_int32_t timeout);

#ifdef __cplusplus
}
#endif

#endif /* FACE_MSG_H */

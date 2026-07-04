/**
 * @file face_msg.c
 * @brief 人脸检测消息队列实现
 * @date 2026-07-02
 */

#include "face_msg.h"
#include <string.h>

static rt_mq_t face_mq = RT_NULL;  /* 消息队列句柄 */

rt_err_t face_mq_create(void)
{
    if (face_mq != RT_NULL)
    {
        rt_kprintf("[WARN] Message queue already created\n");
        return RT_EOK;
    }

    face_mq = rt_mq_create(FACE_MQ_NAME, 
                            sizeof(face_msg_t), 
                            FACE_MQ_SIZE, 
                            RT_IPC_FLAG_FIFO);
    if (face_mq == RT_NULL)
    {
        rt_kprintf("[ERROR] Failed to create message queue\n");
        return -RT_ERROR;
    }

    rt_kprintf("[INFO] Message queue created: %s (size=%d, msg_size=%d)\n", 
               FACE_MQ_NAME, FACE_MQ_SIZE, (int)sizeof(face_msg_t));
    return RT_EOK;
}

rt_err_t face_mq_delete(void)
{
    if (face_mq == RT_NULL)
    {
        rt_kprintf("[WARN] Message queue not created\n");
        return RT_EOK;
    }

    rt_mq_delete(face_mq);
    face_mq = RT_NULL;
    rt_kprintf("[INFO] Message queue deleted\n");
    return RT_EOK;
}

rt_err_t face_mq_send_detect(face_detect_msg_t *msg)
{
    face_msg_t send_msg;
    
    if (face_mq == RT_NULL)
    {
        rt_kprintf("[ERROR] Message queue not created\n");
        return -RT_ERROR;
    }

    memset(&send_msg, 0, sizeof(face_msg_t));
    send_msg.header.type = MSG_TYPE_DETECT;
    send_msg.header.length = sizeof(face_detect_msg_t);
    memcpy(&send_msg.body.detect, msg, sizeof(face_detect_msg_t));

    if (rt_mq_send(face_mq, &send_msg, sizeof(face_msg_t)) != RT_EOK)
    {
        rt_kprintf("[ERROR] Failed to send detect message\n");
        return -RT_ERROR;
    }

    return RT_EOK;
}

rt_err_t face_mq_recv_detect(face_detect_msg_t *msg, rt_int32_t timeout)
{
    face_msg_t recv_msg;
    
    if (face_mq == RT_NULL)
    {
        rt_kprintf("[ERROR] Message queue not created\n");
        return -RT_ERROR;
    }

    if (rt_mq_recv(face_mq, &recv_msg, sizeof(face_msg_t), timeout) != RT_EOK)
    {
        return -RT_ETIMEOUT;
    }

    if (recv_msg.header.type != MSG_TYPE_DETECT)
    {
        rt_kprintf("[WARN] Received non-detect message\n");
        return -RT_ERROR;
    }

    memcpy(msg, &recv_msg.body.detect, sizeof(face_detect_msg_t));
    return RT_EOK;
}

rt_err_t face_mq_send_recog(face_recog_msg_t *msg)
{
    face_msg_t send_msg;
    
    if (face_mq == RT_NULL)
    {
        rt_kprintf("[ERROR] Message queue not created\n");
        return -RT_ERROR;
    }

    memset(&send_msg, 0, sizeof(face_msg_t));
    send_msg.header.type = MSG_TYPE_RECOG;
    send_msg.header.length = sizeof(face_recog_msg_t);
    memcpy(&send_msg.body.recog, msg, sizeof(face_recog_msg_t));

    if (rt_mq_send(face_mq, &send_msg, sizeof(face_msg_t)) != RT_EOK)
    {
        rt_kprintf("[ERROR] Failed to send recog message\n");
        return -RT_ERROR;
    }

    return RT_EOK;
}

rt_err_t face_mq_recv_recog(face_recog_msg_t *msg, rt_int32_t timeout)
{
    face_msg_t recv_msg;
    
    if (face_mq == RT_NULL)
    {
        rt_kprintf("[ERROR] Message queue not created\n");
        return -RT_ERROR;
    }

    if (rt_mq_recv(face_mq, &recv_msg, sizeof(face_msg_t), timeout) != RT_EOK)
    {
        return -RT_ETIMEOUT;
    }

    if (recv_msg.header.type != MSG_TYPE_RECOG)
    {
        rt_kprintf("[WARN] Received non-recog message\n");
        return -RT_ERROR;
    }

    memcpy(msg, &recv_msg.body.recog, sizeof(face_recog_msg_t));
    return RT_EOK;
}

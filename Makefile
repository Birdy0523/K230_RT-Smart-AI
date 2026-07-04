# Makefile for K230 Face Recognition System
# Cross-compile for RT-Smart (K230)

# 交叉编译工具链（根据实际安装路径修改）
CROSS_COMPILE = riscv64-unknown-linux-gnu-
CC = $(CROSS_COMPILE)gcc
CXX = $(CROSS_COMPILE)g++
AR = $(CROSS_COMPILE)ar
STRIP = $(CROSS_COMPILE)strip

# 编译选项
CFLAGS = -Wall -O2 -g
CXXFLAGS = -Wall -O2 -g -std=c++11
LDFLAGS = -lnncase -lrtthread

# 头文件路径
INCLUDES = -I. \
           -I../k230_sdk/include \
           -I../k230_sdk/include/nncase

# 源文件
SRCS_C = face_msg.c \
         simple_demo.c

SRCS_CPP = face_detection_process.c \
           face_recognition_process.c

# 目标文件
OBJS_C = $(SRCS_C:.c=.o)
OBJS_CPP = $(SRCS_CPP:.cpp=.o)
OBJS = $(OBJS_C) $(OBJS_CPP)

# 目标程序
TARGET = face_recognition.elf

# 默认目标
all: $(TARGET)

# 链接
$(TARGET): $(OBJS)
	@echo "Linking $(TARGET)..."
	$(CXX) -o $(TARGET) $(OBJS) $(LDFLAGS)
	@echo "Build success: $(TARGET)"

# 编译C文件
%.o: %.c
	@echo "Compiling $<..."
	$(CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

# 编译C++文件
%.o: %.cpp
	@echo "Compiling $<..."
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

# 清理
clean:
	@echo "Cleaning..."
	rm -f $(OBJS) $(TARGET)
	@echo "Clean done"

# 安装到SD卡
install: $(TARGET)
	@echo "Installing to SD card..."
	# 修改为实际SD卡挂载路径
	cp $(TARGET) /mnt/sdcard/
	@echo "Install done"

# 伪目标
.PHONY: all clean install

# 帮助
help:
	@echo "K230 Face Recognition System - Build System"
	@echo ""
	@echo "Targets:"
	@echo "  all       - Build all targets (default)"
	@echo "  clean     - Clean object files"
	@echo "  install   - Install to SD card"
	@echo "  help      - Show this help"
	@echo ""
	@echo "Usage:"
	@echo "  1. Set CROSS_COMPILE to your toolchain path"
	@echo "  2. Set INCLUDES to your SDK include path"
	@echo "  3. Run 'make' to build"
	@echo "  4. Run 'make install' to deploy to SD card"

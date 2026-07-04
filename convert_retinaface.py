#!/usr/bin/env python3
"""
RetinaFace模型转换脚本 (ONNX → kmodel)

使用说明：
1. 在K230 SDK Docker环境中运行
2. 需要安装nncase 2.9.0
3. 准备校准数据集（100张人脸图片）

运行命令：
python convert_retinaface.py --model face_detection.onnx --dataset calib_images/ --output face_detection_320.kmodel --width 320 --height 320
"""

import os
import argparse
import numpy as np
from PIL import Image
import onnxsim
import onnx
import nncase
import shutil
import math

def parse_model_input_output(model_file, input_shape):
    """解析ONNX模型输入输出"""
    onnx_model = onnx.load(model_file)
    input_all = [node.name for node in onnx_model.graph.input]
    input_initializer = [node.name for node in onnx_model.graph.initializer]
    input_names = list(set(input_all) - set(input_initializer))
    input_tensors = [
        node for node in onnx_model.graph.input if node.name in input_names]

    inputs = []
    for _, e in enumerate(input_tensors):
        onnx_type = e.type.tensor_type
        input_dict = {}
        input_dict['name'] = e.name
        input_dict['dtype'] = onnx.mapping.TENSOR_TYPE_TO_NP_TYPE[onnx_type.elem_type]
        input_dict['shape'] = [(i.dim_value if i.dim_value != 0 else d) for i, d in zip(
            onnx_type.shape.dim, input_shape)]
        inputs.append(input_dict)

    return onnx_model, inputs


def onnx_simplify(model_file, dump_dir, input_shape):
    """简化ONNX模型"""
    onnx_model, inputs = parse_model_input_output(model_file, input_shape)
    onnx_model = onnx.shape_inference.infer_shapes(onnx_model)
    input_shapes = {}
    for input in inputs:
        input_shapes[input['name']] = input['shape']

    onnx_model, check = onnxsim.simplify(onnx_model, input_shapes=input_shapes)
    assert check, "Simplified ONNX model could not be validated"

    model_file = os.path.join(dump_dir, 'simplified.onnx')
    onnx.save_model(onnx_model, model_file)
    return model_file


def read_model_file(model_file):
    """读取模型文件"""
    with open(model_file, 'rb') as f:
        model_content = f.read()
    return model_content


def generate_calib_data(shape, batch, calib_dir):
    """生成校准数据（用于PTQ量化）"""
    img_paths = [os.path.join(calib_dir, p) for p in os.listdir(calib_dir)]
    data = []
    for i in range(batch):
        assert i < len(img_paths), f"calibration images not enough. Need {batch}, only {len(img_paths)} found."
        img_data = Image.open(img_paths[i]).convert('RGB')
        img_data = img_data.resize((shape[3], shape[2]), Image.BILINEAR)
        img_data = np.asarray(img_data, dtype=np.uint8)
        img_data = np.transpose(img_data, (2, 0, 1))
        data.append([img_data[np.newaxis, ...]])
    return np.array(data)


def convert_to_kmodel(args):
    """主转换函数"""
    # 创建临时目录
    dump_dir = 'tmp_retinaface'
    os.makedirs(dump_dir, exist_ok=True)

    # 更新参数为32倍数
    input_width = int(math.ceil(args.input_width / 32.0)) * 32
    input_height = int(math.ceil(args.input_height / 32.0)) * 32
    input_shape = [1, 3, input_height, input_width]

    print(f"[INFO] Input shape: {input_shape}")

    # 1. ONNX Simplify
    print("[STEP 1] ONNX Simplify...")
    model_file = onnx_simplify(args.model, dump_dir, input_shape)

    # 2. 配置编译参数
    print("[STEP 2] Configure compile options...")
    compile_options = nncase.CompileOptions()
    compile_options.target = args.target
    
    # 预处理参数
    compile_options.preprocess = True
    compile_options.swapRB = True  # BGR -> RGB
    compile_options.input_shape = input_shape
    compile_options.input_layout = "NCHW"
    
    # 输入参数（uint8格式）
    compile_options.input_type = 'uint8'
    compile_options.input_range = [0, 255]  # 反量化范围
    
    # 归一化参数
    compile_options.mean = [104, 117, 123]  # BGR均值
    compile_options.std = [1, 1, 1]

    # 量化类型
    compile_options.quant_type = args.quant_type

    # 3. 创建Compiler
    print("[STEP 3] Create compiler...")
    compiler = nncase.Compiler(compile_options)

    # 4. 导入ONNX模型
    print("[STEP 4] Import ONNX model...")
    model_content = read_model_file(model_file)
    import_options = nncase.ImportOptions()
    compiler.import_onnx(model_content, import_options)

    # 5. PTQ量化
    print("[STEP 5] PTQ quantization...")
    ptq_options = nncase.PTQTensorOptions()
    ptq_options.samples_count = args.calib_samples
    
    if args.ptq_option == 0:
        pass  # 默认uint8量化
    elif args.ptq_option == 1:
        ptq_options.calibrate_method = 'NoClip'
        ptq_options.w_quant_type = 'int16'
    elif args.ptq_option == 2:
        ptq_options.calibrate_method = 'NoClip'
        ptq_options.quant_type = 'int16'
    
    # 设置校准数据
    if os.path.exists(args.dataset):
        ptq_options.set_tensor_data(generate_calib_data(input_shape, ptq_options.samples_count, args.dataset))
    else:
        print(f"[WARNING] Dataset not found: {args.dataset}")
        print(f"[WARNING] Using random data for calibration (not recommended)")
        # 生成随机校准数据
        data = []
        for i in range(ptq_options.samples_count):
            data.append([np.random.randint(0, 256, input_shape).astype(np.uint8)])
        ptq_options.set_tensor_data(data)

    compiler.use_ptq(ptq_options)

    # 6. 编译
    print("[STEP 6] Compile...")
    compiler.compile()

    # 7. 保存kmodel
    print("[STEP 7] Save kmodel...")
    kmodel = compiler.gencode_tobytes()
    
    # 生成输出文件名
    base_name = os.path.splitext(args.output)[0]
    ext = ".kmodel"
    output_file = f"{base_name}_{input_width}x{input_height}.kmodel"
    
    with open(output_file, 'wb') as f:
        f.write(kmodel)
    
    print(f"[SUCCESS] kmodel saved to: {output_file}")
    print(f"[INFO] Model size: {len(kmodel) / 1024:.2f} KB")

    # 清理临时文件
    if os.path.exists(dump_dir):
        shutil.rmtree(dump_dir)
    if os.path.exists("./gmodel_dump_dir"):
        shutil.rmtree("./gmodel_dump_dir")

    return output_file


def main():
    parser = argparse.ArgumentParser(description='Convert RetinaFace ONNX to K230 kmodel')
    parser.add_argument('--model', type=str, required=True, help='ONNX model path')
    parser.add_argument('--dataset', type=str, required=True, help='Calibration dataset directory')
    parser.add_argument('--output', type=str, default='face_detection.kmodel', help='Output kmodel path')
    parser.add_argument('--target', type=str, default='k230', help='Target device (k230/cpu)')
    parser.add_argument('--input_width', type=int, default=320, help='Input width (must be multiple of 32)')
    parser.add_argument('--input_height', type=int, default=320, help='Input height (must be multiple of 32)')
    parser.add_argument('--quant_type', type=str, default='uint8', help='Quantization type (uint8/int16)')
    parser.add_argument('--ptq_option', type=int, default=0, help='PTQ option (0/1/2)')
    parser.add_argument('--calib_samples', type=int, default=100, help='Number of calibration samples')
    
    args = parser.parse_args()

    print("=" * 60)
    print("RetinaFace Model Conversion (ONNX → kmodel)")
    print("=" * 60)
    print(f"Model: {args.model}")
    print(f"Dataset: {args.dataset}")
    print(f"Output: {args.output}")
    print(f"Target: {args.target}")
    print(f"Input size: {args.input_width}x{args.input_height}")
    print(f"Quant type: {args.quant_type}")
    print("=" * 60)

    # 检查文件存在
    if not os.path.exists(args.model):
        print(f"[ERROR] Model file not found: {args.model}")
        return
    
    if not os.path.exists(args.dataset):
        print(f"[WARNING] Dataset directory not found: {args.dataset}")
        print(f"[WARNING] Will use random data for calibration")

    # 执行转换
    output_file = convert_to_kmodel(args)
    
    print("=" * 60)
    print("Conversion completed successfully!")
    print(f"Output: {output_file}")
    print("=" * 60)


if __name__ == '__main__':
    main()

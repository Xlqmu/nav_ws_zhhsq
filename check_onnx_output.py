#!/usr/bin/env python3
"""检查ONNX模型的输出格式"""

import onnxruntime as ort
import numpy as np

model_path = "/home/parallel-lines/zhsq_ws/models/ebike.onnx"

# 加载模型
session = ort.InferenceSession(model_path)

# 打印输入输出信息
print("=" * 60)
print("模型输入:")
for inp in session.get_inputs():
    print(f"  名称: {inp.name}")
    print(f"  形状: {inp.shape}")
    print(f"  类型: {inp.type}")
    print()

print("=" * 60)
print("模型输出:")
for out in session.get_outputs():
    print(f"  名称: {out.name}")
    print(f"  形状: {out.shape}")
    print(f"  类型: {out.type}")
    print()

# 创建测试输入
dummy_input = np.random.rand(1, 3, 640, 640).astype(np.float32)

# 运行推理
output = session.run(None, {"images": dummy_input})

print("=" * 60)
print("实际输出:")
for i, out in enumerate(output):
    print(f"  输出 {i}: shape = {out.shape}, dtype = {out.dtype}")
    print(f"  取值范围: [{out.min():.4f}, {out.max():.4f}]")
    
    # 如果是pose模型,可能有多个输出
    if i == 0:
        # 分析第一个输出(检测框)
        data = out[0]  # [11, 8400]
        print(f"\n  详细分析第一个输出:")
        print(f"    前4维(bbox)范围: [{data[:4].min():.2f}, {data[:4].max():.2f}]")
        print(f"    后7维(classes)范围: [{data[4:].min():.2f}, {data[4:].max():.2f}]")
        
        # 查看一个anchor的数据
        print(f"\n    样本anchor(第0个):")
        print(f"      {data[:, 0]}")
    print()

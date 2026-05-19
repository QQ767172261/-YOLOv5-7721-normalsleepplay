![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b85f957ec8884bca9970e144cd2a8d1c.jpeg)
人员行为数据集 yolo目标检测 睡觉，玩手机检测
该数据集包含7721张图片，标签为normal,sleep,play![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/bad7d430a6e749d988f62c87b79e9c4b.jpeg)



![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e6c0809bc2a94a36b40880069c66e099.png)
如何使用YOLOv5进行人员行为检测，特别是识别“睡觉”和“玩手机”的行为。以下是详细的步骤和代码示例。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3fdb06ff7b8243a5bcb2a0b794521159.png)

### 1. 数据集准备

#### 1.1. 数据集结构
确保你的数据集按照以下结构组织：

```
behavior_detection/
│
├── images/
│   ├── train/
│   ├── val/
│   └── test/
│
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
│
└── data.yaml
```

#### 1.2. 创建数据配置文件 (`data.yaml`)

```yaml
train: ./behavior_detection/images/train
val: ./behavior_detection/images/val
test: ./behavior_detection/images/test

nc: 3  # 类别数量（3类）
names: ['normal', 'sleep', 'play']  # 类别名称

# 下载数据集
download: ''
```

### 2. 安装YOLOv5
确保你已经安装了YOLOv5。YOLOv5是YOLO系列的最新版本之一，可以从Ultralytics的GitHub仓库中获取。

```bash
git clone https://github.com/ultralytics/yolov5.git
cd yolov5
pip install -r requirements.txt
```

### 3. 训练模型

#### 3.1. 配置训练
使用YOLOv5进行人员行为检测。以下是一个示例命令：

```bash
python train.py --data ./behavior_detection/data.yaml --img 640 --batch 16 --epochs 100 --name yolov5_custom_behavior_detection --weights yolov5s.pt
```

### 4. 评估模型

#### 4.1. 运行评估
在验证集上评估训练好的模型：

```bash
python val.py --data ./behavior_detection/data.yaml --weights runs/train/yolov5_custom_behavior_detection/weights/best.pt
```

#### 4.2. 可视化结果
你可以使用`val`命令的`--save`标志来可视化结果：

```bash
python val.py --data ./behavior_detection/data.yaml --weights runs/train/yolov5_custom_behavior_detection/weights/best.pt --save
```

### 5. 示例代码

#### 5.1. 数据预处理示例
```python
import cv2
import os

def resize_images(input_dir, output_dir, size=(640, 640)):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    for filename in os.listdir(input_dir):
        if filename.endswith(('.jpg', '.png', '.jpeg')):
            img_path = os.path.join(input_dir, filename)
            img = cv2.imread(img_path)
            img_resized = cv2.resize(img, size)
            output_path = os.path.join(output_dir, filename)
            cv2.imwrite(output_path, img_resized)

# 示例用法
resize_images('./behavior_detection/images/train', './behavior_detection/images/train_resized')
resize_images('./behavior_detection/images/val', './behavior_detection/images/val_resized')
resize_images('./behavior_detection/images/test', './behavior_detection/images/test_resized')
```

#### 5.2. 训练模型
```python
import torch

# 确保YOLOv5路径正确
YOLO_PATH = 'path/to/yolov5'

# 加载YOLOv5模型
model = torch.hub.load(YOLO_PATH, 'custom', path='runs/train/yolov5_custom_behavior_detection/weights/best.pt')

# 训练模型
model.train()
model.fit(data='behavior_detection/data.yaml', imgsz=640, batch=16, epochs=100)
```

#### 5.3. 评估模型
```python
# 加载训练好的模型
model = torch.hub.load(YOLO_PATH, 'custom', path='runs/train/yolov5_custom_behavior_detection/weights/best.pt')

# 评估模型
results = model.val(data='behavior_detection/data.yaml', weights='runs/train/yolov5_custom_behavior_detection/weights/best.pt', save=True)
print(results.metrics)
```

### 6. 其他建议

- **数据增强**：使用数据增强技术来提高模型的鲁棒性。YOLOv5支持多种数据增强方法，如翻转、旋转、裁剪等。
- **模型集成**：集成多个模型以提高性能。
- **模型量化**：量化模型以适应边缘设备。

### 7. 示例代码

#### 7.1. 数据预处理示例
```python
import cv2
import os

def resize_images(input_dir, output_dir, size=(640, 640)):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    for filename in os.listdir(input_dir):
        if filename.endswith(('.jpg', '.png', '.jpeg')):
            img_path = os.path.join(input_dir, filename)
            img = cv2.imread(img_path)
            img_resized = cv2.resize(img, size)
            output_path = os.path.join(output_dir, filename)
            cv2.imwrite(output_path, img_resized)

# 示例用法
resize_images('./behavior_detection/images/train', './behavior_detection/images/train_resized')
resize_images('./behavior_detection/images/val', './behavior_detection/images/val_resized')
resize_images('./behavior_detection/images/test', './behavior_detection/images/test_resized')
```

### 8. 运行和调试

确保你的环境配置正确，并且所有依赖项都已安装。运行模型训练和评估时，确保模型文件路径正确，并且数据集路径正确。



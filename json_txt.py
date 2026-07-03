import json
import os
from PIL import Image

# 类别与 YOLO 类别编号的映射
class_mapping = {
    'alcohol spray': 0,
    'glue stick': 1,
    'eraser': 2,
    'inkpot': 3,
    'stapler': 4,
    'marker': 5,
    'rollerball pen': 6,
    'scissors': 7,
    'clip': 8,
    'utility knife': 9,
}


def get_image_path(img_dir, json_file_name):
    """
    根据json文件的名称获取图像文件的路径，首先尝试.jpg扩展名，然后尝试.png扩展名。

    :param img_dir: 存放图像的文件夹路径
    :param json_file_name: json文件名（不带扩展名）
    :return: 图像文件的完整路径，如果找不到文件则返回None
    """
    # 先尝试 .jpg 扩展名
    img_path = os.path.join(img_dir, json_file_name + '.jpg')
    if os.path.exists(img_path):
        return img_path

    # 如果没有 .jpg 文件，尝试 .png 扩展名
    img_path = os.path.join(img_dir, json_file_name + '.png')
    if os.path.exists(img_path):
        return img_path

    # 如果两种扩展名的文件都不存在，则返回None
    return None


def convert_labelme_to_yolo_seg(json_file, img_dir, output_dir, class_mapping):
    """
    将 LabelMe 格式的标注文件转换为 YOLO 格式的分割标注（包含多边形）。

    :param json_file: 输入的 LabelMe JSON 文件路径
    :param img_dir: 存放图像的文件夹路径
    :param output_dir: 输出的 YOLO txt 文件夹路径
    :param class_mapping: 类别名称与 YOLO 类别编号的映射字典
    """
    with open(json_file, 'r') as f:
        data = json.load(f)

    # 根据json文件名推断图像文件名，先尝试jpg扩展名，再尝试png扩展名
    json_file_name = os.path.splitext(os.path.basename(json_file))[0]
    img_path = get_image_path(img_dir, json_file_name)

    if img_path is None:
        print(f"Warning: No image file found for {json_file_name}. Skipping this file.")
        return  # 如果找不到对应的图像文件，则跳过当前JSON文件

    # 打开图片，获取图像的宽度和高度
    with Image.open(img_path) as img:
        img_width, img_height = img.size

    # 为每张图像创建对应的 YOLO 格式的 txt 文件
    output_file = os.path.join(output_dir, json_file_name + '.txt')

    # 打开输出文件进行写入
    with open(output_file, 'w') as out_file:
        # 遍历所有标注框信息
        for shape in data['shapes']:
            label = shape['label']  # 获取物体的标签（类别名）
            points = shape['points']  # 获取标注框的多边形顶点坐标

            # 根据标签获取类别编号，如果类别不存在于映射字典中，跳过该物体
            class_id = class_mapping.get(label, -1)
            if class_id == -1:
                print(f"Unknown class: {label}")
                continue  # 如果类别未定义，跳过该物体

            # 归一化坐标
            normalized_points = []
            for point in points:
                x = point[0] / img_width
                y = point[1] / img_height
                normalized_points.append(f"{x} {y}")

            # 将类别ID和归一化的多边形坐标写入txt文件
            out_file.write(f"{class_id} " + " ".join(normalized_points) + "\n")


def process_all_json_files(input_dir, img_dir, output_dir, class_mapping):
    """
    批量处理指定目录下的所有JSON文件并转换为YOLO格式的txt文件（分割）。

    :param input_dir: 存放LabelMe JSON文件的文件夹路径
    :param img_dir: 存放图像的文件夹路径
    :param output_dir: 输出的YOLO txt文件夹路径
    :param class_mapping: 类别名称与 YOLO 类别编号的映射字典
    """
    # 遍历输入文件夹中的所有JSON文件
    for json_file in os.listdir(input_dir):
        if json_file.endswith('.json'):
            json_file_path = os.path.join(input_dir, json_file)
            # 调用转换函数处理每个JSON文件
            convert_labelme_to_yolo_seg(json_file_path, img_dir, output_dir, class_mapping)


# 输入的LabelMe标注文件夹路径
input_dir = r'E:\Segment\yolo_dataset\labels'
# 图像文件夹路径
img_dir = r'E:\Segment\yolo_dataset\images'  # 图像文件夹路径
# 输出的YOLO txt文件夹路径
output_dir = r'E:\Segment\yolo_dataset\txt'

# 执行批量处理
process_all_json_files(input_dir, img_dir, output_dir, class_mapping)
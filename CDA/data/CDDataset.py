"""
CD Dataset
"""
import os
from PIL import Image
import numpy as np
from torch.utils import data
import data.util as Util
from torch.utils.data import Dataset

"""
CD Dataset 
├─image
├─image_post
├─label
└─list
"""

IMG_FOLDER_NAME = 'A'
IMG_POST_FOLDER_NAME = 'B'
LABEL_FOLDER_NAME = 'label'
LIST_FOLDER_NAME = 'list'

label_suffix = ".png"

# 添加颜色到类别的映射
COLOR_MAPPING = {
    (255, 0, 0): 1,    # 红→类型1（出现）
    (0, 255, 0): 2,    # 绿→类型2（消失）
    (0, 0, 255): 3,    # 蓝→类型3（变大）
    (255, 255, 0): 4,  # 黄→类型4（缩小）
    (255, 0, 255): 5   # 品红→类型5（位移）
}

#list内存放image_name 构建读取图片名字函数
def load_img_name_list(dataset_path):
    img_name_list = np.loadtxt(dataset_path, dtype=np.str)
    if img_name_list.ndim == 2:
        return img_name_list[:, 0]
    return img_name_list


#获取各个文件夹的路径
def get_img_path(root_dir, img_name):
    return os.path.join(root_dir, IMG_FOLDER_NAME, img_name)

def get_img_post_path(root_dir, img_name):
    return os.path.join(root_dir, IMG_POST_FOLDER_NAME, img_name)

def get_label_path(root_dir, img_name):
    return os.path.join(root_dir, LABEL_FOLDER_NAME, img_name)


class CDDataset(Dataset):
    def __init__(self, root_dir, resolution=256, split='train', data_len=-1, label_transform=None):

        self.root_dir = root_dir
        self.resolution = resolution
        self.data_len = data_len
        self.split = split #train / val / test
        self.label_transform = label_transform

        self.color_mapping = COLOR_MAPPING

        self.list_path = os.path.join(self.root_dir, LIST_FOLDER_NAME, self.split + '.txt')

        self.img_name_list = load_img_name_list(self.list_path)

        self.dataset_len = len(self.img_name_list)

        if self.data_len <= 0:
            self.data_len = self.dataset_len
        else:
            self.data_len = min(self.dataset_len, self.data_len)

    def __len__(self):
        return self.data_len

    def __getitem__(self, index):
        A_path = get_img_path(self.root_dir, self.img_name_list[index % self.data_len])
        B_path = get_img_post_path(self.root_dir, self.img_name_list[index % self.data_len])

        img_A = Image.open(A_path).convert('RGB')
        img_B = Image.open(B_path).convert('RGB')

        L_path = get_label_path(self.root_dir, self.img_name_list[index % self.data_len])
        img_label = Image.open(L_path).convert("RGB")

        # 将RGB标签转换为多类别标签
        label_array = np.array(img_label)
        h, w, c = label_array.shape

        # 创建一个与原图大小相同的零矩阵作为多类别标签
        multi_class_label = np.zeros((h, w), dtype=np.uint8)

        # 遍历每个颜色映射，将对应颜色的像素设置为对应的类别
        for color, class_id in self.color_mapping.items():
            # 创建颜色掩码
            mask = np.all(label_array == color, axis=2)
            multi_class_label[mask] = class_id

        # 转换为PIL图像
        multi_class_label_img = Image.fromarray(multi_class_label)

        img_A = Util.transform_augment_cd(img_A, min_max=(-1, 1))
        img_B = Util.transform_augment_cd(img_B, min_max=(-1, 1))
        # 使用修改后的util.py中的函数处理多类别标签
        img_label = Util.transform_augment_label(multi_class_label_img)

        return {'A':img_A, 'B':img_B, 'L':img_label, 'Index':index}



if __name__ == '__main__':
    root_dir = '/data02/zht_vqa/change_detection/ddpm/LEVIR-CD256/'
    cddata = CDDataset(root_dir=root_dir)
    list_path = os.path.join(root_dir, 'list', 'train', '.txt')
    l = len(load_img_name_list)

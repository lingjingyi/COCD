import torchvision
import torch
import numpy as np

totensor = torchvision.transforms.ToTensor()


def transform_augment_cd(img, min_max=(0, 1)):
    img = totensor(img)
    ret_img = img * (min_max[1] - min_max[0]) + min_max[0]
    return ret_img


def transform_augment_label(img):
    """
    处理多类别标签图像

    Args:
        img: PIL图像，包含0-5的类别值

    Returns:
        torch.Tensor: 包含类别值的张量
    """
    # 将PIL图像转换为numpy数组
    label_array = np.array(img)

    # 转换为torch张量，保持原始类别值
    label_tensor = torch.from_numpy(label_array).long()

    return label_tensor
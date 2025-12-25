import os
import math
import numpy as np
import cv2
from torchvision.utils import make_grid


def tensor2img(tensor, out_type=np.uint8, min_max=(-1, 1)):
    '''
    Converts a torch Tensor into an image Numpy array
    Input: 4D(B,(3/1),H,W), 3D(C,H,W), or 2D(H,W), any range, RGB channel order
    Output: 3D(H,W,C) or 2D(H,W), [0,255], np.uint8 (default)
    '''
    tensor = tensor.squeeze().float().cpu().clamp_(*min_max)  # clamp
    tensor = (tensor - min_max[0]) / \
        (min_max[1] - min_max[0])  # to range [0,1]
    n_dim = tensor.dim()
    if n_dim == 4:
        n_img = len(tensor)
        img_np = make_grid(tensor, nrow=int(
            math.sqrt(n_img)), normalize=False).numpy()
        img_np = np.transpose(img_np, (1, 2, 0))  # HWC, RGB
    elif n_dim == 3:
        img_np = tensor.numpy()
        img_np = np.transpose(img_np, (1, 2, 0))  # HWC, RGB
    elif n_dim == 2:
        img_np = tensor.numpy()
    else:
        raise TypeError(
            'Only support 4D, 3D and 2D tensor. But received with dimension: {:d}'.format(n_dim))
    if out_type == np.uint8:
        img_np = (img_np * 255.0).round()
        # Important. Unlike matlab, numpy.unit8() WILL NOT round by default.
    return img_np.astype(out_type)


def visualize_cd_multi_class(pred_mask, gt_mask=None, class_colors=None, gt_is_colored=False):
    """
    将多类别变化检测结果可视化为彩色图像

    Args:
        pred_mask (numpy.ndarray): 预测的变化掩码，形状为 [H, W]，值为0-5
        gt_mask (numpy.ndarray, optional): 真实的变化掩码，形状为 [H, W]，值为0-5，或已经是彩色的 [H, W, 3]
        class_colors (list, optional): 类别颜色映射，默认为None
        gt_is_colored (bool, optional): 真实掩码是否已经是彩色的，默认为False

    Returns:
        tuple: (pred_vis, gt_vis) 可视化的预测和真实掩码（如果提供）
    """
    if class_colors is None:
        # 默认颜色映射
        class_colors = [
            [0, 0, 0],  # 背景
            [255, 0, 0],  # 出现
            [0, 255, 0],  # 消失
            [0, 0, 255],  # 变大
            [255, 255, 0],  # 缩小
            [255, 0, 255]  # 位移
        ]

    # 创建彩色预测掩码
    pred_vis = np.zeros((pred_mask.shape[0], pred_mask.shape[1], 3), dtype=np.uint8)
    for i in range(6):  # 6个类别（包括背景）
        pred_vis[pred_mask == i] = class_colors[i]

    # 处理真实掩码
    gt_vis = None
    if gt_mask is not None:
        if gt_is_colored and gt_mask.ndim == 3 and gt_mask.shape[2] == 3:
            # 如果真实掩码已经是彩色的，直接使用
            gt_vis = gt_mask
        else:
            # 否则，创建彩色真实掩码
            gt_vis = np.zeros((gt_mask.shape[0], gt_mask.shape[1], 3), dtype=np.uint8)
            for i in range(6):  # 6个类别（包括背景）
                gt_vis[gt_mask == i] = class_colors[i]

    return pred_vis, gt_vis


def save_cd_multi_class_results(img_A, img_B, pred_mask, gt_mask, save_path, filename):
    """
    保存多类别变化检测结果

    Args:
        img_A (numpy.ndarray): 第一张图像
        img_B (numpy.ndarray): 第二张图像
        pred_mask (numpy.ndarray): 预测的变化掩码
        gt_mask (numpy.ndarray): 真实的变化掩码
        save_path (str): 保存路径
        filename (str): 文件名
    """
    # 确保保存路径存在
    os.makedirs(save_path, exist_ok=True)

    # 可视化预测和真实掩码
    pred_vis, gt_vis = visualize_cd_multi_class(pred_mask, gt_mask)

    # 保存图像A和图像B
    save_img(img_A, os.path.join(save_path, f"{filename}_A.png"))
    save_img(img_B, os.path.join(save_path, f"{filename}_B.png"))

    # 保存预测掩码和真实掩码
    save_img(pred_vis, os.path.join(save_path, f"{filename}_pred.png"))
    if gt_vis is not None:
        save_img(gt_vis, os.path.join(save_path, f"{filename}_gt.png"))

    # 创建一个组合图像，包含所有结果
    h, w = img_A.shape[:2]
    combined = np.zeros((h, w * 4, 3), dtype=np.uint8)
    combined[:, 0:w] = img_A
    combined[:, w:2 * w] = img_B
    combined[:, 2 * w:3 * w] = pred_vis
    if gt_vis is not None:
        combined[:, 3 * w:4 * w] = gt_vis

    # 保存组合图像
    save_img(combined, os.path.join(save_path, f"{filename}_combined.png"))
    # 创建并保存类别图例（想要图例的话）
    #legend = create_class_legend()
    #save_img(legend, os.path.join(save_path, f"{filename}_legend.png"))

    return combined



def create_class_legend(class_names=None, class_colors=None, size=(200, 300)):
    """
    创建类别图例

    Args:
        class_names (list, optional): 类别名称列表
        class_colors (list, optional): 类别颜色列表
        size (tuple, optional): 图例大小

    Returns:
        numpy.ndarray: 图例图像
    """
    if class_names is None:
        class_names = ['背景', '出现', '消失', '变大', '缩小', '位移']

    if class_colors is None:
        class_colors = [
            [0, 0, 0],  # 背景
            [255, 0, 0],  # 出现
            [0, 255, 0],  # 消失
            [0, 0, 255],  # 变大
            [255, 255, 0],  # 缩小
            [255, 0, 255]  # 位移
        ]

    # 创建图例图像
    legend = np.ones((size[0], size[1], 3), dtype=np.uint8) * 255
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1
    line_height = 30

    for i, (name, color) in enumerate(zip(class_names, class_colors)):
        # 绘制颜色方块
        cv2.rectangle(legend, (10, 10 + i * line_height), (30, 30 + i * line_height), color, -1)

        # 绘制类别名称
        cv2.putText(legend, name, (40, 25 + i * line_height), font, font_scale, (0, 0, 0), thickness)

    return legend

def save_img(img, img_path, mode='RGB'):
    cv2.imwrite(img_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    # cv2.imwrite(img_path, img)

def save_feat(img, img_path, mode='RGB'):
    cv2.imwrite(img_path, cv2.applyColorMap(cv2.resize(img, (256,256), interpolation=cv2.INTER_CUBIC), cv2.COLORMAP_JET))
    # cv2.imwrite(img_path, cv2.resize(img, (256,256), interpolation=cv2.INTER_))
    # cv2.imwrite(img_path, img)


def calculate_psnr(img1, img2):
    # img1 and img2 have range [0, 255]
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    mse = np.mean((img1 - img2)**2)
    if mse == 0:
        return float('inf')
    return 20 * math.log10(255.0 / math.sqrt(mse))


def ssim(img1, img2):
    C1 = (0.01 * 255)**2
    C2 = (0.03 * 255)**2

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]  # valid
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) *
                                                            (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()


def calculate_ssim(img1, img2):
    '''calculate SSIM
    the same outputs as MATLAB's
    img1, img2: [0, 255]
    '''
    if not img1.shape == img2.shape:
        raise ValueError('Input images must have the same dimensions.')
    if img1.ndim == 2:
        return ssim(img1, img2)
    elif img1.ndim == 3:
        if img1.shape[2] == 3:
            ssims = []
            for i in range(3):
                ssims.append(ssim(img1, img2))
            return np.array(ssims).mean()
        elif img1.shape[2] == 1:
            return ssim(np.squeeze(img1), np.squeeze(img2))
    else:
        raise ValueError('Wrong input image dimensions.')

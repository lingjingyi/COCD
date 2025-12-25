import torch
import torch.nn as nn
from torch import Tensor, einsum
import torch.nn.functional as F
from misc.torchutils import class2one_hot, simplex


def cross_entropy(input, target, weight=None, reduction='mean', ignore_index=255):
    """
    logSoftmax_with_loss
    :param input: torch.Tensor, N*C*H*W
    :param target: torch.Tensor, N*1*H*W,/ N*H*W
    :param weight: torch.Tensor, C
    :return: torch.Tensor [0]
    """
    target = target.long()
    if target.dim() == 4:
        target = torch.squeeze(target, dim=1)
    if input.shape[-1] != target.shape[-1]:
        input = F.interpolate(input, size=target.shape[1:], mode='bilinear', align_corners=True)

    return F.cross_entropy(input=input, target=target, weight=weight,
                           ignore_index=ignore_index, reduction=reduction)


def multi_class_dice_loss(predicts, target, num_classes=6, weight=None):
    """
    多类别Dice损失
    :param predicts: 预测结果 N*C*H*W
    :param target: 标签 N*H*W
    :param num_classes: 类别数量
    :param weight: 各类别权重
    :return: 损失值
    """
    probs = torch.softmax(predicts, dim=1)
    target_one_hot = class2one_hot(target, num_classes)
    assert simplex(probs) and simplex(target_one_hot)

    # 计算每个类别的Dice系数
    dims = (0, 2, 3)  # batch, height, width维度上求和
    intersection = torch.sum(probs * target_one_hot, dims)  # 交集
    cardinality = torch.sum(probs + target_one_hot, dims)  # 并集
    dice_coef = (2. * intersection + 1e-5) / (cardinality + 1e-5)  # Dice系数

    # 应用类别权重（如果有）
    if weight is not None:
        if isinstance(weight, torch.Tensor):
            weight = weight.to(dice_coef.device)
        dice_coef = dice_coef * weight

    # 计算平均Dice损失
    dice_loss = 1 - dice_coef.mean()
    return dice_loss


def dice_loss(predicts, target, weight=None):
    """
    二分类Dice损失（保留向后兼容）
    """
    idc = [0, 1]
    probs = torch.softmax(predicts, dim=1)
    target = class2one_hot(target, 2)
    assert simplex(probs) and simplex(target)

    pc = probs[:, idc, ...].type(torch.float32)
    tc = target[:, idc, ...].type(torch.float32)
    intersection: Tensor = einsum("bcwh,bcwh->bc", pc, tc)
    union: Tensor = (einsum("bkwh->bk", pc) + einsum("bkwh->bk", tc))

    divided: Tensor = torch.ones_like(intersection) - (2 * intersection + 1e-10) / (union + 1e-10)

    loss = divided.mean()
    return loss


def ce_dice(input, target, weight=None):
    """
    CE和Dice损失的组合
    :param input: 预测结果
    :param target: 标签
    :param weight: 各类别权重
    :return: 组合损失
    """
    ce_loss = cross_entropy(input, target, weight=weight)
    if input.shape[1] > 2:  # 多类别情况
        dice_loss_ = multi_class_dice_loss(input, target, num_classes=input.shape[1], weight=weight)
    else:  # 二分类情况
        dice_loss_ = dice_loss(input, target)

    loss = 0.5 * ce_loss + 0.5 * dice_loss_
    return loss


def focal_loss(input, target, alpha=None, gamma=2.0, weight=None, reduction='mean'):
    """
    Focal Loss for multi-class classification
    :param input: 预测结果 N*C*H*W
    :param target: 标签 N*H*W
    :param alpha: 类别权重
    :param gamma: 聚焦参数
    :param reduction: 归约方式
    :return: 损失值
    """
    target = target.long()
    if target.dim() == 4:
        target = torch.squeeze(target, dim=1)
    if input.shape[-1] != target.shape[-1]:
        input = F.interpolate(input, size=target.shape[1:], mode='bilinear', align_corners=True)

    n, c, h, w = input.size()
    logpt = F.log_softmax(input, dim=1)
    logpt = logpt.transpose(1, 0).reshape(c, -1)
    target = target.view(-1)
    logpt = logpt[:, torch.arange(logpt.shape[1]), target]
    pt = logpt.exp()

    if alpha is not None:
        if isinstance(alpha, torch.Tensor):
            alpha = alpha.to(logpt.device)
        logpt = logpt * alpha[target]

    loss = -1 * (1 - pt) ** gamma * logpt

    if weight is not None:
        if isinstance(weight, torch.Tensor):
            weight = weight.to(loss.device)
        loss = loss * weight[target]

    if reduction == 'none':
        return loss
    elif reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    else:
        raise ValueError(f"Invalid reduction mode: {reduction}")


def hybrid_loss(predictions, target, weight=[0, 2, 0.2, 0.2, 0.2, 0.2]):
    """Calculating the loss"""
    loss = 0

    # gamma=0, alpha=None --> CE
    # focal = FocalLoss(gamma=0, alpha=None)
    # ssim = SSIM()

    for i, prediction in enumerate(predictions):
        bce = cross_entropy(prediction, target)
        dice = multi_class_dice_loss(prediction, target, num_classes=prediction.shape[1])
        # ssimloss = ssim(prediction, target)
        loss += weight[i] * (bce + dice)  # - ssimloss

    return loss


def combined_loss(predictions, target, cls_target=None, seg_weight=0.7, cls_weight=0.3):
    """
    组合损失函数，同时处理分割和分类任务
    :param predictions: 模型预测结果 [B, C, H, W]
    :param target: 分割标签 [B, H, W]
    :param cls_target: 分类标签 [B]
    :param seg_weight: 分割损失权重
    :param cls_weight: 分类损失权重
    :return: 组合损失
    """
    # 分割损失 - 使用Focal Loss和Dice Loss的组合
    focal = focal_loss(predictions, target, gamma=2.0, alpha=None)
    dice = multi_class_dice_loss(predictions, target, num_classes=predictions.shape[1])
    seg_loss = 0.5 * focal + 0.5 * dice

    # 如果没有提供分类标签，只返回分割损失
    if cls_target is None:
        return seg_loss

    # 提取分类预测
    batch_size = predictions.size(0)
    num_classes = predictions.size(1)

    # 获取非背景类别的平均概率
    cls_pred = []
    for b in range(batch_size):
        cls_probs = []
        for c in range(1, num_classes):  # 跳过背景类别
            class_prob = torch.mean(predictions[b, c])
            cls_probs.append(class_prob)
        cls_pred.append(torch.stack(cls_probs))

    cls_pred = torch.stack(cls_pred)  # [B, 5]

    # 分类损失 - 使用Focal Loss
    cls_loss = focal_loss(cls_pred, cls_target, gamma=2.0, alpha=None)

    # 组合损失
    total_loss = seg_weight * seg_loss + cls_weight * cls_loss

    return total_loss


class BCL(nn.Module):
    """
    batch-balanced contrastive loss
    no-change，1
    change，-1
    """

    def __init__(self, margin=2.0):
        super(BCL, self).__init__()
        self.margin = margin

    def forward(self, distance, label):
        label[label == 1] = -1
        label[label == 0] = 1

        mask = (label != 255).float()
        distance = distance * mask

        pos_num = torch.sum((label == 1).float()) + 0.0001
        neg_num = torch.sum((label == -1).float()) + 0.0001

        loss_1 = torch.sum((1 + label) / 2 * torch.pow(distance, 2)) / pos_num
        loss_2 = torch.sum((1 - label) / 2 *
                           torch.pow(torch.clamp(self.margin - distance, min=0.0), 2)
                           ) / neg_num
        loss = loss_1 + loss_2
        return loss


class HybridLoss(nn.Module):
    """
    混合损失函数，结合多种损失函数
    """

    def __init__(self, num_classes=6, alpha=0.25, gamma=2.0, seg_weight=0.7, cls_weight=0.3):
        super(HybridLoss, self).__init__()
        self.num_classes = num_classes
        self.alpha = alpha
        self.gamma = gamma
        self.seg_weight = seg_weight
        self.cls_weight = cls_weight

        # 类别权重 - 根据类别不平衡情况设置
        self.class_weights = torch.tensor([1.0, 2.0, 2.0, 2.0, 2.0, 2.0])  # 增加变化类别的权重

    def forward(self, predictions, target, cls_target=None):
        """
        前向传播
        :param predictions: 模型预测结果 [B, C, H, W]
        :param target: 分割标签 [B, H, W]
        :param cls_target: 分类标签 [B]
        :return: 总损失
        """
        # 1. 分割损失
        # Focal Loss
        focal = focal_loss(predictions, target, gamma=self.gamma, alpha=self.alpha)

        # Dice Loss
        dice = multi_class_dice_loss(predictions, target, num_classes=self.num_classes)

        # 带权重的交叉熵损失
        ce = cross_entropy(predictions, target, weight=self.class_weights.to(predictions.device))

        # 组合分割损失
        seg_loss = 0.4 * focal + 0.3 * dice + 0.3 * ce

        if cls_target is None:
            return seg_loss

        # 2. 分类损失
        batch_size = predictions.size(0)
        cls_pred = []

        # 提取分类预测
        for b in range(batch_size):
            cls_probs = []
            for c in range(1, self.num_classes):
                # 使用最大池化而不是平均池化，以捕获最显著的变化
                class_prob = torch.max(predictions[b, c])
                cls_probs.append(class_prob)
            cls_pred.append(torch.stack(cls_probs))

        cls_pred = torch.stack(cls_pred)  # [B, 5]

        # 分类Focal Loss
        cls_loss = focal_loss(cls_pred, cls_target, gamma=self.gamma, alpha=self.alpha)

        # 3. 总损失
        total_loss = self.seg_weight * seg_loss + self.cls_weight * cls_loss

        return total_loss
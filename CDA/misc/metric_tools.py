import numpy as np


###################       metrics      ###################
class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.initialized = False
        self.val = None
        self.avg = None
        self.sum = None
        self.count = None

    def initialize(self, val, weight):
        self.val = val
        self.avg = val
        self.sum = val * weight
        self.count = weight
        self.initialized = True

    def update(self, val, weight=1):
        if not self.initialized:
            self.initialize(val, weight)
        else:
            self.add(val, weight)

    def add(self, val, weight):
        self.val = val
        self.sum += val * weight
        self.count += weight
        self.avg = self.sum / self.count

    def value(self):
        return self.val

    def average(self):
        return self.avg

    def get_scores(self):
        scores_dict = cm2score(self.sum)
        return scores_dict

    def clear(self):
        self.initialized = False


###################      cm metrics      ###################
class ConfuseMatrixMeter(AverageMeter):
    """Computes and stores the average and current value"""

    def __init__(self, n_class, class_names=None):
        super(ConfuseMatrixMeter, self).__init__()
        self.n_class = n_class
        self.cls_confusion_matrix = np.zeros((n_class - 1, n_class - 1))  # 图像级分类混淆矩阵

        # 设置默认的类别名称，如果没有提供
        if class_names is None:
            self.class_names = ['背景', '出现', '消失', '变大', '缩小', '位移'][:n_class]
        else:
            self.class_names = class_names

    def update_cm(self, pr, gt, weight=1):
        """获得当前混淆矩阵，并计算当前F1得分，并更新混淆矩阵"""
        val = get_confuse_matrix(num_classes=self.n_class, label_gts=gt, label_preds=pr)
        self.update(val, weight)
        current_score = cm2F1(val)
        return current_score

    def update_cls_confusion_matrix(self, gt_cls, pred_cls):
        """
        更新图像级分类的混淆矩阵
        :param gt_cls: 真实图像级标签 [B]
        :param pred_cls: 预测图像级标签 [B]
        """
        # 将标签转换为0-based索引（去除背景类别）
        gt_cls = gt_cls - 1
        pred_cls = pred_cls - 1

        # 计算混淆矩阵
        cm = np.zeros((self.n_class - 1, self.n_class - 1))
        for i in range(len(gt_cls)):
            if gt_cls[i] >= 0 and pred_cls[i] >= 0:  # 确保标签有效
                cm[gt_cls[i], pred_cls[i]] += 1
        self.cls_confusion_matrix += cm

    def get_scores(self):
        scores_dict = cm2score(self.sum, self.class_names)

        # 添加图像级分类指标
        if self.cls_confusion_matrix.sum() > 0:
            cls_scores = self._get_cls_metrics()
            scores_dict.update(cls_scores)

        return scores_dict

    def _get_cls_metrics(self):
        """获取图像级分类评估指标"""
        if self.cls_confusion_matrix.sum() == 0:
            return {}

        tp = np.diag(self.cls_confusion_matrix)
        sum_a1 = np.sum(self.cls_confusion_matrix, axis=1)
        sum_a0 = np.sum(self.cls_confusion_matrix, axis=0)

        acc = tp.sum() / (self.cls_confusion_matrix.sum() + np.finfo(np.float32).eps)
        recall = tp / (sum_a1 + np.finfo(np.float32).eps)
        precision = tp / (sum_a0 + np.finfo(np.float32).eps)
        f1 = 2 * recall * precision / (recall + precision + np.finfo(np.float32).eps)

        # 计算平均值
        mean_precision = precision.mean()
        mean_recall = recall.mean()
        mean_f1 = f1.mean()

        # 创建指标字典
        metrics = {
            'cls_acc': acc,
            'cls_mean_pre': mean_precision,
            'cls_mean_rec': mean_recall,
            'cls_mean_f1': mean_f1
        }

        # 添加每个类别的指标
        for i in range(1, self.n_class):
            metrics[f'cls_precision_{self.class_names[i]}'] = precision[i - 1]
            metrics[f'cls_recall_{self.class_names[i]}'] = recall[i - 1]
            metrics[f'cls_f1_{self.class_names[i]}'] = f1[i - 1]

        return metrics

    def get_formatted_metrics(self):
        """获取格式化的评估指标字符串，包括分割和图像级分类指标"""
        # 获取分割指标
        seg_metrics = get_multi_class_metrics(self.sum, self.class_names)

        # 获取图像级分类指标
        cls_metrics = self._get_cls_metrics()

        # 构建输出字符串
        result = "分割评估指标:\n"
        result += seg_metrics

        # 添加图像级分类指标
        if cls_metrics:
            result += "\n图像级分类评估指标:\n"
            result += f"整体精度: {cls_metrics['cls_acc']:.4f}\n"
            result += f"平均F1: {cls_metrics['cls_mean_f1']:.4f}\n\n"
            result += "各类别分类指标详情:\n"
            result += "类别      | F1       | 精确率   | 召回率\n"
            result += "---------+----------+----------+----------\n"

            for i in range(1, self.n_class):
                result += f"{self.class_names[i]:<8} | "
                result += f"{cls_metrics[f'cls_f1_{self.class_names[i]}']:.4f}   | "
                result += f"{cls_metrics[f'cls_precision_{self.class_names[i]}']:.4f}   | "
                result += f"{cls_metrics[f'cls_recall_{self.class_names[i]}']:.4f}\n"

        return result

    def clear(self):
        """清除所有混淆矩阵"""
        super(ConfuseMatrixMeter, self).clear()
        self.cls_confusion_matrix = np.zeros((self.n_class - 1, self.n_class - 1))


def harmonic_mean(xs):
    harmonic_mean = len(xs) / sum((x + 1e-6) ** -1 for x in xs)
    return harmonic_mean


def cm2F1(confusion_matrix):
    hist = confusion_matrix
    n_class = hist.shape[0]
    tp = np.diag(hist)
    sum_a1 = hist.sum(axis=1)
    sum_a0 = hist.sum(axis=0)
    # ---------------------------------------------------------------------- #
    # 1. Accuracy & Class Accuracy
    # ---------------------------------------------------------------------- #
    acc = tp.sum() / (hist.sum() + np.finfo(np.float32).eps)

    # recall
    recall = tp / (sum_a1 + np.finfo(np.float32).eps)
    # acc_cls = np.nanmean(recall)

    # precision
    precision = tp / (sum_a0 + np.finfo(np.float32).eps)

    # F1 score
    F1 = 2 * recall * precision / (recall + precision + np.finfo(np.float32).eps)
    mean_F1 = np.nanmean(F1[1:]) if n_class > 1 else 0.0
    return mean_F1


def get_multi_class_metrics(confusion_matrix, class_names=None):
    """
    计算多类别评估指标并返回格式化结果
    :param confusion_matrix: 混淆矩阵
    :param class_names: 类别名称列表，默认为None
    :return: 格式化的评估指标字符串
    """
    if class_names is None:
        class_names = ['背景', '出现', '消失', '变大', '缩小', '位移']

    hist = confusion_matrix
    n_class = hist.shape[0]
    tp = np.diag(hist)
    sum_a1 = hist.sum(axis=1)
    sum_a0 = hist.sum(axis=0)

    # 计算各项指标
    acc = tp.sum() / (hist.sum() + np.finfo(np.float32).eps)
    recall = tp / (sum_a1 + np.finfo(np.float32).eps)
    precision = tp / (sum_a0 + np.finfo(np.float32).eps)
    F1 = 2 * recall * precision / (recall + precision + np.finfo(np.float32).eps)
    mean_F1 = np.nanmean(F1[1:]) if n_class > 1 else 0.0
    iu = tp / (sum_a1 + sum_a0 - tp + np.finfo(np.float32).eps)
    mean_iu = np.nanmean(iu[1:]) if n_class > 1 else 0.0

    # 计算前景类别（非背景）平均指标
    if n_class > 1:
        fg_precision = precision[1:].mean()
        fg_recall = recall[1:].mean()
        fg_iu = iu[1:].mean()
        fg_F1 = F1[1:].mean()
    else:
        fg_precision = fg_recall = fg_iu = fg_F1 = 0.0

    # 格式化输出
    result = f"整体精度: {acc:.4f}\n"
    result += f"平均IoU: {mean_iu:.4f}\n"
    result += f"平均F1: {mean_F1:.4f}\n\n"
    result += "各类别指标详情:\n"
    result += "类别      | IoU      | F1       | 精确率   | 召回率\n"
    result += "---------+----------+----------+----------+----------\n"

    for i in range(1, n_class):
        result += f"{class_names[i]:<8} | {iu[i]:.4f}   | {F1[i]:.4f}   | {precision[i]:.4f}   | {recall[i]:.4f}\n"

    if n_class > 1:
        result += "\n前景类别平均指标 (不含背景):\n"
        result += f"IoU: {fg_iu:.4f}, F1: {fg_F1:.4f}, 精确率: {fg_precision:.4f}, 召回率: {fg_recall:.4f}\n"

    return result


def cm2score(confusion_matrix, class_names=None):
    """
    计算混淆矩阵中的各项评估指标
    :param confusion_matrix: 混淆矩阵
    :param class_names: 类别名称列表，默认为None
    :return: 包含各项评估指标的字典
    """
    if class_names is None:
        class_names = ['背景', '出现', '消失', '变大', '缩小', '位移']

    hist = confusion_matrix
    n_class = hist.shape[0]
    tp = np.diag(hist)
    sum_a1 = hist.sum(axis=1)
    sum_a0 = hist.sum(axis=0)
    # ---------------------------------------------------------------------- #
    # 1. Accuracy & Class Accuracy
    # ---------------------------------------------------------------------- #
    acc = tp.sum() / (hist.sum() + np.finfo(np.float32).eps)

    # recall
    recall = tp / (sum_a1 + np.finfo(np.float32).eps)
    # acc_cls = np.nanmean(recall)

    # precision
    precision = tp / (sum_a0 + np.finfo(np.float32).eps)

    # F1 score
    F1 = 2 * recall * precision / (recall + precision + np.finfo(np.float32).eps)
    mean_F1 = np.nanmean(F1[1:]) if n_class > 1 else 0.0
    # ---------------------------------------------------------------------- #
    # 2. Frequency weighted Accuracy & Mean IoU
    # ---------------------------------------------------------------------- #
    iu = tp / (sum_a1 + hist.sum(axis=0) - tp + np.finfo(np.float32).eps)
    mean_iu = np.nanmean(iu)

    freq = sum_a1 / (hist.sum() + np.finfo(np.float32).eps)
    fwavacc = (freq[freq > 0] * iu[freq > 0]).sum()

    # 计算前景类别（非背景）平均指标
    if n_class > 1:
        fg_precision = precision[1:].mean()
        fg_recall = recall[1:].mean()
        fg_iu = iu[1:].mean()
        fg_F1 = F1[1:].mean()
    else:
        fg_precision = fg_recall = fg_iu = fg_F1 = 0.0

    # 创建索引和带类别名的索引
    cls_iou = dict(zip(['iou_' + str(i) for i in range(1, n_class)], iu[1:])) if n_class > 1 else {}
    cls_precision = dict(zip(['precision_' + str(i) for i in range(1, n_class)], precision[1:])) if n_class > 1 else {}
    cls_recall = dict(zip(['recall_' + str(i) for i in range(1, n_class)], recall[1:])) if n_class > 1 else {}
    cls_F1 = dict(zip(['F1_' + str(i) for i in range(1, n_class)], F1[1:])) if n_class > 1 else {}

    # 使用类别名称创建更具可读性的索引
    named_cls_iou = dict(zip([f'IoU_{class_names[i]}' for i in range(1, n_class)], iu[1:])) if n_class > 1 else {}
    named_cls_precision = dict(
        zip([f'precision_{class_names[i]}' for i in range(1, n_class)], precision[1:])) if n_class > 1 else {}
    named_cls_recall = dict(
        zip([f'recall_{class_names[i]}' for i in range(1, n_class)], recall[1:])) if n_class > 1 else {}
    named_cls_F1 = dict(zip([f'F1_{class_names[i]}' for i in range(1, n_class)], F1[1:])) if n_class > 1 else {}

    # 创建包含所有评估指标的字典
    score_dict = {
        'acc': acc,
        'miou': mean_iu,
        'mf1': mean_F1,
        'fwavacc': fwavacc,
        'fg_precision': fg_precision,
        'fg_recall': fg_recall,
        'fg_iou': fg_iu,
        'fg_f1': fg_F1
    }

    # 添加所有指标
    score_dict.update(cls_iou)
    score_dict.update(cls_F1)
    score_dict.update(cls_precision)
    score_dict.update(cls_recall)

    # 添加带类别名称的指标
    score_dict.update(named_cls_iou)
    score_dict.update(named_cls_F1)
    score_dict.update(named_cls_precision)
    score_dict.update(named_cls_recall)

    return score_dict


def get_confuse_matrix(num_classes, label_gts, label_preds):
    """计算一组预测的混淆矩阵"""

    def __fast_hist(label_gt, label_pred):
        """
        Collect values for Confusion Matrix
        For reference, please see: https://en.wikipedia.org/wiki/Confusion_matrix
        :param label_gt: <np.array> ground-truth
        :param label_pred: <np.array> prediction
        :return: <np.ndarray> values for confusion matrix
        """
        mask = (label_gt >= 0) & (label_gt < num_classes)
        hist = np.bincount(num_classes * label_gt[mask].astype(int) + label_pred[mask],
                           minlength=num_classes ** 2).reshape(num_classes, num_classes)
        return hist

    confusion_matrix = np.zeros((num_classes, num_classes))
    for lt, lp in zip(label_gts, label_preds):
        confusion_matrix += __fast_hist(lt.flatten(), lp.flatten())
    return confusion_matrix


def get_mIoU(num_classes, label_gts, label_preds, class_names=None):
    confusion_matrix = get_confuse_matrix(num_classes, label_gts, label_preds)
    score_dict = cm2score(confusion_matrix, class_names)
    return score_dict['miou']

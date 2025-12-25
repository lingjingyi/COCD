import torch
import numpy as np


# segment metric

def calcuate_confusion_matrix(num_class: int, gt: torch.tensor, pred: torch.tensor):
    '''
    计算混淆矩阵
    :param num_class: 类别数量
    :param gt: 真实标签
    :param pred: 预测标签
    :return: 混淆矩阵
    '''
    gt_vector = gt.flatten()
    pred_vector = pred.flatten()
    # 验证标签值是否正确
    mask = (gt_vector >= 0) & (gt_vector < num_class)
    # 计算混淆矩阵
    cm = torch.bincount(num_class * gt_vector[mask].to(dtype=int) + pred_vector[mask],
                        minlength=num_class ** 2).reshape(num_class, num_class)
    return cm


class segmengtion_metric(object):
    def __init__(self, num_class: int, device: str, class_names=None):
        self.num_class = num_class
        self.device = device
        self.confusion_matrix = torch.zeros((self.num_class, self.num_class)).to(self.device)
        self.cls_confusion_matrix = torch.zeros((self.num_class - 1, self.num_class - 1)).to(self.device)  # 图像级分类混淆矩阵

        # 设置默认的类别名称，如果没有提供
        if class_names is None:
            self.class_names = ['背景', '出现', '消失', '变大', '缩小', '位移'][:num_class]
        else:
            self.class_names = class_names

    def clear(self):
        self.confusion_matrix = torch.zeros((self.num_class, self.num_class)).to(self.device)
        self.cls_confusion_matrix = torch.zeros((self.num_class - 1, self.num_class - 1)).to(self.device)

    def update_confusion_matrix(self, gt, pred):
        cm = calcuate_confusion_matrix(self.num_class, gt, pred)
        self.confusion_matrix += cm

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
        cm = torch.zeros((self.num_class - 1, self.num_class - 1), device=self.device)
        for i in range(len(gt_cls)):
            if gt_cls[i] >= 0 and pred_cls[i] >= 0:  # 确保标签有效
                cm[gt_cls[i], pred_cls[i]] += 1
        self.cls_confusion_matrix += cm

    def get_matrix_per_batch(self, gt, pred):
        confusion_matrix = calcuate_confusion_matrix(self.num_class, gt, pred)
        # 真正例 tp
        tp = torch.diag(confusion_matrix)
        # 全部真实标签 tp+fn
        sum_a1 = torch.sum(confusion_matrix, dim=1)
        # 全部预测为正例标签 tp+fp
        sum_a0 = torch.sum(confusion_matrix, dim=0)

        # accuracy
        acc = tp.sum() / (confusion_matrix.sum() + torch.finfo(type=torch.float32).eps)
        # recall
        recall = tp / (sum_a1 + torch.finfo(type=torch.float32).eps)
        # precision
        precision = tp / (sum_a0 + torch.finfo(type=torch.float32).eps)
        # F1 score
        f1 = (2 * recall * precision) / (recall + precision + torch.finfo(type=torch.float32).eps)
        # IoU
        iou = tp / (sum_a1 + sum_a0 - tp + torch.finfo(type=torch.float32).eps)

        # each class metric with descriptive keys
        cls_precision = dict(zip([f'precision_{self.class_names[i]}' for i in range(1, self.num_class)],
                                 precision[1:])) if self.num_class > 1 else {}
        cls_recall = dict(zip([f'recall_{self.class_names[i]}' for i in range(1, self.num_class)],
                              recall[1:])) if self.num_class > 1 else {}
        cls_f1 = dict(
            zip([f'F1_{self.class_names[i]}' for i in range(1, self.num_class)], f1[1:])) if self.num_class > 1 else {}
        cls_iou = dict(zip([f'IoU_{self.class_names[i]}' for i in range(1, self.num_class)],
                           iou[1:])) if self.num_class > 1 else {}

        # 保留原有键名格式的指标，保证向后兼容
        traditional_cls_precision = dict(zip(['pre_class[{}]'.format(i) for i in range(1, self.num_class)],
                                             precision[1:])) if self.num_class > 1 else {}
        traditional_cls_recall = dict(zip(['rec_class[{}]'.format(i) for i in range(1, self.num_class)],
                                          recall[1:])) if self.num_class > 1 else {}
        traditional_cls_f1 = dict(zip(['f1_class[{}]'.format(i) for i in range(1, self.num_class)],
                                      f1[1:])) if self.num_class > 1 else {}
        traditional_cls_iou = dict(zip(['iou_class[{}]'.format(i) for i in range(1, self.num_class)],
                                       iou[1:])) if self.num_class > 1 else {}

        # average metric, ignore non-exist classes
        mean_precision = precision[1:].mean() if self.num_class > 1 else precision.mean()
        mean_recall = recall[1:].mean() if self.num_class > 1 else recall.mean()
        mean_iou = iou[1:].mean() if self.num_class > 1 else iou.mean()
        mean_f1 = f1[1:].mean() if self.num_class > 1 else f1.mean()

        # 创建细粒度的指标类别分组
        score_dict_batch = {
            'acc': acc,
            'mean_pre': mean_precision,
            'mean_rec': mean_recall,
            'mIoU': mean_iou,
            'mF1': mean_f1
        }

        # 添加所有指标
        score_dict_batch.update(traditional_cls_precision)
        score_dict_batch.update(traditional_cls_recall)
        score_dict_batch.update(traditional_cls_iou)
        score_dict_batch.update(traditional_cls_f1)

        # 添加带有类别名称的指标
        score_dict_batch.update(cls_precision)
        score_dict_batch.update(cls_recall)
        score_dict_batch.update(cls_iou)
        score_dict_batch.update(cls_f1)

        return score_dict_batch

    def get_cls_metrics_per_batch(self, gt_cls, pred_cls):
        """
        计算图像级分类的评估指标
        :param gt_cls: 真实图像级标签 [B]
        :param pred_cls: 预测图像级标签 [B]
        :return: 包含评估指标的字典
        """
        # 将标签转换为0-based索引（去除背景类别）
        gt_cls = gt_cls - 1
        pred_cls = pred_cls - 1

        # 计算混淆矩阵
        cm = torch.zeros((self.num_class - 1, self.num_class - 1), device=self.device)
        for i in range(len(gt_cls)):
            if gt_cls[i] >= 0 and pred_cls[i] >= 0:  # 确保标签有效
                cm[gt_cls[i], pred_cls[i]] += 1

        # 计算各项指标
        tp = torch.diag(cm)
        sum_a1 = torch.sum(cm, dim=1)
        sum_a0 = torch.sum(cm, dim=0)

        # 准确率
        acc = tp.sum() / (cm.sum() + torch.finfo(type=torch.float32).eps)
        # 召回率
        recall = tp / (sum_a1 + torch.finfo(type=torch.float32).eps)
        # 精确率
        precision = tp / (sum_a0 + torch.finfo(type=torch.float32).eps)
        # F1分数
        f1 = (2 * recall * precision) / (recall + precision + torch.finfo(type=torch.float32).eps)

        # 计算平均值
        mean_precision = precision.mean()
        mean_recall = recall.mean()
        mean_f1 = f1.mean()

        # 创建指标字典
        score_dict = {
            'cls_acc': acc,
            'cls_mean_pre': mean_precision,
            'cls_mean_rec': mean_recall,
            'cls_mean_f1': mean_f1
        }

        # 添加每个类别的指标
        for i in range(1, self.num_class):
            score_dict[f'cls_precision_{self.class_names[i]}'] = precision[i - 1]
            score_dict[f'cls_recall_{self.class_names[i]}'] = recall[i - 1]
            score_dict[f'cls_f1_{self.class_names[i]}'] = f1[i - 1]

        return score_dict

    def get_metric_dict_per_epoch(self):
        # 获取分割评估指标
        seg_metrics = self._get_seg_metrics()

        # 获取图像级分类评估指标
        cls_metrics = self._get_cls_metrics()

        # 合并指标
        metrics = {**seg_metrics, **cls_metrics}

        return metrics

    def _get_seg_metrics(self):
        """获取分割评估指标"""
        tp = torch.diag(self.confusion_matrix)
        sum_a1 = torch.sum(self.confusion_matrix, dim=1)
        sum_a0 = torch.sum(self.confusion_matrix, dim=0)

        acc = tp.sum() / (self.confusion_matrix.sum() + torch.finfo(type=torch.float32).eps)
        recall = tp / (sum_a1 + torch.finfo(type=torch.float32).eps)
        precision = tp / (sum_a0 + torch.finfo(type=torch.float32).eps)
        f1 = (2 * recall * precision) / (recall + precision + torch.finfo(type=torch.float32).eps)
        iou = tp / (sum_a1 + sum_a0 - tp + torch.finfo(type=torch.float32).eps)

        # 计算平均值
        mean_precision = precision[1:].mean() if self.num_class > 1 else precision.mean()
        mean_recall = recall[1:].mean() if self.num_class > 1 else recall.mean()
        mean_iou = iou[1:].mean() if self.num_class > 1 else iou.mean()
        mean_f1 = f1[1:].mean() if self.num_class > 1 else f1.mean()

        # 创建指标字典
        metrics = {
            'Accuracy': acc,
            'mean_Precision': mean_precision,
            'mean_Recall': mean_recall,
            'mIoU': mean_iou,
            'mF1': mean_f1
        }

        # 添加每个类别的指标
        for i in range(1, self.num_class):
            metrics[f'Precision_{self.class_names[i]}'] = precision[i]
            metrics[f'Recall_{self.class_names[i]}'] = recall[i]
            metrics[f'IoU_{self.class_names[i]}'] = iou[i]
            metrics[f'F1_{self.class_names[i]}'] = f1[i]

        return metrics

    def _get_cls_metrics(self):
        """获取图像级分类评估指标"""
        if self.cls_confusion_matrix.sum() == 0:
            return {}

        tp = torch.diag(self.cls_confusion_matrix)
        sum_a1 = torch.sum(self.cls_confusion_matrix, dim=1)
        sum_a0 = torch.sum(self.cls_confusion_matrix, dim=0)

        acc = tp.sum() / (self.cls_confusion_matrix.sum() + torch.finfo(type=torch.float32).eps)
        recall = tp / (sum_a1 + torch.finfo(type=torch.float32).eps)
        precision = tp / (sum_a0 + torch.finfo(type=torch.float32).eps)
        f1 = (2 * recall * precision) / (recall + precision + torch.finfo(type=torch.float32).eps)

        # 计算平均值
        mean_precision = precision.mean()
        mean_recall = recall.mean()
        mean_f1 = f1.mean()

        # 创建指标字典
        metrics = {
            'cls_Accuracy': acc,
            'cls_mean_Precision': mean_precision,
            'cls_mean_Recall': mean_recall,
            'cls_mean_F1': mean_f1
        }

        # 添加每个类别的指标
        for i in range(1, self.num_class):
            metrics[f'cls_Precision_{self.class_names[i]}'] = precision[i - 1]
            metrics[f'cls_Recall_{self.class_names[i]}'] = recall[i - 1]
            metrics[f'cls_F1_{self.class_names[i]}'] = f1[i - 1]

        return metrics

    def get_formatted_metrics(self):
        """
        获取格式化的指标输出字符串，包括分割和图像级分类指标
        """
        # 获取分割指标
        seg_metrics = self._get_seg_metrics()

        # 获取图像级分类指标
        cls_metrics = self._get_cls_metrics()

        # 构建输出字符串
        result = "分割评估指标:\n"
        result += f"整体精度: {seg_metrics['Accuracy']:.4f}\n"
        result += f"平均IoU: {seg_metrics['mIoU']:.4f}\n"
        result += f"平均F1: {seg_metrics['mF1']:.4f}\n\n"
        result += "各类别分割指标详情:\n"
        result += "类别      | IoU      | F1       | 精确率   | 召回率\n"
        result += "---------+----------+----------+----------+----------\n"

        for i in range(1, self.num_class):
            result += f"{self.class_names[i]:<8} | {seg_metrics[f'IoU_{self.class_names[i]}']:.4f}   | "
            result += f"{seg_metrics[f'F1_{self.class_names[i]}']:.4f}   | "
            result += f"{seg_metrics[f'Precision_{self.class_names[i]}']:.4f}   | "
            result += f"{seg_metrics[f'Recall_{self.class_names[i]}']:.4f}\n"

        # 添加图像级分类指标
        if cls_metrics:
            result += "\n图像级分类评估指标:\n"
            result += f"整体精度: {cls_metrics['cls_Accuracy']:.4f}\n"
            result += f"平均F1: {cls_metrics['cls_mean_F1']:.4f}\n\n"
            result += "各类别分类指标详情:\n"
            result += "类别      | F1       | 精确率   | 召回率\n"
            result += "---------+----------+----------+----------\n"

            for i in range(1, self.num_class):
                result += f"{self.class_names[i]:<8} | "
                result += f"{cls_metrics[f'cls_F1_{self.class_names[i]}']:.4f}   | "
                result += f"{cls_metrics[f'cls_Precision_{self.class_names[i]}']:.4f}   | "
                result += f"{cls_metrics[f'cls_Recall_{self.class_names[i]}']:.4f}\n"

        return result


if __name__ == "__main__":
    # 测试分割评估
    gt_label = torch.tensor([[0, 1, 2, 3, 1],
                             [1, 2, 2, 3, 4]])
    pre_label = torch.tensor([[0, 1, 2, 3, 1],
                              [5, 1, 2, 1, 4]])

    # 测试图像级分类评估
    gt_cls = torch.tensor([1, 2, 3, 4, 5])  # 真实图像级标签
    pred_cls = torch.tensor([1, 2, 3, 4, 5])  # 预测图像级标签

    num_class = 6
    class_names = ['背景', '出现', '消失', '变大', '缩小', '位移']
    metric = segmengtion_metric(6, 'cuda:0', class_names)

    # 更新分割混淆矩阵
    metric.update_confusion_matrix(gt_label, pre_label)

    # 更新图像级分类混淆矩阵
    metric.update_cls_confusion_matrix(gt_cls, pred_cls)

    # 获取评估指标
    res = metric.get_matrix_per_batch(gt_label, pre_label)
    res1 = metric.get_metric_dict_per_epoch()

    print("分割评估指标:")
    print(res)
    print("\n完整评估指标:")
    print(res1)

    # 测试格式化输出
    print("\n格式化输出:")
    print(metric.get_formatted_metrics())

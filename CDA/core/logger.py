import os
import logging
from collections import OrderedDict
import json
from datetime import datetime
import argparse

from matplotlib import pyplot as plt


def mkdirs(paths):
    if isinstance(paths, str):
        os.makedirs(paths, exist_ok=True)
    else:
        for path in paths:
            os.makedirs(path, exist_ok=True)

def get_timestamp():
    return datetime.now().strftime('%y%m%d_%H%M%S')


def parse(args):
    phase = args.phase
    opt_path =args.config
    gpu_ids = args.gpu_ids

    json_str = ''
    with open(opt_path, 'r') as f:
        for line in f:
            line = line.split('//')[0] + '\n'
            json_str += line
        #print(json_str)
    opt =json.loads(json_str, object_pairs_hook=OrderedDict)
    #print(opt)

    #create experiments folder
    experiments_root = os.path.join(
        'experiments', '{}_{}'.format(opt['name'], get_timestamp()))
    opt['path_cd']['experiments_root'] = experiments_root
    for key, path in opt['path_cd'].items():
        if 'resume' not in key and 'experiments' not in key:
            opt['path_cd'][key] = os.path.join(experiments_root, path)
            mkdirs(opt['path_cd'][key])

    #chaneg dataset len
    opt['phase'] = phase

    # export CUDA_VISIBLE_DEVICES
    if gpu_ids is not None:
        opt['gpu_ids'] = [int(id) for id in gpu_ids.split(',')]
        gpu_list = gpu_ids
    else:
        gpu_list = ','.join(str(x) for x in opt['gpu_ids'])
    #print(gpu_list)
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu_list
    print('expert CUDA_VISIBLE_DEVICES=' + gpu_list)
    if len(gpu_list) > 1:
        opt['distributed'] = True
    else:
        opt['distributed'] = False

    return opt

class NoneDict(dict):
    def __missing__(self, key):
        return None

# convert to NoneDict, which return None for missing key.
def dict_to_nonedict(opt):
    if isinstance(opt, dict):
        new_opt = dict()
        for key, sub_opt in opt.items():
            new_opt[key] = dict_to_nonedict(sub_opt)
        return NoneDict(**new_opt)
    elif isinstance(opt, list):
        return [dict_to_nonedict(sub_opt) for sub_opt in opt]
    else:
        return opt

def dict2str(opt, indent_l=1):
    '''dict to string for logger'''
    msg = ''
    for k, v in opt.items():
        if isinstance(v, dict):
            msg += ' ' * (indent_l * 2) + k + ':[\n'
            msg += dict2str(v, indent_l + 1)
            msg += ' ' * (indent_l * 2) + ']\n'
        else:
            msg += ' ' * (indent_l * 2) + k + ': ' + str(v) + '\n'
    return msg

def setup_logger(logger_name, root, phase, level=logging.INFO, screen=False):
    '''set up logger'''
    l = logging.getLogger(logger_name)
    formatter = logging.Formatter(
        '%(asctime)s.%(msecs)03d - %(levelname)s: %(message)s', datefmt='%y-%m-%d %H:%M:%S')
    print(formatter)
    log_file = os.path.join(root, '{}.log'.format(phase))
    print(log_file)
    fh = logging.FileHandler(log_file, mode='w')
    fh.setFormatter(formatter)
    l.setLevel(level)
    l.addHandler(fh)
    if screen:
        sh = logging.StreamHandler()
        sh.setFormatter(formatter)
        l.addHandler(sh)


def log_multi_class_metrics(logger, metrics_dict, epoch=None, phase='val'):
    """
    记录多类别变化检测的评估指标

    Args:
        logger: 日志记录器
        metrics_dict: 包含评估指标的字典
        epoch: 当前训练轮次
        phase: 阶段（训练/验证/测试）
    """
    epoch_str = f'Epoch: {epoch}, ' if epoch is not None else ''

    # 记录总体指标
    logger.info(f'{epoch_str}{phase.capitalize()} - Overall Metrics:')
    logger.info(f'  Overall Accuracy: {metrics_dict["acc"]:.4f}')
    logger.info(f'  Mean IoU: {metrics_dict["miou"]:.4f}')
    logger.info(f'  Mean F1: {metrics_dict["mf1"]:.4f}')

    # 记录每个类别的指标
    logger.info(f'{epoch_str}{phase.capitalize()} - Per-class Metrics:')
    class_names = ['背景', '出现', '消失', '变大', '缩小', '位移']

    # 创建表格头
    logger.info(f'  {"Class":<10} | {"IoU":<8} | {"F1":<8} | {"Precision":<10} | {"Recall":<8}')
    logger.info(f'  {"-" * 10} | {"-" * 8} | {"-" * 8} | {"-" * 10} | {"-" * 8}')

    # 记录每个类别的指标
    for i, name in enumerate(class_names):
        logger.info(
            f'  {name:<10} | {metrics_dict["iou"][i]:.4f} | {metrics_dict["f1"][i]:.4f} | {metrics_dict["precision"][i]:.4f} | {metrics_dict["recall"][i]:.4f}')


def plot_multi_class_metrics(metrics_history, save_path):
    """
    绘制多类别变化检测的评估指标曲线

    Args:
        metrics_history: 包含历史评估指标的字典
        save_path: 保存路径
    """
    # 确保保存路径存在
    os.makedirs(save_path, exist_ok=True)

    # 绘制总体指标曲线
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(metrics_history['acc']) + 1)
    plt.plot(epochs, metrics_history['acc'], 'b-', label='Overall Accuracy')
    plt.plot(epochs, metrics_history['miou'], 'g-', label='Mean IoU')
    plt.plot(epochs, metrics_history['mf1'], 'r-', label='Mean F1')
    plt.title('Overall Metrics')
    plt.xlabel('Epochs')
    plt.ylabel('Metrics')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_path, 'overall_metrics.png'))
    plt.close()

    # 绘制每个类别的IoU曲线
    plt.figure(figsize=(10, 6))
    class_names = ['背景', '出现', '消失', '变大', '缩小', '位移']
    for i, name in enumerate(class_names):
        plt.plot(epochs, [iou[i] for iou in metrics_history['iou']], label=f'{name}')
    plt.title('IoU for Each Class')
    plt.xlabel('Epochs')
    plt.ylabel('IoU')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_path, 'class_iou.png'))
    plt.close()

    # 绘制每个类别的F1曲线
    plt.figure(figsize=(10, 6))
    for i, name in enumerate(class_names):
        plt.plot(epochs, [f1[i] for f1 in metrics_history['f1']], label=f'{name}')
    plt.title('F1 for Each Class')
    plt.xlabel('Epochs')
    plt.ylabel('F1')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_path, 'class_f1.png'))
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', type=str, default='../config/levir.json')
    parser.add_argument('-p', '--phase', type=str, choices=['train', 'test'], default='train')
    parser.add_argument('-gpu', '--gpu_ids', type=str, default=None)

    args = parser.parse_args()
    opt = parse(args)
    print(opt)
    opt = dict_to_nonedict(opt)
    print(opt)
"""
数据集相关函数

版权所有 (C) 2018, Matias Tassano <matias.tassano@parisdescartes.fr>

该程序是自由软件：你可以根据GNU通用公共许可证（第3版或更高版本）
使用、修改和/或重新发布它。如未收到许可证副本，请访问：
<http://www.gnu.org/licenses/>。
"""

import os
import os.path
import random
import glob
import numpy as np
import cv2
import h5py
import torch
import torch.utils.data as udata
from utils import data_augmentation, normalize

def img_to_patches(img, win, stride=1):
    r"""将图像转换为多个补丁数组。

    参数：
        img: 一个numpy数组，包含C×H×W大小的RGB图像（C=3）或灰度图像（C=1）
        win: 输出补丁的大小
        stride: 步幅大小

    返回：
        由小补丁组成的3D数组（C×win×win×total_pat_num）
    """
    k = 0
    endc = img.shape[0]  # 图像的通道数（C）
    endw = img.shape[1]  # 图像的宽度（W）
    endh = img.shape[2]  # 图像的高度（H）
    patch = img[:, 0:endw-win+0+1:stride, 0:endh-win+0+1:stride]  # 基本的补丁切分
    total_pat_num = patch.shape[1] * patch.shape[2]  # 总补丁数
    res = np.zeros([endc, win*win, total_pat_num], np.float32)  # 初始化一个空数组来存储补丁

    for i in range(win):
        for j in range(win):
            patch = img[:, i:endw-win+i+1:stride, j:endh-win+j+1:stride]  # 从不同的起始点切取补丁
            res[:, k, :] = np.array(patch[:]).reshape(endc, total_pat_num)  # 将补丁转为合适形状
            k = k + 1
    return res.reshape([endc, win, win, total_pat_num])  # 最终将补丁数组进行重塑


def prepare_data(data_path, \
                 val_data_path, \
                 patch_size, \
                 stride, \
                 max_num_patches=None, \
                 aug_times=1, \
                 gray_mode=False):
    r"""通过扫描对应的目录获取图像并从中提取补丁，构建训练集和验证集。

    参数：
        data_path: 训练图像数据集的路径
        val_data_path: 验证图像数据集的路径
        patch_size: 从图像中提取的补丁大小
        stride: 提取补丁时的步幅
        max_num_patches: 提取的最大补丁数
        aug_times: 增强数据的次数（减去1）
        gray_mode: 是否构建灰度图像的数据库
    """
    # 构建训练数据集
    print('> Training database')
    scales = [1, 0.9, 0.8, 0.7]  # 尺度系数
    types = ('*.bmp', '*.png')  # 图像文件类型
    files = []
    for tp in types:
        files.extend(glob.glob(os.path.join(data_path, tp)))  # 获取所有图像路径
    files.sort()  # 对文件列表排序

    # 如果是灰度模式，则使用灰度数据集文件名，否则使用RGB
    if gray_mode:
        traindbf = 'train_gray.h5'
        valdbf = 'val_gray.h5'
    else:
        traindbf = 'train_rgb.h5'
        valdbf = 'val_rgb.h5'

    # 如果没有指定最大补丁数，则默认为5000000
    if max_num_patches is None:
        max_num_patches = 5000000
        print("\tMaximum number of patches not set")
    else:
        print("\tMaximum number of patches set to {}".format(max_num_patches))

    train_num = 0
    i = 0
    # 使用h5py打开HDF5文件来存储数据
    with h5py.File(traindbf, 'w') as h5f:
        while i < len(files) and train_num < max_num_patches:
            imgor = cv2.imread(files[i])  # 读取图像
            for sca in scales:
                # 根据尺度系数调整图像大小
                img = cv2.resize(imgor, (0, 0), fx=sca, fy=sca, interpolation=cv2.INTER_CUBIC)
                if not gray_mode:
                    # 如果不是灰度模式，则转为RGB格式
                    img = (cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).transpose(2, 0, 1)
                else:
                    # 如果是灰度模式，则转为灰度图
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    img = np.expand_dims(img, 0)
                img = normalize(img)  # 对图像进行归一化处理
                patches = img_to_patches(img, win=patch_size, stride=stride)  # 从图像中提取补丁
                print("\tfile: %s scale %.1f # samples: %d" % (files[i], sca, patches.shape[3]*aug_times))
                for nx in range(patches.shape[3]):  # 遍历所有补丁
                    data = data_augmentation(patches[:, :, :, nx].copy(), np.random.randint(0, 7))  # 数据增强
                    h5f.create_dataset(str(train_num), data=data)  # 将增强后的数据存入HDF5文件
                    train_num += 1
                    for mx in range(aug_times-1):  # 执行额外的增强操作
                        data_aug = data_augmentation(data, np.random.randint(1, 4))
                        h5f.create_dataset(str(train_num)+"_aug_%d" % (mx+1), data=data_aug)
                        train_num += 1
            i += 1

    # 构建验证数据集
    print('\n> Validation database')
    files = []
    for tp in types:
        files.extend(glob.glob(os.path.join(val_data_path, tp)))  # 获取验证集图像路径
    files.sort()
    # 使用h5py打开HDF5文件存储验证数据
    h5f = h5py.File(valdbf, 'w')
    val_num = 0
    for i, item in enumerate(files):
        print("\tfile: %s" % item)
        img = cv2.imread(item)  # 读取图像
        if not gray_mode:
            img = (cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).transpose(2, 0, 1)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = np.expand_dims(img, 0)
        img = normalize(img)
        h5f.create_dataset(str(val_num), data=img)  # 存储图像数据
        val_num += 1
    h5f.close()  # 关闭文件

    print('\n> Total')
    print('\ttraining set, # samples %d' % train_num)
    print('\tvalidation set, # samples %d\n' % val_num)

class Dataset(udata.Dataset):
    r"""实现torch.utils.data.Dataset类
    """
    def __init__(self, train=True, gray_mode=False, shuffle=False):
        super(Dataset, self).__init__()
        self.train = train
        self.gray_mode = gray_mode
        if not self.gray_mode:
            self.traindbf = 'train_rgb.h5'
            self.valdbf = 'val_rgb.h5'
        else:
            self.traindbf = 'train_gray.h5'
            self.valdbf = 'val_gray.h5'

        # 打开训练集或验证集文件
        if self.train:
            h5f = h5py.File(self.traindbf, 'r')
        else:
            h5f = h5py.File(self.valdbf, 'r')
        self.keys = list(h5f.keys())  # 获取文件中的所有数据集的键
        if shuffle:
            random.shuffle(self.keys)  # 如果需要，打乱顺序
        h5f.close()

    def __len__(self):
        return len(self.keys)  # 返回数据集大小

    def __getitem__(self, index):
        if self.train:
            h5f = h5py.File(self.traindbf, 'r')
        else:
            h5f = h5py.File(self.valdbf, 'r')
        key = self.keys[index]  # 获取数据集中的指定键
        data = np.array(h5f[key])  # 获取数据
        h5f.close()
        return torch.Tensor(data)  # 返回数据作为PyTorch张量

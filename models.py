# """
# 定义了FFDNet模型及其自定义层。
#
# 版权所有 (C) 2018, Matias Tassano <matias.tassano@parisdescartes.fr>
#
# 该程序是自由软件：您可以根据GNU通用公共许可证的条款（第3版或更高版本）
# 使用、修改和/或重新发布该程序。您应已收到该许可证的副本，
# 如未收到，请访问 <http://www.gnu.org/licenses/>。
# """
#
# import torch.nn as nn                         # 导入PyTorch中用于构建神经网络的模块
# from torch.autograd import Variable           # 用于将张量包装成变量，支持自动求导
# import functions                              # 导入自定义函数模块（如concat、上采样等）
# class UpSampleFeatures(nn.Module):
#     r"""实现FFDNet中的最后一层：上采样特征图"""
#     def __init__(self):
#         super(UpSampleFeatures, self).__init__()  # 调用父类构造函数
#
#     def forward(self, x):
#         return functions.upsamplefeatures(x)      # 使用自定义的上采样函数
#
#
# class IntermediateDnCNN(nn.Module):
#     r"""实现FFDNet架构的中间部分，本质上是DnCNN网络"""
#     def __init__(self, input_features, middle_features, num_conv_layers):
#         super(IntermediateDnCNN, self).__init__()
#         self.kernel_size = 3                     # 卷积核大小为3x3
#         self.padding = 1                         # 保持尺寸不变
#         self.input_features = input_features     # 输入通道数
#         self.num_conv_layers = num_conv_layers   # 卷积层数量
#         self.middle_features = middle_features   # 中间层通道数（即特征图数）
#
#         # 设置输出特征图数（去除噪声后图像的通道数）
#         if self.input_features == 5:
#             self.output_features = 4             # 灰度图：输入5通道（图像+噪声），输出4通道
#         elif self.input_features == 15:
#             self.output_features = 12            # 彩色图：输入15通道，输出12通道
#         else:
#             raise Exception('Invalid number of input features')  # 参数非法时报错
#
#         # 构建卷积层序列
#         layers = []
#         # 第1层卷积：输入->中间特征图
#         layers.append(nn.Conv2d(in_channels=self.input_features,
#                                 out_channels=self.middle_features,
#                                 kernel_size=self.kernel_size,
#                                 padding=self.padding,
#                                 bias=False))
#         layers.append(nn.ReLU(inplace=True))  # 激活函数ReLU，inplace节省内存
#
#         # 中间重复卷积层
#         for _ in range(self.num_conv_layers - 2):
#             layers.append(nn.Conv2d(in_channels=self.middle_features,
#                                     out_channels=self.middle_features,
#                                     kernel_size=self.kernel_size,
#                                     padding=self.padding,
#                                     bias=False))
#             layers.append(nn.BatchNorm2d(self.middle_features))  # 批归一化
#             layers.append(nn.ReLU(inplace=True))                 # ReLU激活
#
#         # 最后一层卷积：中间特征图->输出特征图
#         layers.append(nn.Conv2d(in_channels=self.middle_features,
#                                 out_channels=self.output_features,
#                                 kernel_size=self.kernel_size,
#                                 padding=self.padding,
#                                 bias=False))
#
#         # 使用nn.Sequential将所有层整合成一个模块
#         self.intermediate_dncnn = nn.Sequential(*layers)
#
#     def forward(self, x):
#         out = self.intermediate_dncnn(x)   # 前向传播
#         return out
#
#
# class FFDNet(nn.Module):
#     r"""实现完整的FFDNet架构"""
#     def __init__(self, num_input_channels):
#         super(FFDNet, self).__init__()
#         self.num_input_channels = num_input_channels  # 原始图像通道数
#
#         # 根据输入通道选择网络参数
#         if self.num_input_channels == 1:
#             # 灰度图像设置
#             self.num_feature_maps = 64
#             self.num_conv_layers = 15
#             self.downsampled_channels = 5
#             self.output_features = 4
#         elif self.num_input_channels == 3:
#             # RGB图像设置
#             self.num_feature_maps = 96
#             self.num_conv_layers = 12
#             self.downsampled_channels = 15
#             self.output_features = 12
#         else:
#             raise Exception('Invalid number of input features')  # 不支持的输入通道数
#
#         # 创建中间DnCNN模块
#         self.intermediate_dncnn = IntermediateDnCNN(
#                 input_features=self.downsampled_channels,
#                 middle_features=self.num_feature_maps,
#                 num_conv_layers=self.num_conv_layers)
#
#         # 创建上采样模块
#         self.upsamplefeatures = UpSampleFeatures()
#
#     def forward(self, x, noise_sigma):
#         # 将噪声水平映射成通道，并拼接到输入图像上
#         concat_noise_x = functions.concatenate_input_noise_map(
#                 x.data, noise_sigma.data)
#         concat_noise_x = Variable(concat_noise_x)         # 转为Variable
#
#         h_dncnn = self.intermediate_dncnn(concat_noise_x) # 通过DnCNN部分
#         pred_noise = self.upsamplefeatures(h_dncnn)       # 上采样回原尺寸
#         return pred_noise                                 # 返回预测的干净图像


"""
models_dwt.py
FFDNet 替换下采样/上采样为 DWT/IWT，保持 input_features=5 / output_features=4
"""

import torch
import torch.nn as nn
from torch.autograd import Variable
from functions import concatenate_input_noise_map_dwt, upsamplefeatures_dwt

# ---------------------------
# Intermediate DnCNN
# ---------------------------
class IntermediateDnCNN(nn.Module):
    """FFDNet 中间 DnCNN 网络"""
    def __init__(self, input_features, middle_features, num_conv_layers):
        super(IntermediateDnCNN, self).__init__()
        self.kernel_size = 3
        self.padding = 1
        self.input_features = input_features
        self.num_conv_layers = num_conv_layers
        self.middle_features = middle_features

        # 输出通道数固定 4（DWT 子带）
        self.output_features = 4

        # 构建卷积层
        layers = []
        layers.append(nn.Conv2d(self.input_features, self.middle_features, 3, 1, 1, bias=False))
        layers.append(nn.ReLU(inplace=True))

        for _ in range(self.num_conv_layers - 2):
            layers.append(nn.Conv2d(self.middle_features, self.middle_features, 3, 1, 1, bias=False))
            layers.append(nn.BatchNorm2d(self.middle_features))
            layers.append(nn.ReLU(inplace=True))

        layers.append(nn.Conv2d(self.middle_features, self.output_features, 3, 1, 1, bias=False))
        self.intermediate_dncnn = nn.Sequential(*layers)

    def forward(self, x):
        return self.intermediate_dncnn(x)


# ---------------------------
# FFDNet with DWT/IWT
# ---------------------------
class FFDNet_DWT(nn.Module):
    """FFDNet 替换 DWT/IWT 下采样上采样版本，保持 input_features=5 / output_features=4"""
    def __init__(self, num_input_channels=1):
        super(FFDNet_DWT, self).__init__()
        self.num_input_channels = num_input_channels

        # 网络参数
        if self.num_input_channels == 1:
            # 灰度图
            self.num_feature_maps = 64
            self.num_conv_layers = 15
            self.downsampled_channels = 5   # 4 个 DWT 子带 + 1 张噪声图
            self.output_features = 4        # IWT 重构子带数
        elif self.num_input_channels == 3:
            # 彩色图
            self.num_feature_maps = 96
            self.num_conv_layers = 12
            self.downsampled_channels = 5*3  # 每通道同样保持 5 输入
            self.output_features = 4*3       # 每通道对应 4 个子带
        else:
            raise Exception('Invalid number of input features')

        # 中间 DnCNN
        self.intermediate_dncnn = IntermediateDnCNN(
            input_features=self.downsampled_channels,
            middle_features=self.num_feature_maps,
            num_conv_layers=self.num_conv_layers
        )

        # 上采样模块替换为 IWT
        self.upsamplefeatures = upsamplefeatures_dwt

    def forward(self, x, noise_sigma):
        # Step1: DWT 下采样 + 拼接噪声
        concat_noise_x = concatenate_input_noise_map_dwt(x, noise_sigma)
        concat_noise_x = Variable(concat_noise_x)

        # Step2: DnCNN 处理
        h_dncnn = self.intermediate_dncnn(concat_noise_x)

        # Step3: IWT 上采样
        pred_noise = self.upsamplefeatures(h_dncnn)
        return pred_noise

# """
# 实现FFDNet所需的自定义神经网络层函数。
#
# 版权所有 (C) 2018, Matias Tassano <matias.tassano@parisdescartes.fr>
#
# 该程序是自由软件：你可以根据GNU通用公共许可证（第3版或更高版本）
# 使用、修改和/或重新发布它。如未收到许可证副本，请访问：
# <http://www.gnu.org/licenses/>。
# """
#
# import torch
# from torch.autograd import Function, Variable  # 导入Function用于自定义反向传播，Variable为张量包装器（用于旧接口）
#
# def concatenate_input_noise_map(input, noise_sigma):
#     r"""实现FFDNet的第一层：将下采样后的图像与噪声图拼接。
#
#     输入：
#         input: 张量，形状为(N, C, H, W)，代表图像批次（N为batch size）
#         noise_sigma: 每张图的噪声标准差（1D向量）
#
#     输出：
#         拼接后的Variable，形状为(N, C*4 + C, H/2, W/2)
#     """
#
#     # 获取输入图像的大小
#     N, C, H, W = input.size()
#     dtype = input.type()
#     sca = 2           # 缩放因子（2x2 patch）
#     sca2 = sca * sca  # 2x2 = 4 个子像素
#     Cout = sca2 * C   # 输出通道数为原通道的4倍
#     Hout = H // sca   # 输出高度
#     Wout = W // sca   # 输出宽度
#
#     # 每个idx表示一个2x2 patch中的位置：左上，右上，左下，右下
#     idxL = [[0, 0], [0, 1], [1, 0], [1, 1]]
#
#     # 创建一个空的张量存放下采样图像（已按通道展开）
#     if 'cuda' in dtype:
#         downsampledfeatures = torch.cuda.FloatTensor(N, Cout, Hout, Wout).fill_(0)
#     else:
#         downsampledfeatures = torch.FloatTensor(N, Cout, Hout, Wout).fill_(0)
#
#     # 创建与输入图像同尺寸的噪声图（每个像素值为noise_sigma）
#     noise_map = noise_sigma.view(N, 1, 1, 1).repeat(1, C, Hout, Wout)
#
#     # 遍历四个位置的像素，将其提取并放入新的张量对应通道
#     for idx in range(sca2):
#         downsampledfeatures[:, idx:Cout:sca2, :, :] = \
#             input[:, :, idxL[idx][0]::sca, idxL[idx][1]::sca]
#
#     # 将噪声图与解交错图像进行通道维拼接
#     return torch.cat((noise_map, downsampledfeatures), 1)
#
#
# class UpSampleFeaturesFunction(Function):
#     r"""自定义autograd.Function，FFDNet的最后一层，执行反向de-interleave操作。
#
#     作用：
#         将 (C*4, H, W) 图像变回 (C, H*2, W*2)
#         是 concatenate_input_noise_map() 的逆操作
#     """
#
#     @staticmethod
#     def forward(ctx, input):
#         # 输入图像形状
#         N, Cin, Hin, Win = input.size()
#         dtype = input.type()
#
#         sca = 2
#         sca2 = sca * sca
#         Cout = Cin // sca2   # 输出通道数
#         Hout = Hin * sca     # 输出高
#         Wout = Win * sca     # 输出宽
#
#         # 解交错顺序与拼接时一致
#         idxL = [[0, 0], [0, 1], [1, 0], [1, 1]]
#
#         # 确保输入通道数为4的倍数
#         assert (Cin % sca2 == 0), '输入通道数必须是4的倍数'
#
#         # 创建空输出图像
#         result = torch.zeros((N, Cout, Hout, Wout)).type(dtype)
#
#         # 将原通道的像素按位置分配回2x2图像块
#         for idx in range(sca2):
#             result[:, :, idxL[idx][0]::sca, idxL[idx][1]::sca] = \
#                 input[:, idx:Cin:sca2, :, :]
#
#         return result
#
#     @staticmethod
#     def backward(ctx, grad_output):
#         # 反向传播：将输出梯度重新交错为输入维度
#
#         N, Cg_out, Hg_out, Wg_out = grad_output.size()
#         dtype = grad_output.data.type()
#
#         sca = 2
#         sca2 = sca * sca
#         Cg_in = sca2 * Cg_out
#         Hg_in = Hg_out // sca
#         Wg_in = Wg_out // sca
#
#         idxL = [[0, 0], [0, 1], [1, 0], [1, 1]]
#
#         # 创建空的梯度输入
#         grad_input = torch.zeros((N, Cg_in, Hg_in, Wg_in)).type(dtype)
#
#         # 将梯度从图像形式重排为通道形式
#         for idx in range(sca2):
#             grad_input[:, idx:Cg_in:sca2, :, :] = \
#                 grad_output.data[:, :, idxL[idx][0]::sca, idxL[idx][1]::sca]
#
#         return Variable(grad_input)
#
# # 定义一个函数别名，使得可以像普通函数一样调用上采样操作
# upsamplefeatures = UpSampleFeaturesFunction.apply
"""
functions_dwt.py
使用 DWT/IWT 替代原 FFDNet 的 PixelUnshuffle/PixelShuffle 下采样/上采样。

作者：根据 Matias Tassano 原版修改
"""

import torch
from torch.autograd import Function, Variable

# -----------------------------
# 1. DWT 下采样函数
# -----------------------------
def dwt_init(x):
    """
    2D Haar DWT 分解
    输入：x (N, C, H, W)
    输出：x_dwt (N, C*4, H/2, W/2)
    """
    _, _, h, w = x.size()
    if h % 2 != 0:
        x = x[:, :, :h-1, :]
    if w % 2 != 0:
        x = x[:, :, :, :w-1]

    x01 = x[:, :, 0::2, :] / 2
    x02 = x[:, :, 1::2, :] / 2
    x1 = x01[:, :, :, 0::2]
    x2 = x02[:, :, :, 0::2]
    x3 = x01[:, :, :, 1::2]
    x4 = x02[:, :, :, 1::2]

    x_LL = x1 + x2 + x3 + x4
    x_HL = -x1 - x2 + x3 + x4
    x_LH = -x1 + x2 - x3 + x4
    x_HH = x1 - x2 - x3 + x4

    return torch.cat((x_LL, x_HL, x_LH, x_HH), 1)


# -----------------------------
# 2. DWT 下采样 + 拼接单通道噪声
# -----------------------------
def concatenate_input_noise_map_dwt(input, noise_sigma):
    """
    使用 DWT 替代 PixelUnshuffle 下采样，并拼接一张噪声图
    输入：
        input: (N, C, H, W)
        noise_sigma: (N,)
    输出：
        concat: (N, 5, H/2, W/2)  # 4个子带 + 1张噪声图
    """
    x_dwt = dwt_init(input)  # 输出通道 = C*4
    N, C_dwt, H, W = x_dwt.size()

    # 构造噪声图，只一张，形状 (N,1,H,W)
    noise_map = noise_sigma.view(N,1,1,1).repeat(1,1,H,W)

    # 拼接噪声与 DWT 图像
    return torch.cat((x_dwt, noise_map), 1)


# -----------------------------
# 3. IWT 上采样函数
# -----------------------------
def iwt_init(x):
    """
    2D Haar IWT 重构
    输入：x (N, 4, H, W)
    输出：x_recon (N, 1, H*2, W*2)
    """
    _, _, h, w = x.size()
    if h % 2 != 0:
        x = x[:, :, :h-1, :]
    if w % 2 != 0:
        x = x[:, :, :, :w-1]

    r = 2
    in_batch, in_channel, in_height, in_width = x.size()
    out_batch, out_channel, out_height, out_width = in_batch, 1, r * in_height, r * in_width

    x1 = x[:,0,:,:] / 2
    x2 = x[:,1,:,:] / 2
    x3 = x[:,2,:,:] / 2
    x4 = x[:,3,:,:] / 2

    h_tensor = torch.zeros([out_batch, out_channel, out_height, out_width], dtype=x.dtype)
    if x.is_cuda:
        h_tensor = h_tensor.cuda()

    h_tensor[:,0,0::2,0::2] = x1 - x2 - x3 + x4
    h_tensor[:,0,1::2,0::2] = x1 - x2 + x3 - x4
    h_tensor[:,0,0::2,1::2] = x1 + x2 - x3 - x4
    h_tensor[:,0,1::2,1::2] = x1 + x2 + x3 + x4

    return h_tensor


# -----------------------------
# 4. 上采样 autograd 函数
# -----------------------------
class UpSampleFeaturesFunctionDWT(Function):
    @staticmethod
    def forward(ctx, input):
        return iwt_init(input)

    @staticmethod
    def backward(ctx, grad_output):
        # 反向梯度直接用 DWT 分解
        grad_input = dwt_init(grad_output)
        return grad_input

upsamplefeatures_dwt = UpSampleFeaturesFunctionDWT.apply


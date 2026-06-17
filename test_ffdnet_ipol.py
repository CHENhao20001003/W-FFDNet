import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 解决OpenMP库重复加载问题
import argparse
from torch.serialization import add_safe_globals  # 用于PyTorch序列化安全性
add_safe_globals([argparse.Namespace])  # 添加argparse.Namespace到安全全局变量
import time
import numpy as np
import cv2
import torch
import torch.nn as nn
from collections import OrderedDict
from torch.autograd import Variable
from models import FFDNet_DWT
from utils import batch_psnr, normalize, init_logger_ipol, \
				variable_to_cv2_image, remove_dataparallel_wrapper, is_rgb
from skimage.metrics import structural_similarity as compare_ssim

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

def test_ffdnet(**args):
	r"""Denoises an input image with FFDNet
	"""
	# Init logger
	logger = init_logger_ipol()

	# Check if input exists and if it is RGB
	try:
		rgb_den = is_rgb(args['input'])
	except:
		raise Exception('Could not open the input image')

	# Open image as a CxHxW torch.Tensor
	if rgb_den:
		in_ch = 3
		model_fn = 'logs/net_e10.pth'
		imorig = cv2.imread(args['input'])
		# from HxWxC to CxHxW, RGB image
		imorig = (cv2.cvtColor(imorig, cv2.COLOR_BGR2RGB)).transpose(2, 0, 1)
	else:
		# from HxWxC to  CxHxW grayscale image (C=1)
		in_ch = 1
		model_fn = 'DWT-models/ckpt_gray.pth'
		imorig = cv2.imread(args['input'], cv2.IMREAD_GRAYSCALE)
		imorig = np.expand_dims(imorig, 0)
	imorig = np.expand_dims(imorig, 0)

	# Handle odd sizes
	expanded_h = False
	expanded_w = False
	sh_im = imorig.shape
	if sh_im[2]%2 == 1:
		expanded_h = True
		imorig = np.concatenate((imorig, \
				imorig[:, :, -1, :][:, :, np.newaxis, :]), axis=2)

	if sh_im[3]%2 == 1:
		expanded_w = True
		imorig = np.concatenate((imorig, \
				imorig[:, :, :, -1][:, :, :, np.newaxis]), axis=3)

	imorig = normalize(imorig)
	imorig = torch.Tensor(imorig)

	# Absolute path to model file
	model_fn = os.path.join(os.path.abspath(os.path.dirname(__file__)), \
				model_fn)

	# Create model
	print('Loading model ...\n')
	net = FFDNet_DWT(num_input_channels=in_ch)

	# Load saved weights
	print('Loading model ...\n')
	checkpoint = torch.load(model_fn, map_location='cpu')  # 加载模型时统一使用 CPU

	# 如果保存的文件是一个完整的训练状态文件，提取模型参数部分
	if 'state_dict' in checkpoint:
		state_dict = checkpoint['state_dict']
	else:
		state_dict = checkpoint

	# 如果模型是用 DataParallel 保存的，需要移除键名中的 'module.' 前缀
	new_state_dict = OrderedDict()
	for k, v in state_dict.items():
		if k.startswith('module.'):
			new_state_dict[k[7:]] = v  # 移除 'module.' 前缀
		else:
			new_state_dict[k] = v

	# 创建模型
	net = FFDNet_DWT(num_input_channels=in_ch)

	# 加载模型权重
	net.load_state_dict(new_state_dict)

	# 如果使用 GPU，将模型移动到 GPU
	if args['cuda']:
		device_ids = [0]
		model = nn.DataParallel(net, device_ids=device_ids).cuda()
	else:
		model = net

	# Sets the model in evaluation mode (e.g. it removes BN)
	model.eval()

	# Sets data type according to CPU or GPU modes
	if args['cuda']:
		dtype = torch.cuda.FloatTensor
	else:
		dtype = torch.FloatTensor

	# Add noise
	if args['add_noise']:
		noise = torch.FloatTensor(imorig.size()).\
				normal_(mean=0, std=args['noise_sigma'])
		imnoisy = imorig + noise
	else:
		imnoisy = imorig.clone()

        # Test mode
	with torch.no_grad(): # PyTorch v0.4.0
	    imorig, imnoisy = Variable(imorig.type(dtype)), \
	    				Variable(imnoisy.type(dtype))
	    nsigma = Variable(
	    		torch.FloatTensor([args['noise_sigma']]).type(dtype))

	# Measure runtime
	start_t = time.time()

	# Estimate noise and subtract it to the input image
	im_noise_estim = model(imnoisy, nsigma)
	outim = torch.clamp(imnoisy-im_noise_estim, 0., 1.)
	stop_t = time.time()

	if expanded_h:
		imorig = imorig[:, :, :-1, :]
		outim = outim[:, :, :-1, :]
		imnoisy = imnoisy[:, :, :-1, :]

	if expanded_w:
		imorig = imorig[:, :, :, :-1]
		outim = outim[:, :, :, :-1]
		imnoisy = imnoisy[:, :, :, :-1]

	# Compute PSNR and log it
	if rgb_den:
		logger.info("### RGB denoising ###")
	else:
		logger.info("### Grayscale denoising ###")
	if args['add_noise']:
		psnr = batch_psnr(outim, imorig, 1.)
		psnr_noisy = batch_psnr(imnoisy, imorig, 1.)

		logger.info("\tPSNR noisy {0:0.2f}dB".format(psnr_noisy))
		logger.info("\tPSNR denoised {0:0.2f}dB".format(psnr))
	else:
		logger.info("\tNo noise was added, cannot compute PSNR")
	logger.info("\tRuntime {0:0.4f}s".format(stop_t-start_t))

	# Compute PSNR and SSIM
	if args['add_noise']:
		psnr = batch_psnr(outim, imorig, 1.)
		psnr_noisy = batch_psnr(imnoisy, imorig, 1.)

		# ===== SSIM =====
		out_np = outim.detach().squeeze().cpu().numpy()
		orig_np = imorig.detach().squeeze().cpu().numpy()

		if rgb_den:
			out_np = np.transpose(out_np, (1, 2, 0))
			orig_np = np.transpose(orig_np, (1, 2, 0))
			ssim_val = compare_ssim(out_np, orig_np, data_range=1.0, channel_axis=2)
		else:
			ssim_val = compare_ssim(out_np, orig_np, data_range=1.0)

		logger.info("\tPSNR denoised {0:0.2f}dB".format(psnr))
		logger.info("\tSSIM denoised {0:0.4f}".format(ssim_val))

		# ===== 写入 out.txt =====
		with open("out.txt", "a") as f:
			f.write(
				"Image: {}  Sigma: {}  PSNR: {:.4f}  SSIM: {:.4f}\n".format(
					os.path.basename(args['input']),
					args['noise_sigma'] * 255,
					psnr,
					ssim_val
				)
			)

	# Compute difference
	diffout   = 2*(outim - imorig) + .5
	diffnoise = 2*(imnoisy-imorig) + .5

	# Save images
	if not args['dont_save_results']:
		noisyimg = variable_to_cv2_image(imnoisy)
		outimg = variable_to_cv2_image(outim)
		cv2.imwrite("noisy.png", noisyimg)
		cv2.imwrite("ffdnet.png", outimg)
		if args['add_noise']:
 			cv2.imwrite("noisy_diff.png", variable_to_cv2_image(diffnoise))
 			cv2.imwrite("ffdnet_diff.png", variable_to_cv2_image(diffout))

if __name__ == "__main__":
	# Parse arguments
	parser = argparse.ArgumentParser(description="FFDNet_Test")
	parser.add_argument('--add_noise', type=str, default="True")
	parser.add_argument("--input", type=str, default="testsets/Set12/07.png", \
						help='path to input image')
	parser.add_argument("--suffix", type=str, default="png", \
						help='suffix to add to output name')
	parser.add_argument("--noise_sigma", type=float, default=40, \
						help='noise level used on test set')
	parser.add_argument("--dont_save_results", action='store_true', \
						help="don't save output images")
	parser.add_argument("--no_gpu", action='store_true', \
						help="run model on CPU")
	argspar = parser.parse_args()
	# Normalize noises ot [0, 1]
	argspar.noise_sigma /= 255.

	# String to bool
	argspar.add_noise = (argspar.add_noise.lower() == 'true')

	# use CUDA?
	argspar.cuda = not argspar.no_gpu and torch.cuda.is_available()

	print("\n### Testing FFDNet model ###")
	print("> Parameters:")
	for p, v in zip(argspar.__dict__.keys(), argspar.__dict__.values()):
		print('\t{}: {}'.format(p, v))
	print('\n')

	test_ffdnet(**vars(argspar))




"""
Denoise an image with the FFDNet denoising method

Copyright (C) 2018, Matias Tassano <matias.tassano@parisdescartes.fr>

This program is free software: you can use, modify and/or
redistribute it under the terms of the GNU General Public
License as published by the Free Software Foundation, either
version 3 of the License, or (at your option) any later
version. You should have received a copy of this license along
this program. If not, see <http://www.gnu.org/licenses/>.
"""
# import os  # 导入操作系统模块，用于文件路径操作等
# os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'  # 修复OpenMP库重复加载的问题
# import argparse  # 导入用于解析命令行参数的模块
# from torch.serialization import add_safe_globals  # 导入PyTorch序列化安全性相关函数
# add_safe_globals([argparse.Namespace])  # 将argparse.Namespace添加到安全全局变量中
# import time  # 导入时间模块，用于测量运行时间
# import numpy as np  # 导入NumPy库，用于数值计算
# import cv2  # 导入OpenCV库，用于图像处理
# import torch  # 导入PyTorch库，用于深度学习
# import torch.nn as nn  # 导入PyTorch神经网络模块
# from torch.autograd import Variable  # 导入PyTorch变量模块
# from models import FFDNet_DWT  # 导入自定义的FFDNet模型
# from utils import batch_psnr, normalize, init_logger_ipol, \
#     variable_to_cv2_image, remove_dataparallel_wrapper, is_rgb  # 导入自定义的工具函数
#
# # 设置CUDA设备的环境变量
# os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"
#
# def test_ffdnet(**args):
#     r"""Denoises an input image with FFDNet
#     """
#     # 初始化日志记录器
#     logger = init_logger_ipol()
#
#     # 检查输入图像是否存在，并判断是否为RGB图像
#     try:
#         rgb_den = is_rgb(args['input'])  # 检查输入图像是否为RGB格式
#     except:
#         raise Exception('Could not open the input image')  # 如果无法打开图像，抛出异常
#
#     # 将输入图像加载为CxHxW格式的torch.Tensor
#     if rgb_den:  # 如果是RGB图像
#         in_ch = 3  # 输入通道数为3
#         model_fn = ''  # 模型文件路径（RGB模式下为空）
#         imorig = cv2.imread(args['input'])  # 使用OpenCV读取图像
#         # 将图像从HxWxC格式转换为CxHxW格式，并从BGR转换为RGB
#         imorig = (cv2.cvtColor(imorig, cv2.COLOR_BGR2RGB)).transpose(2, 0, 1)
#     else:  # 如果是灰度图像
#         in_ch = 1  # 输入通道数为1
#         model_fn = 'logs/ckpt_e70.pth'  # 模型文件路径（灰度模式下指定）
#         imorig = cv2.imread(args['input'], cv2.IMREAD_GRAYSCALE)  # 以灰度模式读取图像
#         imorig = np.expand_dims(imorig, 0)  # 将图像扩展为单通道
#     imorig = np.expand_dims(imorig, 0)  # 在第0维添加一个维度，表示批量大小
#
#     # 处理图像尺寸为奇数的情况
#     expanded_h = False  # 标记是否扩展了高度
#     expanded_w = False  # 标记是否扩展了宽度
#     sh_im = imorig.shape  # 获取图像的形状
#     if sh_im[2] % 2 == 1:  # 如果高度为奇数
#         expanded_h = True
#         # 在高度方向上扩展图像
#         imorig = np.concatenate((imorig, imorig[:, :, -1, :][:, :, np.newaxis, :]), axis=2)
#
#     if sh_im[3] % 2 == 1:  # 如果宽度为奇数
#         expanded_w = True
#         # 在宽度方向上扩展图像
#         imorig = np.concatenate((imorig, imorig[:, :, :, -1][:, :, :, np.newaxis]), axis=3)
#
#     imorig = normalize(imorig)  # 对图像进行归一化
#     imorig = torch.Tensor(imorig)  # 将图像转换为PyTorch张量
#
#     # 获取模型文件的绝对路径
#     model_fn = os.path.join(os.path.abspath(os.path.dirname(__file__)), model_fn)
#
#     # 创建FFDNet模型
#     print('Loading model ...\n')
#     net = FFDNet_DWT(num_input_channels=in_ch)  # 根据输入通道数初始化模型
#
#     # 加载保存的模型权重
#     if args['cuda']:  # 如果使用CUDA
#         checkpoint = torch.load(model_fn)  # 加载模型文件
#         state_dict = checkpoint['state_dict']  # 提取模型状态字典
#         device_ids = [0]  # 指定使用的GPU设备ID
#         model = nn.DataParallel(net, device_ids=device_ids).cuda()  # 使用DataParallel将模型放到GPU上
#     else:  # 如果不使用CUDA
#         checkpoint = torch.load(model_fn, map_location='cpu')  # 将模型加载到CPU
#         state_dict = checkpoint['state_dict']
#         # 如果在CPU模式下，移除DataParallel包装器
#         state_dict = remove_dataparallel_wrapper(state_dict)
#         model = net
#
#     model.load_state_dict(state_dict)  # 加载模型权重
#
#     # 将模型设置为评估模式（例如移除BatchNorm）
#     model.eval()
#
#     # 根据CPU或GPU模式设置数据类型
#     if args['cuda']:
#         dtype = torch.cuda.FloatTensor  # 如果使用CUDA，数据类型为CUDA FloatTensor
#     else:
#         dtype = torch.FloatTensor  # 如果不使用CUDA，数据类型为CPU FloatTensor
#
#     # 添加噪声
#     if args['add_noise']:  # 如果需要添加噪声
#         noise = torch.FloatTensor(imorig.size()).normal_(mean=0, std=args['noise_sigma'])  # 生成高斯噪声
#         imnoisy = imorig + noise  # 将噪声添加到原始图像
#     else:
#         imnoisy = imorig.clone()  # 如果不需要添加噪声，则直接克隆原始图像
#
#     # 测试模式
#     with torch.no_grad():  # PyTorch v0.4.0，禁用梯度计算以节省内存
#         imorig, imnoisy = Variable(imorig.type(dtype)), Variable(imnoisy.type(dtype))  # 将图像转换为Variable
#         nsigma = Variable(torch.FloatTensor([args['noise_sigma']]).type(dtype))  # 将噪声标准差转换为Variable
#
#     # 测量运行时间
#     start_t = time.time()
#
#     # 估计噪声并从输入图像中减去
#     im_noise_estim = model(imnoisy, nsigma)  # 使用模型估计噪声
#     outim = torch.clamp(imnoisy - im_noise_estim, 0., 1.)  # 从噪声图像中减去估计的噪声，并将结果限制在[0, 1]范围内
#     stop_t = time.time()
#
#     # 如果之前扩展了图像尺寸，恢复原始尺寸
#     if expanded_h:
#         imorig = imorig[:, :, :-1, :]  # 去掉高度方向上扩展的部分
#         outim = outim[:, :, :-1, :]
#         imnoisy = imnoisy[:, :, :-1, :]
#
#     if expanded_w:
#         imorig = imorig[:, :, :, :-1]  # 去掉宽度方向上扩展的部分
#         outim = outim[:, :, :, :-1]
#         imnoisy = imnoisy[:, :, :, :-1]
#
#     # 计算PSNR并记录日志
#     if rgb_den:  # 如果是RGB图像
#         logger.info("### RGB denoising ###")
#     else:  # 如果是灰度图像
#         logger.info("### Grayscale denoising ###")
#     if args['add_noise']:  # 如果添加了噪声
#         psnr = batch_psnr(outim, imorig, 1.)  # 计算去噪后的PSNR
#         psnr_noisy = batch_psnr(imnoisy, imorig, 1.)  # 计算噪声图像的PSNR
#
#         logger.info("\tPSNR noisy {0:0.2f}dB".format(psnr_noisy))  # 记录噪声图像的PSNR
#         logger.info("\tPSNR denoised {0:0.2f}dB".format(psnr))  # 记录去噪图像的PSNR
#     else:
#         logger.info("\tNo noise was added, cannot compute PSNR")  # 如果未添加噪声，则无法计算PSNR
#     logger.info("\tRuntime {0:0.4f}s".format(stop_t - start_t))  # 记录运行时间
#
#     # 计算差异图像
#     diffout = 2 * (outim - imorig) + .5  # 计算去噪图像与原始图像的差异
#     diffnoise = 2 * (imnoisy - imorig) + .5  # 计算噪声图像与原始图像的差异
#
#     # 保存图像
#     if not args['dont_save_results']:  # 如果需要保存结果
#         noisyimg = variable_to_cv2_image(imnoisy)  # 将噪声图像转换为OpenCV格式
#         outimg = variable_to_cv2_image(outim)  # 将去噪图像转换为OpenCV格式
#         cv2.imwrite("noisy.png", noisyimg)  # 保存噪声图像
#         cv2.imwrite("ffdnet.png", outimg)  # 保存去噪图像
#         if args['add_noise']:  # 如果添加了噪声
#             cv2.imwrite("noisy_diff.png", variable_to_cv2_image(diffnoise))  # 保存噪声差异图像
#             cv2.imwrite("ffdnet_diff.png", variable_to_cv2_image(diffout))  # 保存去噪差异图像
#
# if __name__ == "__main__":
#     # 解析命令行参数
#     parser = argparse.ArgumentParser(description="FFDNet_Test")
#     parser.add_argument('--add_noise', type=str, default="True")  # 是否添加噪声
#     parser.add_argument("--input", type=str, default="testsets/Set12/02.png", \
#                         help='path to input image')  # 输入图像路径
#     parser.add_argument("--suffix", type=str, default=".png", \
#                         help='suffix to add to output name')  # 输出文件后缀
#     parser.add_argument("--noise_sigma", type=float, default=68, \
#                         help='noise level used on test set')  # 噪声标准差
#     parser.add_argument("--dont_save_results", action='store_true', \
#                         help="don't save output images")  # 是否保存结果图像
#     parser.add_argument("--no_gpu", action='store_true', \
#                         help="run model on CPU")  # 是否在CPU上运行模型
#     argspar = parser.parse_args()  # 解析命令行参数
#
#     # 将噪声标准差归一化到[0, 1]范围
#     argspar.noise_sigma /= 255.
#
#     # 将字符串参数转换为布尔值
#     argspar.add_noise = (argspar.add_noise.lower() == 'true')
#
#     # 判断是否使用CUDA
#     argspar.cuda = not argspar.no_gpu and torch.cuda.is_available()
#
#     print("\n### Testing FFDNet model ###")
#     print("> Parameters:")  # 打印参数信息
#     for p, v in zip(argspar.__dict__.keys(), argspar.__dict__.values()):
#         print('\t{}: {}'.format(p, v))
#     print('\n')
#
#     test_ffdnet(**vars(argspar))  # 调用测试函数


# 测试Set12

# import os
# os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'  # 修复OpenMP库重复加载的问题
# import numpy as np
# import cv2
# import torch
# import torch.nn as nn
# from torch.autograd import Variable
# from models import FFDNet_DWT
# from utils import batch_psnr, normalize, remove_dataparallel_wrapper
#
#
# def process_dataset_with_model(model_path, image_dir, noise_sigma, use_cuda=True):
#     in_ch = 1
#     net = FFDNet_DWT(num_input_channels=in_ch)
#
#     if use_cuda:
#         checkpoint = torch.load(model_path, weights_only=False)
#         state_dict = checkpoint['state_dict']
#         device_ids = [0]
#         model = nn.DataParallel(net, device_ids=device_ids).cuda()
#     else:
#         checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
#         state_dict = remove_dataparallel_wrapper(checkpoint['state_dict'])
#         model = net
#
#     model.load_state_dict(state_dict)
#     model.eval()
#
#     dtype = torch.cuda.FloatTensor if use_cuda else torch.FloatTensor
#
#     image_files = [f for f in os.listdir(image_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
#     total_psnr = 0.0
#     count = 0
#
#     for img_name in image_files:
#         img_path = os.path.join(image_dir, img_name)
#         imorig = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
#         if imorig is None:
#             continue
#         imorig = np.expand_dims(imorig, 0)
#         imorig = np.expand_dims(imorig, 0)
#
#         expanded_h = imorig.shape[2] % 2 == 1
#         expanded_w = imorig.shape[3] % 2 == 1
#         if expanded_h:
#             imorig = np.concatenate((imorig, imorig[:, :, -1:, :]), axis=2)
#         if expanded_w:
#             imorig = np.concatenate((imorig, imorig[:, :, :, -1:]), axis=3)
#
#         imorig = normalize(imorig)
#         imorig = torch.Tensor(imorig)
#
#         if use_cuda:
#             imorig = Variable(imorig.type(dtype))
#         else:
#             imorig = Variable(imorig.type(dtype))
#
#         noise = torch.FloatTensor(imorig.size()).normal_(mean=0, std=noise_sigma)
#         noise = noise.to(imorig.device)
#         imnoisy = imorig + noise
#         nsigma = Variable(torch.FloatTensor([noise_sigma]).type(dtype))
#
#         with torch.no_grad():
#             out = torch.clamp(imnoisy - model(imnoisy, nsigma), 0., 1.)
#
#         if expanded_h:
#             imorig = imorig[:, :, :-1, :]
#             out = out[:, :, :-1, :]
#         if expanded_w:
#             imorig = imorig[:, :, :, :-1]
#             out = out[:, :, :, :-1]
#
#         psnr = batch_psnr(out, imorig, 1.)
#         total_psnr += psnr
#         count += 1
#
#     return total_psnr / count if count > 0 else 0
#
#
# if __name__ == "__main__":
#     image_dir = "testsets/Set12"  # 替换为你的数据集路径
#     model_dir = "DWT-models"
#     noise_sigma = 15 / 255.0
#     use_cuda = torch.cuda.is_available()
#
#     output_file = "average_psnr.txt"
#     with open(output_file, 'w') as f:
#         for i in range(1, 101):
#             model_path = os.path.join(model_dir, f"ckpt_e{i}.pth")
#             if not os.path.exists(model_path):
#                 print(f"Model not found: {model_path}")
#                 continue
#             print(f"Processing model {i}...")
#             avg_psnr = process_dataset_with_model(model_path, image_dir, noise_sigma, use_cuda)
#             print(f"Model {i}: Average PSNR = {avg_psnr:.2f}dB")
#             f.write(f"Model {i}: Average PSNR = {avg_psnr:.2f}dB\n")


# 测试BSD68
# import os
# os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'  # 修复OpenMP库重复加载的问题
# import time
# import numpy as np
# import cv2
# import torch
# import torch.nn as nn
# from torch.autograd import Variable
# from models import FFDNet_DWT
# from utils import batch_psnr, normalize, remove_dataparallel_wrapper
#
#
# def process_dataset_with_model(model_path, image_dir, noise_sigma, use_cuda=True):
#     """批量测试数据集上每个模型的平均PSNR"""
#     in_ch = 1
#     net = FFDNet_DWT(num_input_channels=in_ch)
#
#     # ------------------------------
#     # 加载模型参数
#     # ------------------------------
#     if use_cuda:
#         checkpoint = torch.load(model_path, weights_only=False)
#         state_dict = checkpoint['state_dict']
#         device_ids = [0]
#         model = nn.DataParallel(net, device_ids=device_ids).cuda()
#     else:
#         checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
#         state_dict = remove_dataparallel_wrapper(checkpoint['state_dict'])
#         model = net
#
#     model.load_state_dict(state_dict)
#     model.eval()
#
#     dtype = torch.cuda.FloatTensor if use_cuda else torch.FloatTensor
#
#     # ------------------------------
#     # 遍历数据集图像
#     # ------------------------------
#     image_files = [f for f in os.listdir(image_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
#     total_psnr = 0.0
#     count = 0
#
#     for img_name in image_files:
#         img_path = os.path.join(image_dir, img_name)
#         imorig = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
#         if imorig is None:
#             continue
#
#         # 转为 (1,1,H,W)
#         imorig = np.expand_dims(imorig, 0)
#         imorig = np.expand_dims(imorig, 0)
#
#         # ✅ 确保图像尺寸为偶数（兼容 DWT）
#         H, W = imorig.shape[2], imorig.shape[3]
#         H_even, W_even = H // 2 * 2, W // 2 * 2
#         if H != H_even or W != W_even:
#             imorig = imorig[:, :, :H_even, :W_even]
#
#         # 归一化并转为张量
#         imorig = normalize(imorig)
#         imorig = torch.Tensor(imorig)
#
#         if use_cuda:
#             imorig = Variable(imorig.type(dtype))
#         else:
#             imorig = Variable(imorig.type(dtype))
#
#         # 加噪声
#         noise = torch.FloatTensor(imorig.size()).normal_(mean=0, std=noise_sigma)
#         noise = noise.to(imorig.device)
#         imnoisy = imorig + noise
#         nsigma = Variable(torch.FloatTensor([noise_sigma]).type(dtype))
#
#         # ------------------------------
#         # 去噪推理
#         # ------------------------------
#         with torch.no_grad():
#             out = torch.clamp(imnoisy - model(imnoisy, nsigma), 0., 1.)
#
#         # ------------------------------
#         # 计算 PSNR
#         # ------------------------------
#         psnr = batch_psnr(out, imorig, 1.)
#         total_psnr += psnr
#         count += 1
#
#         print(f"Processed {img_name}: PSNR = {psnr:.2f}dB")
#
#     return total_psnr / count if count > 0 else 0
#
#
# # ------------------------------
# # 主程序
# # ------------------------------
# if __name__ == "__main__":
#     image_dir = "testsets/BSD68"   # 数据集路径
#     model_dir = "logs"             # 模型文件夹
#     noise_sigma = 75 / 255.0       # 噪声强度
#     use_cuda = torch.cuda.is_available()
#
#     output_file = "average_psnr.txt"
#     with open(output_file, 'w') as f:
#         for i in range(1, 101):
#             model_path = os.path.join(model_dir, f"ckpt_e{i}.pth")
#             if not os.path.exists(model_path):
#                 print(f"Model not found: {model_path}")
#                 continue
#
#             print(f"\n=== Processing model {i} ===")
#             avg_psnr = process_dataset_with_model(model_path, image_dir, noise_sigma, use_cuda)
#             print(f"Model {i}: Average PSNR = {avg_psnr:.2f}dB")
#             f.write(f"Model {i}: Average PSNR = {avg_psnr:.2f}dB\n")


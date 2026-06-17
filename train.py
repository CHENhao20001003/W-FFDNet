"""
Trains a FFDNet model

By default, the training starts with a learning rate equal to 1e-3 (--lr).
After the number of epochs surpasses the first milestone (--milestone), the
lr gets divided by 100. Up until this point, the orthogonalization technique
described in the FFDNet paper is performed (--no_orthog to set it off).

Copyright (C) 2018, Matias Tassano <matias.tassano@parisdescartes.fr>

This program is free software: you can use, modify and/or
redistribute it under the terms of the GNU General Public
License as published by the Free Software Foundation, either
version 3 of the License, or (at your option) any later
version. You should have received a copy of this license along
this program. If not, see <<url id="d014dbk06op4ljm4v2o0" type="url" status="parsed" title="Licenses&#xA;- GNU Project - Free Software Foundation" wc="12376">http://www.gnu.org/licenses/</url> >.
"""
# import os
# os.environ['KMP_DUPLICATE_LIB_OK']='True'
# import argparse  # 导入解析命令行参数的模块
# import numpy as np  # 导入 NumPy，用于数值计算
# import torch  # 导入 PyTorch，用于深度学习
# import torch.nn as nn  # 导入 PyTorch 的神经网络模块
# import torch.optim as optim  # 导入 PyTorch 的优化器模块
# from torch.autograd import Variable  # 导入 PyTorch 的自动梯度计算模块
# from torch.utils.data import DataLoader  # 导入 PyTorch 的数据加载器模块
# import torchvision.utils as utils  # 导入 PyTorch 的图像工具模块
# from tensorboardX import SummaryWriter  # 导入 TensorBoardX，用于可视化训练过程
# from models import FFDNet_DWT  # 从 models 模块导入 FFDNet 模型
# from dataset import Dataset  # 从 dataset 模块导入 Dataset 类
# from utils import weights_init_kaiming, batch_psnr, init_logger, \
# 			svd_orthogonalization  # 从 utils 模块导入工具函数
#
# # 设置环境变量，指定 GPU 设备
# os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"
#
# def main(args):
# 	r"""Performs the main training loop
# 	"""
# 	# Load dataset
# 	print('> Loading dataset ...')
# 	dataset_train = Dataset(train=True, gray_mode=args.gray, shuffle=True)  # 加载训练集
# 	dataset_val = Dataset(train=False, gray_mode=args.gray, shuffle=False)  # 加载验证集
# 	loader_train = DataLoader(dataset=dataset_train, num_workers=6, \
# 							   batch_size=args.batch_size, shuffle=True)  # 创建训练集的数据加载器
# 	print("\t# of training samples: %d\n" % int(len(dataset_train)))  # 打印训练样本数量
#
# 	# Init loggers
# 	if not os.path.exists(args.log_dir):  # 如果日志目录不存在，则创建
# 		os.makedirs(args.log_dir)
# 	writer = SummaryWriter(args.log_dir)  # 创建 TensorBoardX 的 SummaryWriter
# 	logger = init_logger(args)  # 初始化日志记录器
#
# 	# Create model
# 	if not args.gray:  # 如果不是灰度模式
# 		in_ch = 3  # 输入通道数为 3（RGB）
# 	else:
# 		in_ch = 1  # 输入通道数为 1（灰度）
# 	net = FFDNet_DWT(num_input_channels=in_ch)  # 创建 FFDNet 模型
# 	# Initialize model with He init
# 	net.apply(weights_init_kaiming)  # 使用 He 初始化模型权重
# 	# Define loss
# 	criterion = nn.MSELoss(size_average=False)  # 定义均方误差损失函数
#
# 	# Move to GPU
# 	device_ids = [0]  # 指定 GPU 设备
# 	model = nn.DataParallel(net, device_ids=device_ids).cuda()  # 将模型移动到 GPU
# 	criterion.cuda()  # 将损失函数移动到 GPU
#
# 	# Optimizer
# 	optimizer = optim.Adam(model.parameters(), lr=args.lr)  # 定义 Adam 优化器
#
# 	# Resume training or start anew
# 	if args.resume_training:  # 如果需要恢复训练
# 		resumef = os.path.join(args.log_dir, 'ckpt.pth')  # 检查点文件路径
# 		if os.path.isfile(resumef):  # 如果检查点文件存在
# 			checkpoint = torch.load(resumef)  # 加载检查点
# 			print("> Resuming previous training")
# 			model.load_state_dict(checkpoint['state_dict'])  # 加载模型权重
# 			optimizer.load_state_dict(checkpoint['optimizer'])  # 加载优化器状态
# 			new_epoch = args.epochs  # 新的训练轮数
# 			new_milestone = args.milestone  # 新的学习率衰减里程碑
# 			current_lr = args.lr  # 当前学习率
# 			args = checkpoint['args']  # 加载之前的参数
# 			training_params = checkpoint['training_params']  # 加载训练参数
# 			start_epoch = training_params['start_epoch']  # 获取开始的轮数
# 			args.epochs = new_epoch  # 更新训练轮数
# 			args.milestone = new_milestone  # 更新学习率衰减里程碑
# 			args.lr = current_lr  # 更新学习率
# 			print("=> loaded checkpoint '{}' (epoch {})"\
# 				  .format(resumef, start_epoch))
# 			print("=> loaded parameters :")
# 			print("==> checkpoint['optimizer']['param_groups']")
# 			print("\t{}".format(checkpoint['optimizer']['param_groups']))
# 			print("==> checkpoint['training_params']")
# 			for k in checkpoint['training_params']:
# 				print("\t{}, {}".format(k, checkpoint['training_params'][k]))
# 			argpri = vars(checkpoint['args'])
# 			print("==> checkpoint['args']")
# 			for k in argpri:
# 				print("\t{}, {}".format(k, argpri[k]))
#
# 			args.resume_training = False  # 设置恢复训练标志为 False
# 		else:
# 			raise Exception("Couldn't resume training with checkpoint {}".\
# 				   format(resumef))  # 如果检查点文件不存在，抛出异常
# 	else:
# 		start_epoch = 0  # 从第 0 轮开始训练
# 		training_params = {}  # 初始化训练参数
# 		training_params['step'] = 0  # 初始化训练步数
# 		training_params['current_lr'] = 0  # 初始化当前学习率
# 		training_params['no_orthog'] = args.no_orthog  # 是否不进行正交化
#
# 	# Training
# 	for epoch in range(start_epoch, args.epochs):  # 遍历训练轮数
# 		# Learning rate value scheduling according to args.milestone
# 		if epoch > args.milestone[1]:  # 如果超过第二个里程碑
# 			current_lr = args.lr / 1000.  # 学习率衰减为初始值的 1/1000
# 			training_params['no_orthog'] = True  # 停止正交化
# 		elif epoch > args.milestone[0]:  # 如果超过第一个里程碑
# 			current_lr = args.lr / 10.  # 学习率衰减为初始值的 1/10
# 		else:
# 			current_lr = args.lr  # 使用初始学习率
#
# 		# set learning rate in optimizer
# 		for param_group in optimizer.param_groups:  # 遍历优化器的参数组
# 			param_group["lr"] = current_lr  # 设置学习率
# 		print('learning rate %f' % current_lr)  # 打印当前学习率
#
# 		# train
# 		for i, data in enumerate(loader_train, 0):  # 遍历训练数据
# 			# Pre-training step
# 			model.train()  # 将模型设置为训练模式
# 			model.zero_grad()  # 清零梯度
# 			optimizer.zero_grad()  # 清零优化器梯度
#
# 			# inputs: noise and noisy image
# 			img_train = data  # 获取训练图像
# 			noise = torch.zeros(img_train.size())  # 创建噪声张量
# 			stdn = np.random.uniform(args.noiseIntL[0], args.noiseIntL[1], \
# 							size=noise.size()[0])  # 随机生成噪声标准差
# 			for nx in range(noise.size()[0]):  # 遍历噪声张量
# 				sizen = noise[0, :, :, :].size()  # 获取噪声张量的大小
# 				noise[nx, :, :, :] = torch.FloatTensor(sizen).\
# 									normal_(mean=0, std=stdn[nx])  # 生成高斯噪声
# 			imgn_train = img_train + noise  # 添加噪声到图像
# 			# Create input Variables
# 			img_train = Variable(img_train.cuda())  # 将图像移动到 GPU
# 			imgn_train = Variable(imgn_train.cuda())  # 将噪声图像移动到 GPU
# 			noise = Variable(noise.cuda())  # 将噪声移动到 GPU
# 			stdn_var = Variable(torch.cuda.FloatTensor(stdn))  # 将噪声标准差移动到 GPU
#
# 			# Evaluate model and optimize it
# 			out_train = model(imgn_train, stdn_var)  # 前向传播
# 			loss = criterion(out_train, noise) / (imgn_train.size()[0]*2)  # 计算损失
# 			loss.backward()  # 反向传播
# 			optimizer.step()  # 更新模型参数
#
# 			# Results
# 			model.eval()  # 将模型设置为评估模式
# 			out_train = torch.clamp(imgn_train-model(imgn_train, stdn_var), 0., 1.)  # 限制输出范围
# 			psnr_train = batch_psnr(out_train, img_train, 1.)  # 计算 PSNR
#
# 			# Log results
# 			if training_params['step'] % args.save_every == 0:  # 如果达到保存间隔
# 				# Apply regularization by orthogonalizing filters
# 				if not training_params['no_orthog']:  # 如果需要正交化
# 					model.apply(svd_orthogonalization)  # 应用正交化
#
# 				# Log the scalar values
# 				writer.add_scalar('loss', loss.item(), training_params['step'])  # 记录损失
# 				writer.add_scalar('PSNR on training data', psnr_train, \
# 					  training_params['step'])  # 记录训练 PSNR
# 				print("[epoch %d][%d/%d] loss: %.4f PSNR_train: %.4f" %\
# 					(epoch+1, i+1, len(loader_train), loss.item(), psnr_train))
# 			training_params['step'] += 1  # 增加训练步数
# 		# The end of each epoch
# 		model.eval()  # 将模型设置为评估模式
#
# 		# Validation
# 		psnr_val = 0  # 初始化验证 PSNR
# 		for valimg in dataset_val:  # 遍历验证集
# 			img_val = torch.unsqueeze(valimg, 0)  # 扩展维度
# 			noise = torch.FloatTensor(img_val.size()).\
# 					normal_(mean=0, std=args.val_noiseL)  # 生成验证噪声
# 			imgn_val = img_val + noise  # 添加噪声到验证图像
# 			img_val, imgn_val = Variable(img_val.cuda()), Variable(imgn_val.cuda())  # 移动到 GPU
# 			sigma_noise = Variable(torch.cuda.FloatTensor([args.val_noiseL]))  # 噪声标准差
# 			out_val = torch.clamp(imgn_val-model(imgn_val, sigma_noise), 0., 1.)  # 前向传播并限制范围
# 			psnr_val += batch_psnr(out_val, img_val, 1.)  # 累加 PSNR
# 		psnr_val /= len(dataset_val)  # 计算平均 PSNR
# 		print("\n[epoch %d] PSNR_val: %.4f" % (epoch+1, psnr_val))
# 		writer.add_scalar('PSNR on validation data', psnr_val, epoch)  # 记录验证 PSNR
# 		writer.add_scalar('Learning rate', current_lr, epoch)  # 记录学习率
#
# 		# Log val images
# 		try:
# 			if epoch == 0:  # 如果是第一轮
# 				# Log graph of the model
# 				writer.add_graph(model, (imgn_val, sigma_noise), )  # 记录模型图
# 				# Log validation images
# 				for idx in range(2):  # 记录前两张验证图像
# 					imclean = utils.make_grid(img_val.data[idx].clamp(0., 1.), \
# 											nrow=2, normalize=False, scale_each=False)
# 					imnsy = utils.make_grid(imgn_val.data[idx].clamp(0., 1.), \
# 											nrow=2, normalize=False, scale_each=False)
# 					writer.add_image('Clean validation image {}'.format(idx), imclean, epoch)
# 					writer.add_image('Noisy validation image {}'.format(idx), imnsy, epoch)
# 			for idx in range(2):  # 记录前两张重建图像
# 				imrecons = utils.make_grid(out_val.data[idx].clamp(0., 1.), \
# 										nrow=2, normalize=False, scale_each=False)
# 				writer.add_image('Reconstructed validation image {}'.format(idx), \
# 								imrecons, epoch)
# 			# Log training images
# 			imclean = utils.make_grid(img_train.data, nrow=8, normalize=True, \
# 						 scale_each=True)
# 			writer.add_image('Training patches', imclean, epoch)
#
# 		except Exception as e:  # 捕获异常
# 			logger.error("Couldn't log results: {}".format(e))
#
# 		# save model and checkpoint
# 		training_params['start_epoch'] = epoch + 1  # 更新开始轮数
# 		torch.save(model.state_dict(), os.path.join(args.log_dir, 'ckpt_gray.pth'))  # 保存模型权重
# 		save_dict = { \
# 			'state_dict': model.state_dict(), \
# 			'optimizer' : optimizer.state_dict(), \
# 			'training_params': training_params, \
# 			'args': args\
# 			}
# 		torch.save(save_dict, os.path.join(args.log_dir, 'ckpt_gray.pth'))  # 保存检查点
# 		if epoch % args.save_every_epochs == 0:  # 如果达到保存间隔
# 			torch.save(save_dict, os.path.join(args.log_dir, \
# 									  'ckpt_e{}.pth'.format(epoch+1)))
# 		del save_dict  # 删除保存字典
#
# if __name__ == "__main__":
#
# 	parser = argparse.ArgumentParser(description="FFDNet")  # 创建命令行参数解析器
# 	parser.add_argument("--gray", action='store_true',default=True,\
# 						help='train grayscale image denoising instead of RGB')  # 是否训练灰度图像
# 	parser.add_argument("--log_dir", type=str, default="logs", \
# 					 help='path of log files')  # 日志文件路径
# 	#Training parameters
# 	parser.add_argument("--batch_size", type=int, default=128, 	\
# 					 help="Training batch size")  # 训练批次大小
# 	parser.add_argument("--epochs", "--e", type=int, default=80, \
# 					 help="Number of total training epochs")  # 总训练轮数
# 	parser.add_argument("--resume_training", "--r", action='store_true',\
# 						help="resume training from a previous checkpoint")  # 是否恢复训练
# 	parser.add_argument("--milestone", nargs=2, type=int, default=[50, 60], \
# 						help="When to decay learning rate; should be lower than 'epochs'")  # 学习率衰减里程碑
# 	parser.add_argument("--lr", type=float, default=1e-3, \
# 					 help="Initial learning rate")  # 初始学习率
# 	parser.add_argument("--no_orthog", action='store_true',\
# 						help="Don't perform orthogonalization as regularization")  # 是否不进行正交化
# 	parser.add_argument("--save_every", type=int, default=10,\
# 						help="Number of training steps to log psnr and perform \
# 						orthogonalization")  # 保存间隔
# 	parser.add_argument("--save_every_epochs", type=int, default=1,\
# 						help="Number of training epochs to save state")  # 保存检查点间隔
# 	parser.add_argument("--noiseIntL", nargs=2, type=int, default=[0, 75], \
# 					 help="Noise training interval")  # 噪声训练区间
# 	parser.add_argument("--val_noiseL", type=float, default=25, \
# 						help='noise level used on validation set')  # 验证集噪声水平
# 	argspar = parser.parse_args()  # 解析命令行参数
# 	# Normalize noise between [0, 1]
# 	argspar.val_noiseL /= 255.  # 归一化验证集噪声水平
# 	argspar.noiseIntL[0] /= 255.  # 归一化噪声训练区间
# 	argspar.noiseIntL[1] /= 255.
#
# 	print("\n### Training FFDNet model ###")
# 	print("> Parameters:")  # 打印训练参数
# 	for p, v in zip(argspar.__dict__.keys(), argspar.__dict__.values()):
# 		print('\t{}: {}'.format(p, v))
# 	print('\n')
#
# 	main(argspar)  # 调用主函数

# import os
# os.environ['KMP_DUPLICATE_LIB_OK']='True'
# import argparse
# import numpy as np
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.autograd import Variable
# from torch.utils.data import DataLoader
# import torchvision.utils as utils
# from tensorboardX import SummaryWriter
# from models import FFDNet_DWT
# from dataset import Dataset
# from utils import weights_init_kaiming, batch_psnr, init_logger
# import matplotlib.pyplot as plt
#
# os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"
#
# def main(args):
#
#     print('> Loading dataset ...')
#     dataset_train = Dataset(train=True, gray_mode=args.gray, shuffle=True)
#     dataset_val = Dataset(train=False, gray_mode=args.gray, shuffle=False)
#     loader_train = DataLoader(dataset=dataset_train, num_workers=6, batch_size=args.batch_size, shuffle=True)
#     print("\t# of training samples: %d\n" % int(len(dataset_train)))
#
#     if not os.path.exists(args.log_dir):
#         os.makedirs(args.log_dir)
#     writer = SummaryWriter(args.log_dir)
#     logger = init_logger(args)
#
#     in_ch = 1 if args.gray else 3
#     net = FFDNet_DWT(num_input_channels=in_ch)
#     net.apply(weights_init_kaiming)
#
#     criterion = nn.MSELoss(size_average=False)
#     model = nn.DataParallel(net, device_ids=[0]).cuda()
#     criterion.cuda()
#
#     optimizer = optim.Adam(model.parameters(), lr=args.lr)
#
#     if args.resume_training:
#         resumef = os.path.join(args.log_dir, 'ckpt.pth')
#         checkpoint = torch.load(resumef)
#         model.load_state_dict(checkpoint['state_dict'])
#         optimizer.load_state_dict(checkpoint['optimizer'])
#         args = checkpoint['args']
#         training_params = checkpoint['training_params']
#         start_epoch = training_params['start_epoch']
#         args.resume_training = False
#     else:
#         start_epoch = 0
#         training_params = {'step':0,'current_lr':0,'no_orthog':args.no_orthog}
#
#     # ✅ save only final curves
#     train_loss_curve = []
#     train_psnr_curve = []
#     val_psnr_curve = []
#
#     for epoch in range(start_epoch, args.epochs):
#
#         epoch_loss_sum = 0
#         epoch_loss_count = 0
#
#         if epoch > args.milestone[1]:
#             current_lr = args.lr / 1000.
#             training_params['no_orthog'] = True
#         elif epoch > args.milestone[0]:
#             current_lr = args.lr / 10.
#         else:
#             current_lr = args.lr
#
#         for param_group in optimizer.param_groups:
#             param_group["lr"] = current_lr
#         print(f"learning rate {current_lr}")
#
#         for i, data in enumerate(loader_train, 0):
#             model.train()
#             optimizer.zero_grad()
#
#             img_train = data
#             noise = torch.zeros(img_train.size())
#             stdn = np.random.uniform(args.noiseIntL[0], args.noiseIntL[1], size=noise.size()[0])
#
#             for nx in range(noise.size()[0]):
#                 sizen = noise[0, :, :, :].size()
#                 noise[nx, :, :, :] = torch.FloatTensor(sizen).normal_(mean=0, std=stdn[nx])
#
#             imgn_train = img_train + noise
#
#             img_train = Variable(img_train.cuda())
#             imgn_train = Variable(imgn_train.cuda())
#             noise = Variable(noise.cuda())
#             stdn_var = Variable(torch.cuda.FloatTensor(stdn))
#
#             out_train = model(imgn_train, stdn_var)
#             loss = criterion(out_train, noise) / (imgn_train.size()[0]*2)
#             loss.backward()
#             optimizer.step()
#
#             epoch_loss_sum += loss.item()
#             epoch_loss_count += 1
#
#             model.eval()
#             out_train = torch.clamp(imgn_train-model(imgn_train, stdn_var), 0., 1.)
#             psnr_train = batch_psnr(out_train, img_train, 1.)
#
#             training_params['step'] += 1
#
#         epoch_avg_loss = epoch_loss_sum / epoch_loss_count
#         train_loss_curve.append(epoch_avg_loss)
#         train_psnr_curve.append(psnr_train)
#         print(f"Epoch {epoch+1} Avg Loss: {epoch_avg_loss:.6f}")
#
#         model.eval()
#         psnr_val = 0
#         for valimg in dataset_val:
#             img_val = torch.unsqueeze(valimg, 0)
#             noise = torch.FloatTensor(img_val.size()).normal_(mean=0, std=args.val_noiseL)
#             imgn_val = img_val + noise
#             img_val, imgn_val = Variable(img_val.cuda()), Variable(imgn_val.cuda())
#             sigma_noise = Variable(torch.cuda.FloatTensor([args.val_noiseL]))
#             out_val = torch.clamp(imgn_val-model(imgn_val, sigma_noise), 0., 1.)
#             psnr_val += batch_psnr(out_val, img_val, 1.)
#         psnr_val /= len(dataset_val)
#         val_psnr_curve.append(psnr_val)
#
#         print(f"[epoch {epoch+1}] PSNR_val: {psnr_val:.4f}")
#
#         training_params['start_epoch'] = epoch + 1
#         save_dict = {
#             'state_dict': model.state_dict(),
#             'optimizer' : optimizer.state_dict(),
#             'training_params': training_params,
#             'args': args
#         }
#         torch.save(save_dict, os.path.join(args.log_dir, 'ckpt_gray.pth'))
#         if epoch % args.save_every_epochs == 0:
#             torch.save(save_dict, os.path.join(args.log_dir, f'ckpt_e{epoch+1}.pth'))
#         del save_dict
#
#     # ✅ Only save final 3 curves
#     def save_curve(data, title, ylabel, filename):
#         plt.figure()
#         plt.plot(data, marker='o')
#         plt.title(title)
#         plt.xlabel("Epoch")
#         plt.ylabel(ylabel)
#         plt.grid(True)
#         plt.savefig(os.path.join(args.log_dir, filename), dpi=300)
#         plt.close()
#
#     save_curve(train_loss_curve, "Final Loss Curve", "Loss", "final_loss_curve.png")
#     save_curve(train_psnr_curve, "Final Train PSNR Curve", "PSNR(dB)", "final_train_psnr_curve.png")
#     save_curve(val_psnr_curve, "Final Val PSNR Curve", "PSNR(dB)", "final_val_psnr_curve.png")
#     print("✅ Saved final Loss/TrainPSNR/ValPSNR curves!")
#
#
# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="FFDNet")
#     parser.add_argument("--gray", action='store_true', default=True)
#     parser.add_argument("--log_dir", type=str, default="logs")
#     parser.add_argument("--batch_size", type=int, default=128)
#     parser.add_argument("--epochs", type=int, default=80)
#     parser.add_argument("--resume_training", action='store_true')
#     parser.add_argument("--milestone", nargs=2, type=int, default=[50, 60])
#     parser.add_argument("--lr", type=float, default=1e-3)
#     parser.add_argument("--no_orthog", action='store_true')
#     parser.add_argument("--save_every", type=int, default=10)
#     parser.add_argument("--save_every_epochs", type=int, default=1)
#     parser.add_argument("--noiseIntL", nargs=2, type=int, default=[0, 75])
#     parser.add_argument("--val_noiseL", type=float, default=25)
#     argspar = parser.parse_args()
#
#     argspar.val_noiseL /= 255.
#     argspar.noiseIntL[0] /= 255.
#     argspar.noiseIntL[1] /= 255.
#
#     print("\n### Training FFDNet-DWT ###")
#     for p, v in zip(argspar.__dict__.keys(), argspar.__dict__.values()):
#         print(f'\t{p}: {v}')
#     print('\n')
#     main(argspar)

import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Variable
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
import matplotlib.pyplot as plt

from models import FFDNet_DWT
from dataset import Dataset
from utils import weights_init_kaiming, batch_psnr, init_logger, svd_orthogonalization


# =============== 绘图函数 ===============
def plot_training_curves(train_losses, val_psnr, lr_list, save_dir):
    plt.figure(figsize=(10,6))
    plt.subplot(2,1,1)
    plt.plot(train_losses, label='Training Loss', color='blue')
    plt.title('Training Loss Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(2,1,2)
    plt.plot(val_psnr, label='Validation PSNR', color='green')
    plt.title('Validation PSNR Curve')
    plt.xlabel('Epoch')
    plt.ylabel('PSNR (dB)')
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'loss_psnr_curve.png'))
    plt.close()

    # 学习率曲线
    plt.figure()
    plt.plot(lr_list, label='Learning Rate', color='red')
    plt.title('Learning Rate Schedule')
    plt.xlabel('Epoch')
    plt.ylabel('LR')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, 'learning_rate_curve.png'))
    plt.close()


# =============== 学习率调度函数 ===============
def adjust_learning_rate(epoch, args):
    """三阶段学习率衰减"""
    if epoch > args.milestone[2]:
        return args.lr / 1000.
    elif epoch > args.milestone[1]:
        return args.lr / 100.
    elif epoch > args.milestone[0]:
        return args.lr / 10.
    else:
        return args.lr


# =============== 主函数 ===============
def main(args):

    print('> Loading dataset ...')
    dataset_train = Dataset(train=True, gray_mode=args.gray, shuffle=True)
    dataset_val = Dataset(train=False, gray_mode=args.gray, shuffle=False)
    loader_train = DataLoader(dataset=dataset_train, num_workers=6, batch_size=args.batch_size, shuffle=True)
    print(f"\t# of training samples: {len(dataset_train)}")

    # Logging
    os.makedirs(args.log_dir, exist_ok=True)
    writer = SummaryWriter(args.log_dir)
    logger = init_logger(args)

    in_ch = 1 if args.gray else 3
    net = FFDNet_DWT(num_input_channels=in_ch)
    net.apply(weights_init_kaiming)

    criterion = nn.MSELoss(reduction='sum')
    model = nn.DataParallel(net, device_ids=[0]).cuda()
    criterion.cuda()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    start_epoch = 0
    training_params = {'step': 0, 'current_lr': 0, 'no_orthog': args.no_orthog}

    # ====== 数据缓存 ======
    train_loss_curve = []
    val_psnr_curve = []
    lr_curve = []

    # =============== 训练循环 ===============
    for epoch in range(start_epoch, args.epochs):

        model.train()
        epoch_loss_sum = 0
        epoch_loss_count = 0

        # 更新学习率
        current_lr = adjust_learning_rate(epoch, args)
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr
        lr_curve.append(current_lr)

        print(f"\nEpoch {epoch+1}/{args.epochs} - Learning Rate: {current_lr:.6f}")

        for i, data in enumerate(loader_train, 0):
            optimizer.zero_grad()
            img_train = data
            noise = torch.zeros(img_train.size())
            stdn = np.random.uniform(args.noiseIntL[0], args.noiseIntL[1], size=noise.size()[0])

            for nx in range(noise.size()[0]):
                sizen = noise[0, :, :, :].size()
                noise[nx, :, :, :] = torch.FloatTensor(sizen).normal_(mean=0, std=stdn[nx])

            imgn_train = img_train + noise
            img_train, imgn_train, noise = img_train.cuda(), imgn_train.cuda(), noise.cuda()
            stdn_var = torch.cuda.FloatTensor(stdn)

            out_train = model(imgn_train, stdn_var)
            loss = criterion(out_train, noise) / (imgn_train.size()[0]*2)
            loss.backward()
            optimizer.step()

            epoch_loss_sum += loss.item()
            epoch_loss_count += 1

            training_params['step'] += 1

        # 平均损失
        avg_loss = epoch_loss_sum / epoch_loss_count
        train_loss_curve.append(avg_loss)
        print(f"Epoch {epoch+1} - Avg Loss: {avg_loss:.6f}")

        # =============== 验证 ===============
        model.eval()
        psnr_val = 0
        with torch.no_grad():
            for valimg in dataset_val:
                img_val = torch.unsqueeze(valimg, 0)
                noise = torch.FloatTensor(img_val.size()).normal_(mean=0, std=args.val_noiseL)
                imgn_val = img_val + noise
                img_val, imgn_val = img_val.cuda(), imgn_val.cuda()
                sigma_noise = torch.cuda.FloatTensor([args.val_noiseL])
                out_val = torch.clamp(imgn_val-model(imgn_val, sigma_noise), 0., 1.)
                psnr_val += batch_psnr(out_val, img_val, 1.)
        psnr_val /= len(dataset_val)
        val_psnr_curve.append(psnr_val)

        print(f"Validation PSNR: {psnr_val:.4f} dB")

        writer.add_scalar('Loss/train', avg_loss, epoch)
        writer.add_scalar('PSNR/val', psnr_val, epoch)

        # 保存模型
        training_params['start_epoch'] = epoch + 1
        save_dict = {
            'state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'training_params': training_params,
            'args': args
        }
        torch.save(save_dict, os.path.join(args.log_dir, f'ckpt_e{epoch+1}.pth'))

    # =============== 绘图保存 ===============
    plot_training_curves(train_loss_curve, val_psnr_curve, lr_curve, args.log_dir)
    print(f"\n✅ 所有曲线已保存到 {args.log_dir}")


# =============== 主入口 ===============
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FFDNet-DWT Training")
    parser.add_argument("--gray", action='store_true', default=True)
    parser.add_argument("--log_dir", type=str, default="logs")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--milestone", nargs=3, type=int, default=[40, 70, 90],
                        help="三个学习率衰减里程碑")
    parser.add_argument("--no_orthog", action='store_true')
    parser.add_argument("--noiseIntL", nargs=2, type=int, default=[0, 75])
    parser.add_argument("--val_noiseL", type=float, default=25)
    args = parser.parse_args()

    args.val_noiseL /= 255.
    args.noiseIntL[0] /= 255.
    args.noiseIntL[1] /= 255.

    print("\n### Training FFDNet-DWT ###")
    for p, v in zip(args.__dict__.keys(), args.__dict__.values()):
        print(f"\t{p}: {v}")
    print('\n')
    main(args)

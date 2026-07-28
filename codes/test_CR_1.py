import os
import numpy as np
import torch
import argparse

import matplotlib.pyplot as plt
from torchsummary import summary
from tqdm import tqdm
from dataloader import AlignedDataset, get_train_val_test_filelists
from net_CR_RDN import RDN_residual_CR
import torch.utils.data
import torch.nn.functional as F
from metrics import PSNR, SSIM, SAM, MAE
import imageio


def tiff2rgb(tif_data):
    # rgb_data = tif_data[:, [3, 2, 1], :, :]
    rgb_np = tif_data.cpu().detach().numpy()
    rgb_np = rgb_np[0, np.newaxis, :, :, :]
    rgb_np = (rgb_np - rgb_np.min()) / (rgb_np.max() - rgb_np.min())
    rgb_np = (rgb_np * 255).astype(np.uint8)
    rgb_np = rgb_np.transpose(0, 2, 3, 1)
    rgb_np = np.squeeze(rgb_np, axis=0)
    return rgb_np


def save_row_image(images, titles, save_path):
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    fig.subplots_adjust(wspace=0.02)
    axs = axs.ravel()

    for i in range(len(images)):
        axs[i].imshow(images[i])
        axs[i].axis('off')
        axs[i].set_title(titles[i])

    plt.savefig(save_path)
    plt.close(fig)


def print_networks(net):
    print('---------- Networks initialized -------------')
    total_params = 0
    trainable_params = 0

    for name, param in net.named_parameters():
        total_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()

    print('[Network] Total number of parameters: %.3f M' % (total_params / 1e6))
    print('[Network] Total number of trainable parameters: %.3f M' % (trainable_params / 1e6))
    print('-----------------------------------------------')

def test(CR_net, opts):
    _, _, test_filelist = get_train_val_test_filelists(opts.data_list_filepath)
    test_data = AlignedDataset(opts, test_filelist)

    test_dataloader = torch.utils.data.DataLoader(dataset=test_data, batch_size=opts.batch_sz, shuffle=False)

    iters = 0
    PSNR_4 = 0
    SSIM_4 = 0
    SAM_4 = 0
    MAE_4 = 0

    # 创建所有保存目录（新增cloudy目录）
    os.makedirs('saved_images/cloudy', exist_ok=True)  # 新增行
    os.makedirs('saved_images/masked_cloudy', exist_ok=True)
    os.makedirs('saved_images/sar', exist_ok=True)
    os.makedirs('saved_images/cloudfree', exist_ok=True)

    with torch.no_grad():
        for inputs in tqdm(test_dataloader, desc='Testing', leave=False, unit='batch'):
            cloudy_data = inputs['cloudy_data'].cuda()
            cloudfree_data = inputs['cloudfree_data'].cuda()
            SAR_data = inputs['SAR_data'].cuda()
            file_name = inputs['file_name'][0]

            # 保存原始cloudy图像（新增部分）
            cloudy_rgb = tiff2rgb(cloudy_data)
            cloudy_path = os.path.join('saved_images/cloudy', f'{file_name}_cloudy.png')
            imageio.imsave(cloudy_path, cloudy_rgb)

            # 原有保存其他图像的代码...
	    
            if opts.is_use_cloudmask:
                cloud_mask = inputs['cloud_mask'].cuda()
                cloud_mask = cloud_mask.unsqueeze(1)
                cloud_mask_np = cloud_mask.cpu().detach().numpy().squeeze()
                cloud_mask_rgb = np.stack([cloud_mask_np * 255] * 3, axis=-1).astype(np.uint8)
                masked_cloudy = np.where(cloud_mask_rgb > 0, cloud_mask_rgb, cloudy_rgb)
                masked_cloudy_path = os.path.join('saved_images/masked_cloudy', f'{file_name}_masked_cloudy.png')
                imageio.imsave(masked_cloudy_path, masked_cloudy)

            sar_rgb = tiff2rgb(SAR_data)
            sar_path = os.path.join('saved_images/sar', f'{file_name}_sar.png')
            imageio.imsave(sar_path, sar_rgb)

            cloudfree_rgb = tiff2rgb(cloudfree_data)
            cloudfree_path = os.path.join('saved_images/cloudfree', f'{file_name}_cloudfree.png')
            imageio.imsave(cloudfree_path, cloudfree_rgb)


            pred_cloudfree_data = CR_net(cloudy_data, SAR_data)

            psnr_4 = PSNR(pred_cloudfree_data, cloudfree_data)
            ssim_4 = SSIM(pred_cloudfree_data, cloudfree_data)
            pixel_errors = MAE(pred_cloudfree_data, cloudfree_data, False)
            mae_4 = pixel_errors.mean()
            angles = SAM(pred_cloudfree_data, cloudfree_data, False)
            sam_4 = angles.mean()
            PSNR_4 += psnr_4
            SSIM_4 += ssim_4
            SAM_4 += sam_4
            MAE_4 += mae_4

            iters += 1

    print('Testing done. ')
    print('Total Test items:', iters)
    print('Average MAE:', format(MAE_4 / iters, '.4f'))
    print('Average SAM:', format(SAM_4 / iters, '.4f'))
    print('Average PSNR:', format(PSNR_4 / iters, '.4f'))
    print('Average SSIM:', format(SSIM_4 / iters, '.4f'))


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--batch_sz', type=int, default=1, help='batch size used for testing')
    parser.add_argument('--gpu_ids', type=str, default='0')

    parser.add_argument('--load_size', type=int, default=256)
    parser.add_argument('--crop_size', type=int, default=128)
    parser.add_argument('--input_data_folder', type=str, default='./data/SEN12MS-CR')
    parser.add_argument('--data_list_filepath', type=str,
                        default='./splits/test.csv')
    parser.add_argument('--model_path', type=str, default='./checkpoints/net_CR.pth')

    parser.add_argument('--is_test', type=bool, default=True)
    parser.add_argument('--isTrain', type=bool, default=False)
    parser.add_argument('--is_use_cloudmask', type=bool, default=True)
    parser.add_argument('--cloud_threshold', type=float, default=0.2)  # only useful when is_use_cloudmask=True

    opts = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = opts.gpu_ids
    with torch.no_grad():
        CR_net = RDN_residual_CR(opts).cuda()
        checkpoint = torch.load(opts.model_path)
        CR_net.load_state_dict(checkpoint['network'], strict=False)

        CR_net.eval()
        for _, param in CR_net.named_parameters():
            param.requires_grad = False
        print_networks(CR_net)
        test(CR_net, opts)



if __name__ == "__main__":
    main()

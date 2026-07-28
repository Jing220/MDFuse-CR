import random
import rasterio
import csv
from torch.utils.data import Dataset
from feature_detectors import get_cloud_cloudshadow_mask
from DITN_Real import *


class AlignedDataset(Dataset):

    def __init__(self, opts, filelist):
        """Initialize this dataset class.

        Parameters:
            opt (Option class) -- stores all the experiment flags; needs to be a subclass of BaseOptions
        """
        self.opts = opts

        self.filelist = filelist
        self.n_images = len(self.filelist)

        self.clip_min = [[-25.0, -32.5], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]
        self.clip_max = [[0, 0],
                         [10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000],
                         [10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000]]

        self.max_val = 1
        self.scale = 10000

    def __getitem__(self, index):

        fileID = self.filelist[index]
        if self.opts.isTrain and not self.opts.is_test:
            s1_path = os.path.join(self.opts.input_data_folder, fileID[1], fileID[4])
            s2_cloudfree_path = os.path.join(self.opts.input_data_folder, fileID[2], fileID[5])
            s2_cloudy_path = os.path.join(self.opts.input_data_folder, fileID[3], fileID[6])
        if self.opts.is_test and not self.opts.isTrain:
            s1_path = os.path.join(self.opts.input_data_folder, fileID[1], fileID[4])
            s2_cloudfree_path = os.path.join(self.opts.input_data_folder, fileID[2], fileID[5])
            s2_cloudy_path = os.path.join(self.opts.input_data_folder, fileID[3], fileID[6])
        s1_data = self.get_sar_image(s1_path).astype('float32')
        s2_cloudfree_data = self.get_opt_image(s2_cloudfree_path).astype('float32')
        s2_cloudfree_data = s2_cloudfree_data[[3, 2, 1], :, :]
        s2_cloudy_data = self.get_opt_image(s2_cloudy_path).astype('float32')
        if self.opts.is_use_cloudmask:
            cloud_mask = get_cloud_cloudshadow_mask(s2_cloudy_data, self.opts.cloud_threshold)
            cloud_mask[cloud_mask != 0] = 1
        s2_cloudy_data = s2_cloudy_data[[3, 2, 1], :, :]
        '''
        for SAR, clip param: [-25.0, -32.5], [0, 0]
                 minus the lower boundary to be converted to positive
                 normalized by clip_max - clip_min, and increase by max_val
        for optical, clip param: 0, 10000
                     normalized by scale
        '''
        s1_data = self.get_normalized_data(s1_data, data_type=1)
        s2_cloudfree_data = self.get_normalized_data(s2_cloudfree_data, data_type=2)
        s2_cloudy_data = self.get_normalized_data(s2_cloudy_data, data_type=3)
        # s2_cloudy_data = SR(s2_cloudy_data)

        if self.opts.load_size - self.opts.crop_size > 0:
            if not self.opts.is_test:
                y = random.randint(0, np.maximum(0, self.opts.load_size - self.opts.crop_size))
                x = random.randint(0, np.maximum(0, self.opts.load_size - self.opts.crop_size))
            else:
                # y = np.maximum(0, self.opts.load_size - self.opts.crop_size) // 2
                # x = np.maximum(0, self.opts.load_size - self.opts.crop_size) // 2
                y = random.randint(0, np.maximum(0, self.opts.load_size - self.opts.crop_size))
                x = random.randint(0, np.maximum(0, self.opts.load_size - self.opts.crop_size))
            s1_data = s1_data[..., y:y + self.opts.crop_size, x:x + self.opts.crop_size]
            s2_cloudfree_data = s2_cloudfree_data[..., y:y + self.opts.crop_size, x:x + self.opts.crop_size]
            s2_cloudy_data = s2_cloudy_data[..., y:y + self.opts.crop_size, x:x + self.opts.crop_size]
            if self.opts.is_use_cloudmask:
                cloud_mask = cloud_mask[y:y + self.opts.crop_size, x:x + self.opts.crop_size]

            # s2_cloudfree_data = SR(s2_cloudfree_data)

            s1_data = torch.from_numpy(s1_data)
            s2_cloudfree_data = torch.from_numpy(s2_cloudfree_data)
            s2_cloudy_data = torch.from_numpy(s2_cloudy_data)
            if self.opts.is_use_cloudmask:
                cloud_mask = torch.from_numpy(cloud_mask)
                cloud_mask = cloud_mask.float()

        results = {'cloudy_data': s2_cloudy_data,
                   'cloudfree_data': s2_cloudfree_data,
                   'SAR_data': s1_data,
                   'file_name': fileID[4]}
        if self.opts.is_use_cloudmask:
            results['cloud_mask'] = cloud_mask

        return results

    def __len__(self):
        """Return the total number of images in the dataset."""
        return self.n_images

    def get_opt_image(self, path):

        src = rasterio.open(path, 'r', driver='GTiff')
        image = src.read()
        src.close()
        image[np.isnan(image)] = np.nanmean(image)  # fill holes and artifacts

        return image

    def get_sar_image(self, path):

        src = rasterio.open(path, 'r', driver='GTiff')
        image = src.read()
        src.close()
        image[np.isnan(image)] = np.nanmean(image)  # fill holes and artifacts

        return image

    def get_normalized_data(self, data_image, data_type):
        # SAR
        if data_type == 1:
            for channel in range(len(data_image)):
                data_image[channel] = np.clip(data_image[channel], self.clip_min[data_type - 1][channel],
                                              self.clip_max[data_type - 1][channel])
                data_image[channel] -= self.clip_min[data_type - 1][channel]
                data_image[channel] = self.max_val * (data_image[channel] / (
                        self.clip_max[data_type - 1][channel] - self.clip_min[data_type - 1][channel]))
        # OPT
        elif data_type == 2 or data_type == 3:
            for channel in range(len(data_image)):
                data_image[channel] = np.clip(data_image[channel], self.clip_min[data_type - 1][channel],
                                              self.clip_max[data_type - 1][channel])
            data_image /= self.scale

        return data_image


'''
read data.csv
'''
def get_train_val_test_filelists(listpath):
    csv_file = open(listpath, "r")
    list_reader = csv.reader(csv_file)

    train_filelist = []
    val_filelist = []
    test_filelist = []
    for f in list_reader:
        line_entries = f
        if line_entries[0] == '1':
            train_filelist.append(line_entries)
        elif line_entries[0] == '2':
            val_filelist.append(line_entries)
        elif line_entries[0] == '3':
            test_filelist.append(line_entries)

    csv_file.close()

    return train_filelist, val_filelist, test_filelist


def SR(cloudy):
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='DITN_Real')
    parser.add_argument('--scale', type=int, default=4, help='scale factor: 1, 2, 4')
    parser.add_argument('--model_path', type=str, default='./pre_train/DITN_Real_GAN_x4.pth')
    parser.add_argument('--indir', default='./inputs')
    parser.add_argument('--outdir', default='./outputs')

    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DITN_Real(upscale=args.scale)
    pretrained_model = torch.load(args.model_path, map_location='cpu')
    if 'params' in pretrained_model.keys():
        model.load_state_dict(pretrained_model['params'], strict=True)
    else:
        model.load_state_dict(pretrained_model, strict=True)

    model.eval()
    model = model.to(device)
    img_lq = cloudy
    img_lq = torch.from_numpy(img_lq).float().unsqueeze(0).to(device)  # CHW-RGB to NCHW-RGB

    # inference
    with torch.no_grad():
        output = model(img_lq)
        # save image
        output = output.data.squeeze().float().cpu().clamp_(0, 1).numpy()
        if output.ndim == 3:
            output = np.transpose(output, (1, 2, 0))  # CHW-RGB to HWC-RGB
        output = (output * 255.0).round().astype(np.uint8)  # float32 to uint8
        output = np.array(Image.fromarray(output).resize((256, 256)))
        output = (np.transpose(output, (2, 0, 1)).astype(np.float32)) / 255.
        return output



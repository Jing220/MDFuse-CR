from dataloader import *
from model_CR_net import *
from generic_train_test import *
import torch.utils.data

##===================================================##
##********** Configure training settings ************##
##===================================================##
parser = argparse.ArgumentParser()
parser.add_argument('--batch_sz', type=int, default=2, help='batch size used for training')

## folder_dir
#python -m visdom.server
parser.add_argument('--input_data_folder', type=str, default='./data/SEN12MS-CR')
parser.add_argument('--data_list_filepath', type=str,
                    default='./splits/trainval.csv')
parser.add_argument('--save_model_dir', type=str, default='./checkpoints',
                    help='directory used to store trained networks')
parser.add_argument('--checkpoints_dir', type=str, default='./checkpoints',
                    help='models are saved here')

parser.add_argument('--load_size', type=int, default=256)
parser.add_argument('--crop_size', type=int, default=128)
parser.add_argument('--is_use_cloudmask', type=bool, default=True)
parser.add_argument('--cloud_threshold', type=float, default=0.2)  # only useful when is_use_cloudmask=True
parser.add_argument('--optimizer', type=str, default='Adam', help='Adam')
parser.add_argument('--lr', type=float, default=3.90625e-7, help='learning rate of optimizer')
parser.add_argument('--lr_step', type=int, default=5, help='lr decay rate')
parser.add_argument('--lr_start_epoch_decay', type=int, default=5, help='epoch to start lr decay')
parser.add_argument('--epochs', type=int, default=50)
parser.add_argument('--begin_epoch', type=int, default=0)
parser.add_argument('--save_freq', type=int, default=1)
parser.add_argument('--log_freq', type=int, default=300)

parser.add_argument('--is_test', type=bool, default=False)
parser.add_argument('--isTrain', type=bool, default=True)
parser.add_argument('--gpu_ids', type=str, default='0')

# visdom and HTML visualization parameters
parser.add_argument('--display_freq', type=int, default=400, help='frequency of showing training results on screen')
parser.add_argument('--display_ncols', type=int, default=3,
                    help='if positive, display all images in a single visdom web panel with certain number of images per row.')
parser.add_argument('--display_id', type=int, default=1, help='window id of the web display')
parser.add_argument('--display_server', type=str, default="http://localhost", help='visdom server of the web display')
parser.add_argument('--display_env', type=str, default='main',
                    help='visdom display environment name (default is "main")')
parser.add_argument('--display_port', type=int, default=8097, help='visdom port of the web display')
parser.add_argument('--update_html_freq', type=int, default=100, help='frequency of saving training results to html')
parser.add_argument('--print_freq', type=int, default=100, help='frequency of showing training results on console')
parser.add_argument('--no_html', action='store_true',
                    help='do not save intermediate training results to [opt.checkpoints_dir]/[opt.name]/web/')
parser.add_argument('--display_winsize', type=int, default=128, help='display window size for both visdom and HTML')

# wandb parameters
parser.add_argument('--use_wandb', action='store_true', help='if specified, then init wandb logging')
parser.add_argument('--wandb_project_name', type=str, default='My_CR', help='specify wandb project name')
parser.add_argument('--name', type=str, default='Cloud_Removal',
                    help='name of the experiment. It decides where to store samples and models')

opts = parser.parse_args()
print_options(opts)

##===================================================##
##****************** choose gpu *********************##
##===================================================##
os.environ["CUDA_VISIBLE_DEVICES"] = opts.gpu_ids

##===================================================##
##*************** Create dataloader *****************##
##===================================================##
seed_torch()

train_filelist, _, _ = get_train_val_test_filelists(opts.data_list_filepath)

train_data = AlignedDataset(opts, train_filelist)

train_dataloader = torch.utils.data.DataLoader(dataset=train_data, batch_size=opts.batch_sz, shuffle=True)

##===================================================##
##****************** Create model *******************##
##===================================================##
model = ModelCRNet(opts)


##===================================================##
##**************** Train the network ****************##
##===================================================##
class Train(Generic_train_test):
    def decode_input(self, data):
        return data


Train(model, opts, train_dataloader).train()

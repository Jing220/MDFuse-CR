import torch
import torch.nn as nn
import torch.nn.functional as F
from model_base import *
from net_CR_RDN import *
from metrics import *
from torch.optim import lr_scheduler


def cloud_shadow_adaptive_loss(pred, cloudfree, cloudy, cloud_mask):
    """
    Cloud-Shadow Adaptive Loss (L_AFR) from the manuscript Eq.(13):

    L_AFR = (M * |O_pre - T|) / N_M  +  (I-M) * |O_pre - I_opt|) / N_{I-M}

    where:
    - O_pre (pred): predicted cloud-free image
    - T (cloudfree): ground-truth cloud-free image
    - I_opt (cloudy): input cloudy image
    - M: cloud-shadow mask (1 for cloud/shadow, 0 for cloud-free)
    - I: identity matrix
    - N_M: number of 1s in M
    - N_{I-M}: number of 0s in M
    """
    # Ensure mask has correct shape: [B, 1, H, W]
    if cloud_mask.dim() == 3:
        cloud_mask = cloud_mask.unsqueeze(1)

    # Expand mask to match channel dimension
    M = cloud_mask.float()  # [B, 1, H, W], 1=cloud/shadow, 0=cloud-free
    I_minus_M = 1.0 - M     # inverse mask

    # Element-wise L1 norm (absolute difference)
    diff_pred_cloudfree = torch.abs(pred - cloudfree)  # |O_pre - T|
    diff_pred_cloudy = torch.abs(pred - cloudy)          # |O_pre - I_opt|

    # Cloud-shadow region loss: M * |O_pre - T|
    cloud_region_loss = M * diff_pred_cloudfree
    N_M = M.sum() + 1e-8  # avoid division by zero
    loss_cloud = cloud_region_loss.sum() / N_M

    # Cloud-free region loss: (I-M) * |O_pre - I_opt|
    free_region_loss = I_minus_M * diff_pred_cloudy
    N_I_minus_M = I_minus_M.sum() + 1e-8  # avoid division by zero
    loss_free = free_region_loss.sum() / N_I_minus_M

    # L_AFR
    L_AFR = loss_cloud + loss_free

    return L_AFR


class ModelCRNet(ModelBase):
    def __init__(self, opts):
        super(ModelCRNet, self).__init__()
        self.opts = opts

        # create network
        self.net_G = RDN_residual_CR(self.opts).cuda()

        self.print_networks(self.net_G)

        # Parallel training
        if len(self.opts.gpu_ids) > 1:
            print("Parallel training!")
            self.net_G = nn.DataParallel(self.net_G)

        # initialize optimizers
        if self.opts.optimizer == 'Adam':
            self.optimizer_G = torch.optim.Adam(self.net_G.parameters(), lr=opts.lr)
            self.lr_scheduler = lr_scheduler.StepLR(self.optimizer_G, step_size=self.opts.lr_step, gamma=0.5)

        # Base L1 loss
        self.loss_fn = nn.L1Loss()

    def set_input(self, _input):
        inputs = _input
        self.cloudy_data = inputs['cloudy_data'].cuda()
        self.cloudfree_data = inputs['cloudfree_data'].cuda()
        self.SAR_data = inputs['SAR_data'].cuda()
        if self.opts.is_use_cloudmask:
            self.cloudmask = inputs['cloud_mask'].cuda()
            self.cloudmask = self.cloudmask.unsqueeze(1)

    def forward(self):
        pred_CloudFree_data = self.net_G(self.cloudy_data, self.SAR_data)
        return pred_CloudFree_data

    def optimize_parameters(self):
        self.pred_Cloudfree_data = self.forward()

        # L1: base reconstruction loss
        self.loss_G = self.loss_fn(self.pred_Cloudfree_data, self.cloudfree_data)

        # L_AFR: cloud-shadow adaptive loss (Eq.13 from manuscript)
        if self.opts.is_use_cloudmask:
            L_AFR = cloud_shadow_adaptive_loss(
                pred=self.pred_Cloudfree_data,
                cloudfree=self.cloudfree_data,
                cloudy=self.cloudy_data,
                cloud_mask=self.cloudmask
            )
            # Total loss: L = L_1 + L_AFR
            self.loss_G = self.loss_G + L_AFR

        self.optimizer_G.zero_grad()
        self.loss_G.backward()
        self.optimizer_G.step()

        return self.loss_G.item(), self.pred_Cloudfree_data

    def get_current_scalars(self):
        losses = PSNR(self.pred_Cloudfree_data.data, self.cloudfree_data)
        return losses

    def save_checkpoint(self, epoch):
        self.save_network(self.net_G, self.optimizer_G, epoch, self.lr_scheduler, self.opts.save_model_dir)

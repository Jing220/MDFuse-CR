
from models_mamba import \
    vim_tiny_patch8_224_bimambav2_final_pool_mean_abs_pos_embed_rope_also_residual as Vim

import torch
import torch.nn as nn
import math
import torch.nn.functional as F

def pixel_reshuffle(input, upscale_factor):
    r"""Rearranges elements in a tensor of shape ``[*, C, H, W]`` to a
    tensor of shape ``[C*r^2, H/r, W/r]``.

    See :class:`~torch.nn.PixelShuffle` for details.

    Args:
        input (Variable): Input
        upscale_factor (int): factor to increase spatial resolution by

    Examples:
        >>> input = autograd.Variable(torch.Tensor(1, 3, 12, 12))
        >>> output = pixel_reshuffle(input,2)
        >>> print(output.size())
        torch.Size([1, 12, 6, 6])
    """
    batch_size, channels, in_height, in_width = input.size()

    # // division is to keep data type unchanged. In this way, the out_height is still int type
    out_height = in_height // upscale_factor
    out_width = in_width // upscale_factor
    input_view = input.contiguous().view(batch_size, channels, out_height, upscale_factor, out_width, upscale_factor)
    channels = channels * upscale_factor * upscale_factor

    shuffle_out = input_view.permute(0, 1, 3, 5, 2, 4).contiguous()
    return shuffle_out.view(batch_size, channels, out_height, out_width)

class InvertedResidualBlock(nn.Module):
    def __init__(self, inp, oup, expand_ratio):
        super(InvertedResidualBlock, self).__init__()
        hidden_dim = int(inp * expand_ratio)
        self.bottleneckBlock = nn.Sequential(
            # pw
            nn.Conv2d(inp, hidden_dim, 1, bias=False),
            # nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # dw
            nn.ReflectionPad2d(1),
            nn.Conv2d(hidden_dim, hidden_dim, 3, groups=hidden_dim, bias=False),
            # nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # pw-linear
            nn.Conv2d(hidden_dim, oup, 1, bias=False),
            # nn.BatchNorm2d(oup),
        )

    def forward(self, x):
        return self.bottleneckBlock(x)
class DetailNode(nn.Module):
    def __init__(self):
        super(DetailNode, self).__init__()
        # Scale is Ax + b, i.e. affine transformation
        self.theta_phi = InvertedResidualBlock(inp=48, oup=48, expand_ratio=2)
        self.theta_rho = InvertedResidualBlock(inp=48, oup=48, expand_ratio=2)
        self.theta_eta = InvertedResidualBlock(inp=48, oup=48, expand_ratio=2)
        self.shffleconv = nn.Conv2d(96, 96, kernel_size=1,
                                    stride=1, padding=0, bias=True)

    def separateFeature(self, x):
        z1, z2 = x[:, :x.shape[1] // 2], x[:, x.shape[1] // 2:x.shape[1]]
        return z1, z2

    def forward(self, z1, z2):
        z1, z2 = self.separateFeature(
            self.shffleconv(torch.cat((z1, z2), dim=1)))
        z2 = z2 + self.theta_phi(z1)
        z1 = z1 * torch.exp(self.theta_rho(z2)) + self.theta_eta(z2)
        return z1, z2

class DetailFeatureExtraction(nn.Module):
    def __init__(self, num_layers=3):
        super(DetailFeatureExtraction, self).__init__()
        INNmodules = [DetailNode() for _ in range(num_layers)]
        self.net = nn.Sequential(*INNmodules)

    def forward(self, x):
        z1, z2 = x[:, :x.shape[1] // 2], x[:, x.shape[1] // 2:x.shape[1]]
        for layer in self.net:
            z1, z2 = layer(z1, z2)
        return torch.cat((z1, z2), dim=1)
class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=13, embed_dim=96, bias=False):
        super(OverlapPatchEmbed, self).__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3,
                              stride=1, padding=1, bias=bias)
    def forward(self, x):
        x = self.proj(x)
        return x

class Restormer_Encoder(nn.Module):
    def __init__(self, inp_channels=13, dim=96):
        super(Restormer_Encoder, self).__init__()
        self.patch_embed = OverlapPatchEmbed(in_c=inp_channels, embed_dim=dim)

    def forward(self, inp_img):
        out_enc_level1 = self.patch_embed(inp_img)
        return out_enc_level1

class Restormer_Decoder(nn.Module):
    def __init__(self,
                 out_channels=96,
                 dim=96,
                 bias=False,
                 D=2
                 ):
        super(Restormer_Decoder, self).__init__()
        self.reduce_channel = nn.Conv2d(int(dim * D), int(dim), kernel_size=1, bias=False)
        self.output = nn.Sequential(
            nn.Conv2d(int(dim), int(dim) // 2, kernel_size=3,
                      stride=1, padding=1, bias=bias),
            nn.LeakyReLU(),
            nn.Conv2d(int(dim) // 2, out_channels, kernel_size=3,
                      stride=1, padding=1, bias=bias), )

    def forward(self, base_feature, detail_feature):
        out_enc_level0 = torch.cat((base_feature, detail_feature), dim=1)
        out_enc_level1 = self.reduce_channel(out_enc_level0)
        out_enc_level0 = self.output(out_enc_level1)
        return out_enc_level0, out_enc_level1


class RDN_residual_CR(nn.Module):
    def __init__(self, opts):
        super(RDN_residual_CR, self).__init__()
        self.G0 = 96
        kSize = 3
        self.opts = opts
        self.D = 1
        self.C = 5
        self.G = 48
        dim = 96
        self.R_Encoder = Restormer_Encoder(inp_channels=3 * 4)
        if self.opts.is_use_cloudmask:
            self.R_Encoder_SAR = Restormer_Encoder(inp_channels=2 * 4)
        if not self.opts.is_use_cloudmask:
            self.R_Encoder_SAR = Restormer_Encoder(inp_channels=2 * 4)
        self.R_Decoder = Restormer_Decoder(out_channels=96)
        self.R_Decoder_SAR = Restormer_Decoder(out_channels=96)
        self.IR = Restormer_Decoder(dim=self.G0, D=2)
        self.reduce_channel = nn.Conv2d(int(dim * 2), int(dim), kernel_size=1, bias=True)
        self.RDBs = nn.ModuleList()
        for i in range(self.D):
            self.RDBs.append(
                Vim().cuda()
            )

        self.Detail_features = nn.ModuleList([DetailFeatureExtraction() for _ in range(self.D)])
        self.Detail_features_SAR = nn.ModuleList([DetailFeatureExtraction() for _ in range(self.D)])
        # fusion
        channels = self.G0
        self.sar_fuse_1x1conv = nn.ModuleList()  # gate for sar, aggregation
        for i in range(self.D):
            self.sar_fuse_1x1conv.append(nn.Conv2d(channels, channels, kernel_size=1))

        self.opt_distribute_1x1conv = nn.ModuleList()  # gate for opt, distribution
        for i in range(self.D):
            self.opt_distribute_1x1conv.append(nn.Conv2d(channels, channels, kernel_size=1))

        # Global Feature Fusion
        self.GFF = nn.Sequential(*[
            nn.Conv2d(self.D * self.G0, self.G0, 1, padding=0, stride=1),
            nn.Conv2d(self.G0, self.G0, kSize, padding=(kSize - 1) // 2, stride=1)
        ])
        self.GFF_opt = nn.Sequential(*[
            nn.Conv2d(self.D * self.G0, self.G0, 1, padding=0, stride=1),
            nn.Conv2d(self.G0, self.G0, kSize, padding=(kSize - 1) // 2, stride=1)
        ])
        self.GFF_SAR = nn.Sequential(*[
            nn.Conv2d(self.D * self.G0, self.G0, 1, padding=0, stride=1),
            nn.Conv2d(self.G0, self.G0, kSize, padding=(kSize - 1) // 2, stride=1)
        ])

        # Up-sampling net
        self.UPNet = nn.Sequential(*[
            nn.Conv2d(self.G0, 256, kSize, padding=(kSize - 1) // 2, stride=1),
            nn.PixelShuffle(2),
            nn.Conv2d(64, 3, kSize, padding=(kSize - 1) // 2, stride=1)
        ])  # 无云图像重构
    def fuse(self, OPT, SAR, i):
        OPT_m = OPT
        SAR_m = SAR
        sar_s = self.sar_fuse_1x1conv[i](SAR_m - OPT_m)
        sar_fuse_gate = torch.sigmoid(sar_s)  # compute the gate
        new_OPT = OPT + (SAR_m - OPT_m) * sar_fuse_gate  # update the optical
        new_OPT_m = new_OPT
        opt_s = self.opt_distribute_1x1conv[i](new_OPT_m - SAR_m)
        opt_distribute_gate = torch.sigmoid(opt_s)  # compute the gate
        new_SAR = SAR + (new_OPT_m - SAR_m) * opt_distribute_gate  # update the SAR
        return new_OPT, new_SAR

    def forward(self, cloudy_data, SAR):
        B_shuffle = pixel_reshuffle(cloudy_data, 4)
        f__1 = self.R_Encoder(B_shuffle)
        x = f__1
        B_shuffle_SAR = pixel_reshuffle(SAR, 4)
        f__1__SAR = self.R_Encoder_SAR(B_shuffle_SAR)
        x_SAR = f__1__SAR
        RDBs_out = []
        RDBs_out_SAR = []
        for i in range(self.D):
            x1, x_SAR1 = self.RDBs[i](x=x, x_sar=x_SAR)
            x2 = self.Detail_features[i](x)
            x_SAR2 = self.Detail_features_SAR[i](x_SAR)
            x, _ = self.R_Decoder(x1, x2)
            x_SAR, _ = self.R_Decoder_SAR(x_SAR1, x_SAR2)
            x, x_SAR = self.fuse(x, x_SAR, i)
            RDBs_out.append(x)
            RDBs_out_SAR.append(x_SAR)

        _, x = self.IR(self.GFF_opt(torch.cat(RDBs_out, 1)), self.GFF_SAR(torch.cat(RDBs_out_SAR, 1)))
        x += f__1

        pred_CloudFree_data = self.UPNet(x) + cloudy_data
        return pred_CloudFree_data




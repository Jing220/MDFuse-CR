import os
import time
from metrics import *
from util.visualizer import Visualizer
from collections import OrderedDict


def tiff2rgb(tif_data):
    # rgb_data = tif_data[:, [3, 2, 1], :, :]
    rgb_np = tif_data.cpu().detach().numpy()
    rgb_np = rgb_np[0, np.newaxis, :, :, :]
    rgb_np = (rgb_np - rgb_np.min()) / (rgb_np.max() - rgb_np.min())
    rgb_np = (rgb_np * 255).astype(np.uint8)
    rgb_np = rgb_np.transpose(0, 2, 3, 1)
    rgb_np = np.squeeze(rgb_np, axis=0)
    return rgb_np


class Generic_train_test():
    def __init__(self, model, opts, dataloader):
        self.model = model
        self.opts = opts
        self.dataloader = dataloader

    def decode_input(self, data):
        raise NotImplementedError()

    def train(self):
        total_steps = 0
        print('#training images ', len(self.dataloader) * self.opts.batch_sz)
        log_loss = 0
        psnr = 0
        visualizer = Visualizer(self.opts)
        start_time = time.time()
        for epoch in range(self.opts.begin_epoch, self.opts.epochs):
            print(f'epoch: {epoch}')
            visualizer.reset()
            for _, data in enumerate(self.dataloader):

                total_steps += self.opts.batch_sz
                _input = self.decode_input(data)

                self.model.set_input(_input)
                cloudy_data = _input['cloudy_data']
                cloudfree_data = _input['cloudfree_data']
                batch_loss, pre_data = self.model.optimize_parameters()
                log_loss = log_loss + batch_loss
                psnr += self.model.get_current_scalars()

                # =========== visualize results ============#
                if total_steps % self.opts.log_freq == 0:
                    # info = self.model.get_current_scalars()

                    save_result = total_steps % self.opts.update_html_freq == 0
                    pre = tiff2rgb(pre_data)

                    cloudy_rgb = tiff2rgb(cloudy_data)
                    cloudfree = tiff2rgb(cloudfree_data)

                    visual_ret = OrderedDict([
                        ('cloudy_image', cloudy_rgb),
                        ('pre_image', pre),
                        ('real_image', cloudfree)
                    ])
                    visualizer.display_current_results(visual_ret, epoch, total_steps, save_result)
                    total_time = time.time() - start_time
                    visualizer.print_current_losses(epoch, total_steps,
                                                    log_loss * self.opts.batch_sz / self.opts.log_freq, total_time,
                                                    psnr * self.opts.batch_sz / self.opts.log_freq)
                    self.model.save_checkpoint(epoch)
                    print('epoch:', epoch, 'steps:', total_steps,
                          'loss:{:.4f} '.format(log_loss * self.opts.batch_sz / self.opts.log_freq),
                          'Eval_PSNR:{:.4f} '.format(psnr * self.opts.batch_sz / self.opts.log_freq),
                          'Time Taken: {:.1f} sec'.format(total_time))
                    start_time = time.time()
                    log_loss = 0
                    psnr = 0

            if epoch % self.opts.save_freq == 0:
                self.model.save_checkpoint(epoch)

            if epoch > self.opts.lr_start_epoch_decay - self.opts.lr_step:
                self.model.update_lr()

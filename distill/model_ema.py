import logging
from collections import OrderedDict
from copy import deepcopy
import torch
import torch.nn as nn
_logger = logging.getLogger(__name__)

class ModelEma:

    def __init__(self, model, decay=0.9999, device='', resume=''):
        self.ema = deepcopy(model)
        self.ema.eval()
        self.decay = decay
        self.device = device
        if device:
            self.ema.to(device=device)
        self.ema_has_module = hasattr(self.ema, 'module')
        if resume:
            self._load_checkpoint(resume)
        for p in self.ema.parameters():
            p.requires_grad_(False)

    def _load_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        assert isinstance(checkpoint, dict)
        if 'state_dict_ema' in checkpoint:
            new_state_dict = OrderedDict()
            for k, v in checkpoint['state_dict_ema'].items():
                if self.ema_has_module:
                    name = 'module.' + k if not k.startswith('module') else k
                else:
                    name = k
                new_state_dict[name] = v
            self.ema.load_state_dict(new_state_dict)
            _logger.info('Loaded state_dict_ema')
        else:
            _logger.warning('Failed to find state_dict_ema, starting from loaded model weights')

    def update(self, model):
        needs_module = hasattr(model, 'module') and (not self.ema_has_module)
        with torch.no_grad():
            msd = model.state_dict()
            for k, ema_v in self.ema.state_dict().items():
                if needs_module:
                    k = 'module.' + k
                model_v = msd[k].detach()
                if self.device:
                    model_v = model_v.to(device=self.device)
                ema_v.copy_(ema_v * self.decay + (1.0 - self.decay) * model_v)

class ModelEmaV2(nn.Module):

    def __init__(self, params, decay=0.9999, device=None, updating_list=None):
        super(ModelEmaV2, self).__init__()
        self.module = deepcopy(params)
        self.decay = decay
        self.updating_list = updating_list
        self.device = device
        if self.device is not None:
            self.module.to(device=device)

    def _update(self, params, update_fn):
        with torch.no_grad():
            count = 0
            for ema_v, params_v in zip(self.module, params):
                if self.updating_list is not None and ema_v.dim() > 1:
                    count += 1
                    if not count in self.updating_list:
                        decay = 0
                    else:
                        decay = self.decay
                if self.device is not None:
                    params_v = params_v.to(device=self.device)
                ema_v.copy_(update_fn(ema_v, params_v))

    def update(self, params):
        self._update(params, update_fn=lambda e, m: self.decay * e + (1.0 - self.decay) * m)

    def set(self, params):
        self._update(params, update_fn=lambda e, m: m)

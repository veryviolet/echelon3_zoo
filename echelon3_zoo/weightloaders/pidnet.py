import torch

class PIDNetWeightsLoader:

    def load(self, net, weights, device):
        pretrained_dict = torch.load(weights, map_location=device)
        if 'state_dict' in pretrained_dict:
            pretrained_dict = pretrained_dict['state_dict']
        model_dict = net.state_dict()
        pretrained_dict = {k[6:]: v for k, v in pretrained_dict.items() if (k[6:] in model_dict and v.shape == model_dict[k[6:]].shape)}
        model_dict.update(pretrained_dict)
        net.load_state_dict(model_dict, strict=False)

import torch
import torch.nn as nn


class LinearClassifier(nn.Module):
    """Linear layer to train on top of frozen features"""

    def __init__(self, dim, num_labels=1000):
        super(LinearClassifier, self).__init__()
        self.num_labels = num_labels
        self.linear = nn.Linear(dim, num_labels)
        self.linear.weight.data.normal_(mean=0.0, std=0.01)
        self.linear.bias.data.zero_()

    def forward(self, x):
        # flatten
        x = x.view(x.size(0), -1)

        # linear layer
        return self.linear(x)


def load_pretrained_linear_weights(linear_classifier, model_name, patch_size):
    url = None
    if model_name == "vit_small" and patch_size == 16:
        url = "dino_deitsmall16_pretrain/dino_deitsmall16_linearweights.pth"
    elif model_name == "vit_small" and patch_size == 8:
        url = "dino_deitsmall8_pretrain/dino_deitsmall8_linearweights.pth"
    elif model_name == "xcit_small" and patch_size == 16:
        url = "dino_xcit_small_12_p16_pretrain/dino_xcit_small_12_p16_linearweights.pth"
    elif model_name == "xcit_small" and patch_size == 8:
        url = "dino_xcit_small_12_p8_pretrain/dino_xcit_small_12_p8_linearweights.pth"
    elif model_name == "xcit_medium" and patch_size == 16:
        url = "dino_xcit_medium_24_p16_pretrain/dino_xcit_medium_24_p16_linearweights.pth"
    elif model_name == "xcit_medium" and patch_size == 8:
        url = "dino_xcit_medium_24_p8_pretrain/dino_xcit_medium_24_p8_linearweights.pth"
    elif model_name == "vit_base" and patch_size == 16:
        url = "dino_vitbase16_pretrain/dino_vitbase16_linearweights.pth"
    elif model_name == "vit_base" and patch_size == 8:
        url = "dino_vitbase8_pretrain/dino_vitbase8_linearweights.pth"
    elif model_name == "resnet50":
        url = "dino_resnet50_pretrain/dino_resnet50_linearweights.pth"
    if url is not None:
        print("We load the reference pretrained linear weights.")
        state_dict = torch.hub.load_state_dict_from_url(url="https://dl.fbaipublicfiles.com/dino/" + url)["state_dict"]
        new_state_dict = {}

        state_dict = dict(state_dict)

        for k in state_dict.keys():
            new_state_dict[k.replace('module.', '')] = state_dict[k]

        linear_classifier.load_state_dict(new_state_dict, strict=True)
    else:
        print("We use random linear weights.")

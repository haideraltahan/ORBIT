#!/usr/bin/env python3
import os
import timm
import torch

from .dino.modules import LinearClassifier, load_pretrained_linear_weights
from ..registry import register_model
from ..wrappers.pytorch import (
    PytorchModel,
    PyContrastPytorchModel,
    ClipPytorchModel,
    ViTPytorchModel,
    EfficientNetPytorchModel,
    SwagPytorchModel,
    SwinPytorchModel,
    DinoPytorchModel,
    BiTMPytorchModel,
    DiffuserPytorchModel,
)

_PYTORCH_IMAGE_MODELS = "rwightman/pytorch-image-models"

_EFFICIENTNET_MODELS = "rwightman/gen-efficientnet-pytorch"


def model_pytorch(model_name, *args):
    import torchvision.models as zoomodels

    model = zoomodels.__dict__[model_name](pretrained=True)
    return PytorchModel(model, model_name, *args)


@register_model("pytorch")
def resnet50_trained_on_SIN(model_name, *args):
    from .shapenet import texture_shape_models as tsm

    model = tsm.load_model(model_name)
    return PytorchModel(model, model_name, use_data_parallel=False, *args)


@register_model("pytorch")
def resnet50_trained_on_SIN_and_IN(model_name, *args):
    from .shapenet import texture_shape_models as tsm

    model = tsm.load_model(model_name)
    return PytorchModel(model, model_name, use_data_parallel=False, *args)


@register_model("pytorch")
def resnet50_trained_on_SIN_and_IN_then_finetuned_on_IN(model_name, *args):
    from .shapenet import texture_shape_models as tsm

    model = tsm.load_model(model_name)
    return PytorchModel(model, model_name, use_data_parallel=False, *args)


@register_model("pytorch")
def bagnet9(model_name, *args):
    from .bagnets.pytorchnet import bagnet9

    model = bagnet9(pretrained=True)
    return PytorchModel(model, model_name, *args)


@register_model("pytorch")
def bagnet17(model_name, *args):
    from .bagnets.pytorchnet import bagnet17

    model = bagnet17(pretrained=True)
    return PytorchModel(model, model_name, *args)


@register_model("pytorch")
def bagnet33(model_name, *args):
    from .bagnets.pytorchnet import bagnet33

    model = bagnet33(pretrained=True)

    return PytorchModel(model, model_name, *args)


@register_model("pytorch")
def simclr_resnet50x1(model_name, *args):
    from .simclr import simclr_resnet50x1

    model = simclr_resnet50x1(pretrained=True)
    return PytorchModel(
        model, model_name, use_data_parallel=False, use_norm=False, *args
    )


@register_model("pytorch")
def convit_base(model_name, *args):
    model = timm.create_model("convit_base", pretrained=True)
    return PytorchModel(model, model_name, *args)


@register_model("pytorch")
def convit_small(model_name, *args):
    model = timm.create_model("convit_small", pretrained=True)
    return PytorchModel(model, model_name, *args)


@register_model("pytorch")
def convit_tiny(model_name, *args):
    model = timm.create_model("convit_tiny", pretrained=True)
    return PytorchModel(model, model_name, *args)


@register_model("pytorch")
def convnext_base_in22ft1k(model_name, *args):
    model = timm.create_model("convnext_base_in22ft1k", pretrained=True)
    return PytorchModel(model, model_name, input_resolution=288, *args)


@register_model("pytorch")
def convnext_large_in22ft1k(model_name, *args):
    model = timm.create_model("convnext_large_in22ft1k", pretrained=True)
    return PytorchModel(model, model_name, input_resolution=288, *args)


@register_model("pytorch")
def convnext_small_in22ft1k(model_name, *args):
    model = timm.create_model("convnext_small_in22ft1k", pretrained=True)
    return PytorchModel(model, model_name, input_resolution=288, *args)


@register_model("pytorch")
def convnext_base(model_name, *args):
    model = timm.create_model("convnext_base.fb_in1k", pretrained=True)
    return PytorchModel(model, model_name, input_resolution=288, *args)


@register_model("pytorch")
def convnext_small(model_name, *args):
    model = timm.create_model("convnext_small.fb_in1k", pretrained=True)
    return PytorchModel(model, model_name, input_resolution=288, *args)


@register_model("pytorch")
def convnext_large(model_name, *args):
    model = timm.create_model("convnext_large.fb_in1k", pretrained=True)
    return PytorchModel(model, model_name, input_resolution=288, *args)


@register_model("pytorch")
def convnext_basev2(model_name, *args):
    model = timm.create_model("convnextv2_base.fcmae_ft_in1k", pretrained=True)
    return PytorchModel(model, model_name, input_resolution=288, *args)


@register_model("pytorch")
def convnext_tinyv2(model_name, *args):
    model = timm.create_model("convnextv2_tiny.fcmae_ft_in1k", pretrained=True)
    return PytorchModel(model, model_name, input_resolution=288, *args)


@register_model("pytorch")
def convnext_largev2(model_name, *args):
    model = timm.create_model("convnextv2_large.fcmae_ft_in1k", pretrained=True)
    return PytorchModel(model, model_name, input_resolution=288, *args)


@register_model("pytorch")
def simclr_resnet50x2(model_name, *args):
    from .simclr import simclr_resnet50x2

    model = simclr_resnet50x2(pretrained=True)
    return PytorchModel(
        model, model_name, use_data_parallel=False, use_norm=False, *args
    )


@register_model("pytorch")
def simclr_resnet50x4(model_name, *args):
    from .simclr import simclr_resnet50x4

    model = simclr_resnet50x4(pretrained=True)
    return PytorchModel(
        model, model_name, use_data_parallel=False, use_norm=False, *args
    )


@register_model("pytorch")
def InsDis(model_name, *args):
    from .pycontrast.pycontrast_resnet50 import InsDis

    model, classifier = InsDis(pretrained=True)
    return PyContrastPytorchModel(*(model, classifier), model_name, *args)


@register_model("pytorch")
def MoCo(model_name, *args):
    from .pycontrast.pycontrast_resnet50 import MoCo

    model, classifier = MoCo(pretrained=True)
    return PyContrastPytorchModel(*(model, classifier), model_name, *args)


@register_model("pytorch")
def MoCoV2(model_name, *args):
    from .pycontrast.pycontrast_resnet50 import MoCoV2

    model, classifier = MoCoV2(pretrained=True)
    return PyContrastPytorchModel(*(model, classifier), model_name, *args)


@register_model("pytorch")
def PIRL(model_name, *args):
    from .pycontrast.pycontrast_resnet50 import PIRL

    model, classifier = PIRL(pretrained=True)
    return PyContrastPytorchModel(*(model, classifier), model_name, *args)


@register_model("pytorch")
def InfoMin(model_name, *args):
    from .pycontrast.pycontrast_resnet50 import InfoMin

    model, classifier = InfoMin(pretrained=True)
    return PyContrastPytorchModel(*(model, classifier), model_name, *args)


@register_model("pytorch")
def resnet50_l2_eps0(model_name, *args):
    from .adversarially_robust.robust_models import resnet50_l2_eps0

    model = resnet50_l2_eps0()
    return PytorchModel(model, model_name, *args)


@register_model("pytorch")
def resnet50_l2_eps0_01(model_name, *args):
    from .adversarially_robust.robust_models import resnet50_l2_eps0_01

    model = resnet50_l2_eps0_01()
    return PytorchModel(model, model_name, *args)


@register_model("pytorch")
def resnet50_l2_eps0_03(model_name, *args):
    from .adversarially_robust.robust_models import resnet50_l2_eps0_03

    model = resnet50_l2_eps0_03()
    return PytorchModel(model, model_name, *args)


@register_model("pytorch")
def resnet50_l2_eps0_05(model_name, *args):
    from .adversarially_robust.robust_models import resnet50_l2_eps0_05

    model = resnet50_l2_eps0_05()
    return PytorchModel(model, model_name, *args)


@register_model("pytorch")
def resnet50_l2_eps0_1(model_name, *args):
    from .adversarially_robust.robust_models import resnet50_l2_eps0_1

    model = resnet50_l2_eps0_1()
    return PytorchModel(model, model_name, *args)


@register_model("pytorch")
def resnet50_l2_eps0_25(model_name, *args):
    from .adversarially_robust.robust_models import resnet50_l2_eps0_25

    model = resnet50_l2_eps0_25()
    return PytorchModel(model, model_name, *args)


@register_model("pytorch")
def resnet50_l2_eps0_5(model_name, *args):
    from .adversarially_robust.robust_models import resnet50_l2_eps0_5

    model = resnet50_l2_eps0_5()
    return PytorchModel(model, model_name, *args)


@register_model("pytorch")
def resnet50_l2_eps1(model_name, *args):
    from .adversarially_robust.robust_models import resnet50_l2_eps1

    model = resnet50_l2_eps1()
    return PytorchModel(model, model_name, *args)


@register_model("pytorch")
def resnet50_l2_eps3(model_name, *args):
    from .adversarially_robust.robust_models import resnet50_l2_eps3

    model = resnet50_l2_eps3()
    return PytorchModel(model, model_name, *args)


@register_model("pytorch")
def resnet50_l2_eps5(model_name, *args):
    from .adversarially_robust.robust_models import resnet50_l2_eps5

    model = resnet50_l2_eps5()
    return PytorchModel(model, model_name, *args)


@register_model("pytorch")
def efficientnet_b0(model_name, *args):
    model = torch.hub.load(_PYTORCH_IMAGE_MODELS, model_name, pretrained=True)
    return PytorchModel(model, model_name, *args)


@register_model("pytorch")
def efficientnet_b0_noisy_student(model_name, *args):
    model = timm.create_model("tf_efficientnet_b0.ns_jft_in1k", pretrained=True)
    return PytorchModel(model, model_name, *args)


@register_model("pytorch")
def efficientnet_l2_noisy_student_475(model_name, *args):
    model = timm.create_model("tf_efficientnet_l2.ns_jft_in1k_475", pretrained=True)
    return EfficientNetPytorchModel(
        model, model_name, crop_pct=0.936, input_resolution=475, *args
    )


@register_model("pytorch")
def efficientnet_l2_noisy_student(model_name, *args):
    model = timm.create_model("tf_efficientnet_l2.ns_jft_in1k", pretrained=True)
    return EfficientNetPytorchModel(
        model, model_name, crop_pct=0.96, input_resolution=800, *args
    )


@register_model("pytorch")
def tf_efficientnetv2_l_in21ft1k(model_name, *args):
    from timm import create_model

    model = create_model("tf_efficientnetv2_l.in21k_ft_in1k", pretrained=True)
    return PytorchModel(
        model,
        model_name,
        norm_mean=[0.5, 0.5, 0.5],
        norm_std=[0.5, 0.5, 0.5],
        input_resolution=480,
        *args
    )


@register_model("pytorch")
def tf_efficientnetv2_l(model_name, *args):
    from timm import create_model

    model = create_model("tf_efficientnetv2_l.in1k", pretrained=True)
    return PytorchModel(
        model,
        model_name,
        norm_mean=[0.5, 0.5, 0.5],
        norm_std=[0.5, 0.5, 0.5],
        input_resolution=480,
        *args
    )


@register_model("pytorch")
def tf_efficientnetv2_m_in21ft1k(model_name, *args):
    from timm import create_model

    model = create_model("tf_efficientnetv2_m.in21k_ft_in1k", pretrained=True)
    return PytorchModel(
        model,
        model_name,
        norm_mean=[0.5, 0.5, 0.5],
        norm_std=[0.5, 0.5, 0.5],
        input_resolution=480,
        *args
    )


@register_model("pytorch")
def tf_efficientnetv2_m(model_name, *args):
    from timm import create_model

    model = create_model("tf_efficientnetv2_m.in1k", pretrained=True)
    return PytorchModel(
        model,
        model_name,
        norm_mean=[0.5, 0.5, 0.5],
        norm_std=[0.5, 0.5, 0.5],
        input_resolution=480,
        *args
    )


@register_model("pytorch")
def tf_efficientnetv2_s_in21ft1k(model_name, *args):
    from timm import create_model

    model = create_model("tf_efficientnetv2_s.in21k_ft_in1k", pretrained=True)
    return PytorchModel(
        model,
        model_name,
        norm_mean=[0.5, 0.5, 0.5],
        norm_std=[0.5, 0.5, 0.5],
        input_resolution=384,
        *args
    )


@register_model("pytorch")
def tf_efficientnetv2_s(model_name, *args):
    from timm import create_model

    model = create_model("tf_efficientnetv2_s.in1k", pretrained=True)
    return PytorchModel(
        model,
        model_name,
        norm_mean=[0.5, 0.5, 0.5],
        norm_std=[0.5, 0.5, 0.5],
        input_resolution=384,
        *args
    )


@register_model("pytorch")
def swinv2_base_window8_256(model_name, *args):
    from timm import create_model

    model = create_model("swinv2_base_window8_256.ms_in1k", pretrained=True)
    return SwinPytorchModel(
        model, model_name, crop_pct=0.9, input_resolution=256, *args
    )


@register_model("pytorch")
def swinv2_small_window8_256(model_name, *args):
    from timm import create_model

    model = create_model("swinv2_small_window8_256.ms_in1k", pretrained=True)
    return SwinPytorchModel(
        model, model_name, crop_pct=0.9, input_resolution=256, *args
    )


@register_model("pytorch")
def swinv2_tiny_window8_256(model_name, *args):
    from timm import create_model

    model = create_model("swinv2_tiny_window8_256.ms_in1k", pretrained=True)
    return SwinPytorchModel(
        model, model_name, crop_pct=0.9, input_resolution=256, *args
    )


@register_model("pytorch")
def swin_base_window7(model_name, *args):
    from timm import create_model

    model = create_model("swin_base_patch4_window7_224.ms_in1k", pretrained=True)
    return SwinPytorchModel(
        model, model_name, crop_pct=0.9, input_resolution=224, *args
    )


@register_model("pytorch")
def swin_small_window7(model_name, *args):
    from timm import create_model

    model = create_model("swin_small_patch4_window7_224.ms_in1k", pretrained=True)
    return SwinPytorchModel(
        model, model_name, crop_pct=0.9, input_resolution=224, *args
    )


@register_model("pytorch")
def swin_tiny_window7(model_name, *args):
    from timm import create_model

    model = create_model("swin_tiny_patch4_window7_224.ms_in1k", pretrained=True)
    return SwinPytorchModel(
        model, model_name, crop_pct=0.9, input_resolution=224, *args
    )


@register_model("pytorch")
def swin_base_window7_ft21k(model_name, *args):
    from timm import create_model

    model = create_model(
        "swin_base_patch4_window7_224.ms_in22k_ft_in1k", pretrained=True
    )
    return SwinPytorchModel(
        model, model_name, crop_pct=0.9, input_resolution=224, *args
    )


@register_model("pytorch")
def swin_small_window7_ft21k(model_name, *args):
    from timm import create_model

    model = create_model(
        "swin_small_patch4_window7_224.ms_in22k_ft_in1k", pretrained=True
    )
    return SwinPytorchModel(
        model, model_name, crop_pct=0.9, input_resolution=224, *args
    )


@register_model("pytorch")
def swin_tiny_window7_ft21k(model_name, *args):
    from timm import create_model

    model = create_model(
        "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k", pretrained=True
    )
    return SwinPytorchModel(
        model, model_name, crop_pct=0.9, input_resolution=224, *args
    )


@register_model("pytorch")
def beitv2_base_patch16_224_22k(model_name, *args):
    from timm import create_model

    model = create_model("beitv2_base_patch16_224.in1k_ft_in22k_in1k", pretrained=True)
    return ViTPytorchModel(model, model_name, input_resolution=224, crop_pct=0.9, *args)


@register_model("pytorch")
def beitv2_large_patch16_224(model_name, *args):
    from timm import create_model

    model = create_model("beitv2_large_patch16_224.in1k_ft_in1k", pretrained=True)
    return ViTPytorchModel(
        model, model_name, input_resolution=224, crop_pct=0.95, *args
    )


@register_model("pytorch")
def beitv2_base_patch16_224(model_name, *args):
    from timm import create_model

    model = create_model("beitv2_base_patch16_224.in1k_ft_in1k", pretrained=True)
    return ViTPytorchModel(model, model_name, input_resolution=224, crop_pct=0.9, *args)


@register_model("pytorch")
def beitv2_large_patch16_224_22k(model_name, *args):
    from timm import create_model

    model = create_model("beitv2_large_patch16_224.in1k_ft_in22k_in1k", pretrained=True)
    return ViTPytorchModel(
        model, model_name, input_resolution=224, crop_pct=0.95, *args
    )


@register_model("pytorch")
def beit_base_patch16_224(model_name, *args):
    from timm import create_model

    model = create_model("beit_base_patch16_224.in22k_ft_in22k_in1k", pretrained=True)
    return ViTPytorchModel(
        model,
        model_name,
        norm_mean=[0.5, 0.5, 0.5],
        norm_std=[0.5, 0.5, 0.5],
        input_resolution=224,
        crop_pct=0.9,
        *args
    )


@register_model("pytorch")
def beit_large_patch16_224(model_name, *args):
    from timm import create_model

    model = create_model("beit_large_patch16_224.in22k_ft_in22k_in1k", pretrained=True)
    return ViTPytorchModel(
        model,
        model_name,
        norm_mean=[0.5, 0.5, 0.5],
        norm_std=[0.5, 0.5, 0.5],
        input_resolution=224,
        crop_pct=0.9,
        *args
    )


@register_model("pytorch")
def diffusion_v1_4(model_name, *args):
    from diffusers import StableDiffusionImg2ImgPipeline

    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16
    )
    pipe = pipe.to("cuda:0")
    return DiffuserPytorchModel(
        pipe, model_name, use_norm=False, input_resolution=512, crop_pct=0.9, *args
    )


@register_model("pytorch")
def eva_giant_patch14_224_clip(model_name, *args):
    from timm import create_model

    model = create_model("eva_giant_patch14_224.clip_ft_in1k", pretrained=True)
    return ViTPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=224,
        *args
    )


@register_model("pytorch")
def mixer_b16_224(model_name, *args):
    from timm import create_model

    model = create_model("mixer_b16_224", pretrained=True)
    return ViTPytorchModel(
        model,
        model_name,
        norm_mean=[0.5, 0.5, 0.5],
        norm_std=[0.5, 0.5, 0.5],
        input_resolution=224,
        crop_pct=0.875,
        *args
    )


@register_model("pytorch")
def mixer_l16_224(model_name, *args):
    from timm import create_model

    model = create_model("mixer_l16_224", pretrained=True)
    return ViTPytorchModel(
        model,
        model_name,
        norm_mean=[0.5, 0.5, 0.5],
        norm_std=[0.5, 0.5, 0.5],
        input_resolution=224,
        crop_pct=0.875,
        *args
    )


@register_model("pytorch")
def deit_tiny_distilled_patch16_224(model_name, *args):
    from timm import create_model

    model = create_model("deit_tiny_distilled_patch16_224", pretrained=True)
    return ViTPytorchModel(model, model_name, crop_pct=0.9, *args)


@register_model("pytorch")
def deit_small_distilled_patch16_224(model_name, *args):
    from timm import create_model

    model = create_model("deit_small_distilled_patch16_224", pretrained=True)
    return ViTPytorchModel(model, model_name, crop_pct=0.9, *args)


@register_model("pytorch")
def deit_base_distilled_patch16_224(model_name, *args):
    from timm import create_model

    model = create_model("deit_base_distilled_patch16_224", pretrained=True)
    return ViTPytorchModel(model, model_name, crop_pct=0.9, *args)


@register_model("pytorch")
def deit3_large_patch16_224_in21ft1k(model_name, *args):
    from timm import create_model

    model = create_model("deit3_large_patch16_224_in21ft1k", pretrained=True)
    return ViTPytorchModel(model, model_name, crop_pct=0.9, *args)


@register_model("pytorch")
def deit3_small_patch16_224(model_name, *args):
    from timm import create_model

    model = create_model("deit3_small_patch16_224", pretrained=True)
    return ViTPytorchModel(model, model_name, crop_pct=0.9, *args)


@register_model("pytorch")
def deit3_small_patch16_224_in21ft1k(model_name, *args):
    from timm import create_model

    model = create_model("deit3_small_patch16_224_in21ft1k", pretrained=True)
    return ViTPytorchModel(model, model_name, *args)


@register_model("pytorch")
def deit3_base_patch16_224_in21ft1k(model_name, *args):
    from timm import create_model

    model = create_model("deit3_base_patch16_224_in21ft1k", pretrained=True)
    return ViTPytorchModel(model, model_name, *args)


@register_model("pytorch")
def deit3_base_patch16_224(model_name, *args):
    from timm import create_model

    model = create_model("deit3_base_patch16_224", pretrained=True)
    return ViTPytorchModel(model, model_name, crop_pct=0.9, *args)


@register_model("pytorch")
def deit3_large_patch16_224(model_name, *args):
    from timm import create_model

    model = create_model("deit3_large_patch16_224", pretrained=True)
    return ViTPytorchModel(model, model_name, *args)


@register_model("pytorch")
def vit_small_patch16_224(model_name, *args):
    model = timm.create_model("vit_small_patch16_224.augreg_in1k", pretrained=True)
    return ViTPytorchModel(
        model,
        model_name,
        crop_pct=0.9,
        norm_mean=timm.data.constants.IMAGENET_INCEPTION_MEAN,
        norm_std=timm.data.constants.IMAGENET_INCEPTION_STD,
        *args
    )


@register_model("pytorch")
def vit_small_patch16_224_in21k(model_name, *args):
    model = timm.create_model(
        "vit_small_patch16_224.augreg_in21k_ft_in1k", pretrained=True
    )
    return ViTPytorchModel(
        model,
        model_name,
        crop_pct=0.9,
        norm_mean=timm.data.constants.IMAGENET_INCEPTION_MEAN,
        norm_std=timm.data.constants.IMAGENET_INCEPTION_STD,
        *args
    )


@register_model("pytorch")
def vit_base_patch16_224(model_name, *args):
    model = timm.create_model("vit_base_patch16_224.augreg_in1k", pretrained=True)
    return ViTPytorchModel(
        model,
        model_name,
        crop_pct=0.9,
        norm_mean=timm.data.constants.IMAGENET_INCEPTION_MEAN,
        norm_std=timm.data.constants.IMAGENET_INCEPTION_STD,
        *args
    )


@register_model("pytorch")
def vit_base_patch16_224_in21k(model_name, *args):
    model = timm.create_model(
        "vit_base_patch16_224.augreg_in21k_ft_in1k", pretrained=True
    )
    return ViTPytorchModel(
        model,
        model_name,
        crop_pct=0.9,
        norm_mean=timm.data.constants.IMAGENET_INCEPTION_MEAN,
        norm_std=timm.data.constants.IMAGENET_INCEPTION_STD,
        *args
    )


@register_model("pytorch")
def vit_large_patch16_224_in21k(model_name, *args):
    model = timm.create_model(
        "vit_large_patch16_224.augreg_in21k_ft_in1k", pretrained=True
    )
    return ViTPytorchModel(
        model,
        model_name,
        crop_pct=0.9,
        norm_mean=timm.data.constants.IMAGENET_INCEPTION_MEAN,
        norm_std=timm.data.constants.IMAGENET_INCEPTION_STD,
        *args
    )


@register_model("pytorch")
def vit_large_patch16_224(model_name, *args):
    from torchvision.models import vit_l_16

    model = vit_l_16(pretrained=True)
    return ViTPytorchModel(model, model_name, crop_pct=0.9, *args)

@register_model("pytorch")
def clip_yfcc15m_vits(model_name, *args):
    model = timm.models.create_model("vit_small_patch16_224", num_classes=1000)
    checkpoint_dir = os.path.join(torch.hub.get_dir(), "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    filelocation = os.path.join(checkpoint_dir, "clip_small_25ep.pt")
    if not os.path.exists(filelocation):
        torch.hub.download_url_to_file("https://dl.fbaipublicfiles.com/slip/clip_small_25ep.pt", filelocation)
    checkpoint = torch.load(filelocation, weights_only=False)
    visual_keyword = 'module.visual.'
    state_dict = checkpoint['state_dict']
    for k in list(state_dict.keys()):
        # retain only base_encoder up to before the embedding layer
        if 'head' in k:
            print('removing', k)
        if k.startswith(visual_keyword) and not k.startswith(visual_keyword + 'head'):
            # remove prefix
            state_dict[k[len(visual_keyword):]] = state_dict[k]
        # delete renamed or unused k
        del state_dict[k]
    model.load_state_dict(state_dict, strict=False)

    return ViTPytorchModel(model, model_name, crop_pct=0.9, *args)

@register_model("pytorch")
def dinov2_vit_small_patch14(model_name, *args):
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_lc")
    return PytorchModel(model, model_name, *args)


@register_model("pytorch")
def dinov2_vit_base_patch14(model_name, *args):
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14_lc")
    return PytorchModel(model, model_name, *args)


@register_model("pytorch")
def dinov2_vit_large_patch14(model_name, *args):
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14_lc")
    return PytorchModel(model, model_name, *args)


@register_model("pytorch")
def dinov2_vit_gaint_patch14(model_name, *args):
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitg14_lc")
    return PytorchModel(model, model_name, *args)


@register_model("pytorch")
def dino_vit_small_patch16_224(model_name, *args):
    model = torch.hub.load("facebookresearch/dino:main", "dino_vits16")

    linear_classifier = LinearClassifier(model.embed_dim * 4, num_labels=1000)
    linear_classifier = linear_classifier.cuda()
    load_pretrained_linear_weights(
        linear_classifier=linear_classifier, model_name="vit_small", patch_size=16
    )

    return DinoPytorchModel(
        *(model, linear_classifier), model_name, n_last_blocks=4, avg_pool=False, *args
    )


@register_model("pytorch")
def dino_xcit_medium_patch8_224(model_name, *args):
    model = torch.hub.load("facebookresearch/dino:main", "dino_xcit_medium_24_p8")

    linear_classifier = LinearClassifier(model.embed_dim * 2, num_labels=1000)
    linear_classifier = linear_classifier.cuda()
    load_pretrained_linear_weights(
        linear_classifier=linear_classifier, model_name="xcit_medium", patch_size=8
    )

    return DinoPytorchModel(
        *(model, linear_classifier), model_name, n_last_blocks=1, avg_pool=False, *args
    )


@register_model("pytorch")
def dino_xcit_medium_patch16_224(model_name, *args):
    model = torch.hub.load("facebookresearch/dino:main", "dino_xcit_medium_24_p16")

    linear_classifier = LinearClassifier(model.embed_dim * 2, num_labels=1000)
    linear_classifier = linear_classifier.cuda()
    load_pretrained_linear_weights(
        linear_classifier=linear_classifier, model_name="xcit_medium", patch_size=16
    )

    return DinoPytorchModel(
        *(model, linear_classifier), model_name, n_last_blocks=4, avg_pool=False, *args
    )


@register_model("pytorch")
def dino_xcit_small_patch16_224(model_name, *args):
    model = torch.hub.load("facebookresearch/dino:main", "dino_xcit_small_12_p16")

    linear_classifier = LinearClassifier(model.embed_dim * 4, num_labels=1000)
    linear_classifier = linear_classifier.cuda()
    load_pretrained_linear_weights(
        linear_classifier=linear_classifier, model_name="xcit_small", patch_size=16
    )

    return DinoPytorchModel(
        *(model, linear_classifier), model_name, n_last_blocks=4, avg_pool=False, *args
    )


@register_model("pytorch")
def dino_vit_small_patch8_224(model_name, *args):
    model = torch.hub.load("facebookresearch/dino:main", "dino_vits8")

    linear_classifier = LinearClassifier(model.embed_dim * 4, num_labels=1000)
    linear_classifier = linear_classifier.cuda()
    load_pretrained_linear_weights(
        linear_classifier=linear_classifier, model_name="vit_small", patch_size=8
    )

    return DinoPytorchModel(
        *(model, linear_classifier), model_name, n_last_blocks=4, avg_pool=False, *args
    )


@register_model("pytorch")
def dino_vit_base_patch16_224(model_name, *args):
    model = torch.hub.load("facebookresearch/dino:main", "dino_vitb16")

    linear_classifier = LinearClassifier(model.embed_dim * 2, num_labels=1000)
    linear_classifier = linear_classifier.cuda()
    load_pretrained_linear_weights(
        linear_classifier=linear_classifier, model_name="vit_base", patch_size=16
    )

    return DinoPytorchModel(
        *(model, linear_classifier), model_name, n_last_blocks=1, avg_pool=True, *args
    )


@register_model("pytorch")
def dino_vit_base_patch8_224(model_name, *args):
    model = torch.hub.load("facebookresearch/dino:main", "dino_vitb8")

    linear_classifier = LinearClassifier(model.embed_dim * 2, num_labels=1000)
    linear_classifier = linear_classifier.cuda()
    load_pretrained_linear_weights(
        linear_classifier=linear_classifier, model_name="vit_base", patch_size=8
    )

    return DinoPytorchModel(
        *(model, linear_classifier), model_name, n_last_blocks=1, avg_pool=True, *args
    )


@register_model("pytorch")
def dino_resnet50(model_name, *args):
    model = torch.hub.load("facebookresearch/dino:main", "dino_resnet50")

    linear_classifier = LinearClassifier(2048, num_labels=1000)
    linear_classifier = linear_classifier.cuda()
    load_pretrained_linear_weights(
        linear_classifier=linear_classifier, model_name="resnet50", patch_size=16
    )

    return DinoPytorchModel(*(model, linear_classifier), model_name, *args)


@register_model("pytorch")
def openclip_vitL14_400m(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-L-14", pretrained="laion400m_e32"
    )

    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def eva02_vitE14_plus_2b(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "EVA02-E-14-plus", pretrained="laion2b_s9b_b144k"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def eva02_vitE14_2b(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "EVA02-E-14", pretrained="laion2b_s4b_b115k"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def openclip_convnext_base(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "convnext_base", pretrained="laion400m_s13b_b51k"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def openclip_vitH14_dfn5b(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-H-14-quickgelu", pretrained="dfn5b"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def openclip_vitH14_metaclip_fullcc(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-H-14-quickgelu", pretrained="metaclip_fullcc"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def openclip_vitL14_metaclip_fullcc(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-L-14-quickgelu", pretrained="metaclip_fullcc"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def openclip_vitL14_metaclip_400(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-L-14-quickgelu", pretrained="metaclip_400m"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def openclip_vitL14_dfn2b(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-L-14-quickgelu", pretrained="dfn2b"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def openclip_vitB16_metaclip_fullcc(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-16-quickgelu", pretrained="metaclip_fullcc"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def openclip_vitB32_quickgelu_openai(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-32-quickgelu", pretrained="openai"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def openclip_vitB32_400m(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion400m_e32"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def openclip_vitB32_quickgelu_400m(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-32-quickgelu", pretrained="laion400m_e32"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def openclip_vitB32_metaclip_400m(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-32-quickgelu", pretrained="metaclip_400m"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def openclip_vitB16_metaclip_400m(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-16-quickgelu", pretrained="metaclip_400m"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def openclip_vitB32_metaclip_fullcc(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-32-quickgelu", pretrained="metaclip_fullcc"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def siglip_vitB16(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-16-SigLIP-256", pretrained="webli"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def siglip_vitL16(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-L-16-SigLIP-256", pretrained="webli"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def clipa_vitH14(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-H-14-CLIPA", pretrained="datacomp1b"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def vitamin_l_336_1b(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViTamin-L-336", pretrained="datacomp1b"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def vitamin_l_256_1b(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViTamin-L-256", pretrained="datacomp1b"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def vitamin_xl_384_1b(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViTamin-XL-384", pretrained="datacomp1b"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def vitamin_xl_336_1b(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViTamin-XL-336", pretrained="datacomp1b"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def vitamin_xl_256_1b(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViTamin-XL-256", pretrained="datacomp1b"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def vitamin_l2_336_1b(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViTamin-L2-336", pretrained="datacomp1b"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def vitamin_l2_256_1b(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViTamin-L2-256", pretrained="datacomp1b"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def vitamin_l2_1b(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViTamin-L2", pretrained="datacomp1b"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def vitamin_l_1b(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViTamin-L", pretrained="datacomp1b"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def vitamin_b_ltt_1b(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViTamin-B-LTT", pretrained="datacomp1b"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def vitamin_b_1b(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViTamin-B", pretrained="datacomp1b"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def vitamin_s_ltt_1b(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViTamin-S-LTT", pretrained="datacomp1b"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def vitamin_s_1b(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViTamin-S", pretrained="datacomp1b"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def eva01_vitG14_400m(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "EVA01-g-14", pretrained="laion400m_s11b_b41k"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def eva01_vitG14_plus_2b(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "EVA01-g-14-plus", pretrained="merged2b_s11b_b114k"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def eva02_vitL14_2b(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "EVA02-L-14", pretrained="merged2b_s4b_b131k"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def eva02_vitB16_2b(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "EVA02-B-16", pretrained="merged2b_s8b_b131k"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def openclip_vitB32_commonpool_m(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="commonpool_m_s128m_b4k"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def openclip_vitB32_commonpool_s(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="commonpool_s_s13m_b4k"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def openclip_vitB32_datacomp_m(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="datacomp_m_s128m_b4k"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def openclip_vitB32_datacomp_s(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="datacomp_s_s13m_b4k"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size[0],
        *args
    )


@register_model("pytorch")
def openclip_rn101_yfcc15mm(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "RN101-quickgelu", pretrained="yfcc15m"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size,
        *args
    )


@register_model("pytorch")
def openclip_rn50_yfcc15mm(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "RN50-quickgelu", pretrained="yfcc15m"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size,
        *args
    )


@register_model("pytorch")
def openclip_rn50_cc12m(model_name, *args):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        "RN50-quickgelu", pretrained="cc12m"
    )
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.image_size,
        *args
    )


@register_model("pytorch")
def clipL14(model_name, *args):
    import clip

    model, _ = clip.load("ViT-L/14")
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.input_resolution,
        *args
    )


@register_model("pytorch")
def clipB16(model_name, *args):
    import clip

    model, _ = clip.load("ViT-B/16")
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.input_resolution,
        *args
    )


@register_model("pytorch")
def clipB32(model_name, *args):
    import clip

    model, _ = clip.load("ViT-B/32")
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.input_resolution,
        *args
    )


@register_model("pytorch")
def clipL14_336(model_name, *args):
    import clip

    model, _ = clip.load("ViT-L/14@336px")
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.input_resolution,
        *args
    )


@register_model("pytorch")
def clipRN50x64(model_name, *args):
    import clip

    model, _ = clip.load("RN50x64")
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.input_resolution,
        *args
    )


@register_model("pytorch")
def clipRN50x16(model_name, *args):
    import clip

    model, _ = clip.load("RN50x16")
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.input_resolution,
        *args
    )


@register_model("pytorch")
def clipRN50x4(model_name, *args):
    import clip

    model, _ = clip.load("RN50x4")
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.input_resolution,
        *args
    )


@register_model("pytorch")
def clipRN101(model_name, *args):
    import clip

    model, _ = clip.load("RN101")
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.input_resolution,
        *args
    )


@register_model("pytorch")
def clipRN50(model_name, *args):
    import clip

    model, _ = clip.load("RN50")
    return ClipPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.OPENAI_CLIP_MEAN,
        norm_std=timm.data.constants.OPENAI_CLIP_STD,
        input_resolution=model.visual.input_resolution,
        *args
    )


@register_model("pytorch")
def resnet50_clip_hard_labels(model_name, *args):
    import torchvision.models as zoomodels

    model = zoomodels.__dict__["resnet50"](pretrained=False)

    checkpoint = torch.hub.load_state_dict_from_url(
        "https://github.com/bethgelab/model-vs-human/releases/download/v0.3"
        "/ResNet50_clip_hard_labels.pth",
        map_location="cpu",
    )
    model.load_state_dict(checkpoint["state_dict"])
    return PytorchModel(model, model_name, *args)


@register_model("pytorch")
def resnet50_clip_soft_labels(model_name, *args):
    import torchvision.models as zoomodels

    model = zoomodels.__dict__["resnet50"](pretrained=False)

    checkpoint = torch.hub.load_state_dict_from_url(
        "https://github.com/bethgelab/model-vs-human/releases/download/v0.3"
        "/ResNet50_clip_soft_labels.pth",
        map_location="cpu",
    )
    model.load_state_dict(checkpoint["state_dict"])
    return PytorchModel(model, model_name, *args)


@register_model("pytorch")
def resnet50_swsl(model_name, *args):
    model = torch.hub.load(
        "facebookresearch/semi-supervised-ImageNet1K-models", "resnet50_swsl"
    )
    return PytorchModel(model, model_name, crop_pct=0.875, *args)


@register_model("pytorch")
def ResNeXt50_32x4d_swsl(model_name, *args):
    model = torch.hub.load(
        "facebookresearch/semi-supervised-ImageNet1K-models", "resnext50_32x4d_swsl"
    )
    return PytorchModel(model, model_name, crop_pct=0.875, *args)


@register_model("pytorch")
def ResNeXt101_32x16d_swsl(model_name, *args):
    model = torch.hub.load(
        "facebookresearch/semi-supervised-ImageNet1K-models", "resnext101_32x16d_swsl"
    )
    return PytorchModel(model, model_name, crop_pct=0.875, *args)


@register_model("pytorch")
def BiTM_resnetv2_50x1_in21k(model_name, *args):
    model = torch.hub.load(_PYTORCH_IMAGE_MODELS, "resnetv2_50x1_bitm", pretrained=True)
    return BiTMPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.IMAGENET_INCEPTION_MEAN,
        norm_std=timm.data.constants.IMAGENET_INCEPTION_STD,
        input_resolution=448,
        *args
    )


@register_model("pytorch")
def BiTM_resnetv2_50x3_in21k(model_name, *args):
    model = torch.hub.load(_PYTORCH_IMAGE_MODELS, "resnetv2_50x3_bitm", pretrained=True)
    return BiTMPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.IMAGENET_INCEPTION_MEAN,
        norm_std=timm.data.constants.IMAGENET_INCEPTION_STD,
        input_resolution=448,
        *args
    )


@register_model("pytorch")
def BiTM_resnetv2_101x1_in21k(model_name, *args):
    model = torch.hub.load(
        _PYTORCH_IMAGE_MODELS, "resnetv2_101x1_bitm", pretrained=True
    )
    return BiTMPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.IMAGENET_INCEPTION_MEAN,
        norm_std=timm.data.constants.IMAGENET_INCEPTION_STD,
        input_resolution=448,
        *args
    )


@register_model("pytorch")
def BiTM_resnetv2_101x3_in21k(model_name, *args):
    model = torch.hub.load(
        _PYTORCH_IMAGE_MODELS, "resnetv2_101x3_bitm", pretrained=True
    )
    return BiTMPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.IMAGENET_INCEPTION_MEAN,
        norm_std=timm.data.constants.IMAGENET_INCEPTION_STD,
        input_resolution=448,
        *args
    )


@register_model("pytorch")
def BiTM_resnetv2_152x2_in21k(model_name, *args):
    model = torch.hub.load(
        _PYTORCH_IMAGE_MODELS, "resnetv2_152x2_bitm", pretrained=True
    )
    return BiTMPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.IMAGENET_INCEPTION_MEAN,
        norm_std=timm.data.constants.IMAGENET_INCEPTION_STD,
        input_resolution=448,
        *args
    )


@register_model("pytorch")
def BiTM_resnetv2_152x4_in21k(model_name, *args):
    model = torch.hub.load(
        _PYTORCH_IMAGE_MODELS, "resnetv2_152x4_bitm", pretrained=True
    )
    return BiTMPytorchModel(
        model,
        model_name,
        norm_mean=timm.data.constants.IMAGENET_INCEPTION_MEAN,
        norm_std=timm.data.constants.IMAGENET_INCEPTION_STD,
        input_resolution=448,
        *args
    )


@register_model("pytorch")
def swag_regnety_16gf_in1k(model_name, *args):
    model = torch.hub.load("facebookresearch/swag", model="regnety_16gf_in1k")
    return SwagPytorchModel(model, model_name, input_resolution=384, *args)


@register_model("pytorch")
def swag_regnety_32gf_in1k(model_name, *args):
    model = torch.hub.load("facebookresearch/swag", model="regnety_32gf_in1k")
    return SwagPytorchModel(model, model_name, input_resolution=384, *args)


@register_model("pytorch")
def swag_regnety_128gf_in1k(model_name, *args):
    model = torch.hub.load("facebookresearch/swag", model="regnety_128gf_in1k")
    return SwagPytorchModel(model, model_name, input_resolution=384, *args)


@register_model("pytorch")
def swag_vit_b16_in1k(model_name, *args):
    model = torch.hub.load("facebookresearch/swag", model="vit_b16_in1k")
    return SwagPytorchModel(model, model_name, input_resolution=384, *args)


@register_model("pytorch")
def swag_vit_l16_in1k(model_name, *args):
    model = torch.hub.load("facebookresearch/swag", model="vit_l16_in1k")
    return SwagPytorchModel(model, model_name, input_resolution=512, *args)


@register_model("pytorch")
def swag_vit_h14_in1k(model_name, *args):
    model = torch.hub.load("facebookresearch/swag", model="vit_h14_in1k")
    return SwagPytorchModel(model, model_name, input_resolution=518, *args)


@register_model("pytorch")
def MoCoV3_resnet50(model_name, *args):
    from torchvision.models import resnet50

    model = resnet50()
    checkpoint = torch.hub.load_state_dict_from_url(
        "https://dl.fbaipublicfiles.com/moco-v3/r-50-300ep/linear-300ep.pth.tar",
        progress=True,
    )

    state_dict = checkpoint["state_dict"]
    for k in list(state_dict.keys()):
        state_dict[k.replace("module.", "")] = state_dict[k]
        del state_dict[k]

    model.load_state_dict(state_dict, strict=True)

    return PytorchModel(model, model_name, *args)


@register_model("pytorch")
def MoCoV3_vitS(model_name, *args):
    from .mocov3_vit.vits import vit_small

    model = vit_small()
    checkpoint = torch.hub.load_state_dict_from_url(
        "https://dl.fbaipublicfiles.com/moco-v3/vit-s-300ep/linear-vit-s-300ep.pth.tar",
        progress=True,
    )

    state_dict = checkpoint["state_dict"]
    for k in list(state_dict.keys()):
        state_dict[k.replace("module.", "")] = state_dict[k]
        del state_dict[k]

    model.load_state_dict(state_dict, strict=True)

    return ViTPytorchModel(model, model_name, *args)


@register_model("pytorch")
def MoCoV3_vitB(model_name, *args):
    from .mocov3_vit.vits import vit_base

    model = vit_base()
    checkpoint = torch.hub.load_state_dict_from_url(
        "https://dl.fbaipublicfiles.com/moco-v3/vit-b-300ep/linear-vit-b-300ep.pth.tar",
        progress=True,
    )

    state_dict = checkpoint["state_dict"]
    for k in list(state_dict.keys()):
        state_dict[k.replace("module.", "")] = state_dict[k]
        del state_dict[k]

    model.load_state_dict(state_dict, strict=True)

    return ViTPytorchModel(model, model_name, *args)


@register_model("pytorch")
def MAE_vit_base(model_name, *args):
    from .mae.vits import vit_base_patch16

    model = vit_base_patch16(num_classes=1000, global_pool=False)
    model.head = torch.nn.Sequential(
        torch.nn.BatchNorm1d(model.head.in_features, affine=False, eps=1e-6), model.head
    )
    checkpoint = torch.hub.load_state_dict_from_url(
        "https://dl.fbaipublicfiles.com/mae/linear/mae_linear_vit_base.pth",
        progress=True,
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    return ViTPytorchModel(model, model_name, *args)


@register_model("pytorch")
def MAE_vit_large(model_name, *args):
    from .mae.vits import vit_large_patch16

    model = vit_large_patch16(num_classes=1000, global_pool=False)
    model.head = torch.nn.Sequential(
        torch.nn.BatchNorm1d(model.head.in_features, affine=False, eps=1e-6), model.head
    )
    checkpoint = torch.hub.load_state_dict_from_url(
        "https://dl.fbaipublicfiles.com/mae/linear/mae_linear_vit_large.pth",
        progress=True,
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    return ViTPytorchModel(model, model_name, *args)


@register_model("pytorch")
def MAE_vit_huge(model_name, *args):
    from .mae.vits import vit_huge_patch14

    model = vit_huge_patch14(num_classes=1000, global_pool=False)
    model.head = torch.nn.Sequential(
        torch.nn.BatchNorm1d(model.head.in_features, affine=False, eps=1e-6), model.head
    )
    checkpoint = torch.hub.load_state_dict_from_url(
        "https://dl.fbaipublicfiles.com/mae/linear/mae_linear_vit_huge.pth",
        progress=True,
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    return ViTPytorchModel(model, model_name, *args)


@register_model("pytorch")
def MAE_vit_base_ft1k(model_name, *args):
    from .mae.vits import vit_base_patch16

    model = vit_base_patch16(num_classes=1000, global_pool=True)
    checkpoint = torch.hub.load_state_dict_from_url(
        "https://dl.fbaipublicfiles.com/mae/finetune/mae_finetuned_vit_base.pth",
        progress=True,
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    return ViTPytorchModel(model, model_name, *args)


@register_model("pytorch")
def MAE_vit_large_ft1k(model_name, *args):
    from .mae.vits import vit_large_patch16

    model = vit_large_patch16(num_classes=1000, global_pool=True)
    checkpoint = torch.hub.load_state_dict_from_url(
        "https://dl.fbaipublicfiles.com/mae/finetune/mae_finetuned_vit_large.pth",
        progress=True,
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    return ViTPytorchModel(model, model_name, *args)


@register_model("pytorch")
def MAE_vit_huge_ft1k(model_name, *args):
    from .mae.vits import vit_huge_patch14

    model = vit_huge_patch14(num_classes=1000, global_pool=True)
    checkpoint = torch.hub.load_state_dict_from_url(
        "https://dl.fbaipublicfiles.com/mae/finetune/mae_finetuned_vit_huge.pth",
        progress=True,
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    return ViTPytorchModel(model, model_name, *args)

import clip
import math
import timm.data
import torch
from torchvision.transforms import (
    Compose,
    Resize,
    CenterCrop,
    Normalize,
    ToTensor,
    InterpolationMode,
)
from tqdm import tqdm

from .base import AbstractModel
from ..pytorch.clip.imagenet_classes import imagenet_classes
from ..pytorch.clip.imagenet_templates import imagenet_templates


class PytorchModel(AbstractModel):
    OUTPUT_TYPES = ["logits", "features", "cls"]

    def __init__(
        self,
        model,
        model_name,
        use_data_parallel=False,
        input_resolution=224,
        crop_pct=1.0,
        norm_mean=timm.data.constants.IMAGENET_DEFAULT_MEAN,
        norm_std=timm.data.constants.IMAGENET_DEFAULT_STD,
        use_norm=True,
        batch_per_gpu=4,
        *args,
    ):
        self.model = model
        self.batch_per_gpu = batch_per_gpu
        self.model_name = model_name
        self.crop_pct = crop_pct
        self.input_resolution = input_resolution
        self.norm_mean = norm_mean
        self.norm_std = norm_std
        self.use_norm = use_norm
        self.use_data_parallel = use_data_parallel
        self.args = args
        if use_data_parallel:
            self.model = torch.nn.DataParallel(self.model).cuda()
        else:
            self.model.cuda()

        self.model.eval()

    def get_batch_size(self):
        return self.batch_per_gpu * torch.cuda.device_count()

    def get_preprocess_transforms(self):
        from torchvision.transforms.v2 import RGB

        scale_size = int(math.floor(self.input_resolution / self.crop_pct))
        if self.use_norm:
            return Compose(
                [
                    Resize(scale_size, interpolation=InterpolationMode.BICUBIC),
                    CenterCrop(self.input_resolution),
                    ToTensor(),
                    RGB(),
                    Normalize(
                        mean=self.norm_mean,
                        std=self.norm_std,
                    ),
                ]
            )
        else:
            return Compose(
                [
                    Resize(scale_size, interpolation=InterpolationMode.BICUBIC),
                    CenterCrop(self.input_resolution),
                    ToTensor(),
                ]
            )

    def forward_batch(self, images, output="logits"):
        assert type(images) is torch.Tensor
        assert output in self.OUTPUT_TYPES

        if output == "logits":
            return self.model(images)

        if output == "cls":
            if "convnext" in self.model_name:
                x = self.model.forward_features(images)
                x = self.model.head.global_pool(x)
                x = self.model.head.norm(x)
                return torch.flatten(x, 1)
            else:
                raise NotImplementedError(f"Not implemented for {self.model_name}")

        if output == "features":
            raise NotImplementedError(f"Not implemented for {self.model_name}")

        raise NotImplementedError(f"Not implemented for {self.model_name}")


class PyContrastPytorchModel(PytorchModel):
    """
    This class inherits PytorchModel class to adapt model validation for Pycontrast pre-trained models from
    https://github.com/HobbitLong/PyContrast
    """

    def __init__(self, model, classifier, model_name, *args):
        super(PyContrastPytorchModel, self).__init__(model, model_name, *args)

        if self.use_data_parallel:
            self.classifier = torch.nn.DataParallel(classifier).cuda()
        else:
            self.classifier = classifier.cuda()
        self.classifier.eval()

    def forward_batch(self, images, output="logits"):
        assert type(images) is torch.Tensor
        assert output in self.OUTPUT_TYPES

        if output == "logits":
            x = self.model(images, mode=2)
            return self.classifier(x)

        if output == "cls":
            raise NotImplementedError(f"Not implemented for {self.model_name}")

        if output == "features":
            raise NotImplementedError(f"Not implemented for {self.model_name}")

        raise NotImplementedError(f"Not implemented for {self.model_name}")


class DinoPytorchModel(PytorchModel):
    def __init__(
        self,
        model,
        classifier,
        model_name,
        n_last_blocks=1,
        avg_pool=False,
        *args,
        **kwargs,
    ):
        super(DinoPytorchModel, self).__init__(model, model_name, *args, **kwargs)
        self.n_last_blocks = n_last_blocks
        self.avg_pool = avg_pool
        if self.use_data_parallel:
            self.classifier = torch.nn.DataParallel(classifier).cuda()
        else:
            self.classifier = classifier.cuda()
        self.classifier.eval()

    def forward_batch(self, images, output="logits"):
        assert type(images) is torch.Tensor
        assert output in self.OUTPUT_TYPES

        if "vit" in self.model_name:
            intermediate_output = self.model.get_intermediate_layers(
                images, self.n_last_blocks
            )
            o = torch.cat([x[:, 0] for x in intermediate_output], dim=-1)
            if self.avg_pool:
                o = torch.cat(
                    (
                        o.unsqueeze(-1),
                        torch.mean(intermediate_output[-1][:, 1:], dim=1).unsqueeze(-1),
                    ),
                    dim=-1,
                )
                o = o.reshape(o.shape[0], -1)
        else:
            o = self.model(images)

        if output == "logits":
            return self.classifier(o)

        if output == "cls":
            raise NotImplementedError(f"Not implemented for {self.model_name}")

        if output == "features":
            raise NotImplementedError(f"Not implemented for {self.model_name}")

        raise NotImplementedError(f"Not implemented for {self.model_name}")


class DiffuserPytorchModel(PytorchModel):
    def __init__(
        self,
        model,
        model_name,
        strength=0.75,
        guidance_scale=7.5,
        prompt="A photo of a {c}",
        class_names=imagenet_classes,
        *args,
        **kwargs,
    ):
        super(DiffuserPytorchModel, self).__init__(model, model_name, *args, **kwargs)
        self.class_names = class_names

    def generate(
        self,
        init_image,
        prompt,
        negative_prompt="",
        strength=None,
        guidance_scale=None,
        num_samples=None,
        seed=None,
    ):
        """
        Generate images using the loaded diffusion model.

        Parameters:
        - init_image: PIL Image to transform
        - prompt: Text prompt to guide the image generation
        - negative_prompt: Text prompt for what to avoid
        - strength: Control amount of transformation (0-1)
        - guidance_scale: How strictly to follow prompt
        - num_samples: Number of images to generate
        - seed: Random seed for reproducibility

        Returns:
        - List of generated PIL Images
        """
        # Use instance defaults if parameters not provided
        strength = strength if strength is not None else self.strength
        guidance_scale = (
            guidance_scale if guidance_scale is not None else self.guidance_scale
        )
        num_samples = num_samples if num_samples is not None else self.num_samples

        # Set seed if provided
        if seed is not None:
            torch.manual_seed(seed)
            generator = torch.Generator(device=self.device).manual_seed(seed)
        else:
            generator = None

        # Resize image if needed
        init_image = self.resize_if_needed(init_image)

        # Generate images
        output = self.model(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=init_image,
            strength=strength,
            guidance_scale=guidance_scale,
            num_images_per_prompt=num_samples,
            generator=generator,
        )

        return output.images
    
    def _get_logits(self, images):
        

        return logits

    def forward_batch(self, images, output="logits"):
        assert type(images) is torch.Tensor
        assert output in self.OUTPUT_TYPES

        if output == "logits":
            # For compatibility - not the primary use of this model
            return self._get_logits(images)

        if output == "cls" or output == "features":
            raise NotImplementedError(f"Not implemented for {self.model_name}")

        raise NotImplementedError(f"Not implemented for {self.model_name}")


class ViTPytorchModel(PytorchModel):

    def __init__(self, model, model_name, *args, **kwargs):
        super(ViTPytorchModel, self).__init__(model, model_name, *args, **kwargs)

    def forward_batch(self, images, output="logits"):
        assert type(images) is torch.Tensor
        assert output in self.OUTPUT_TYPES

        if output == "logits":
            return self.model(images)

        if output == "cls":
            if "vit_large_patch16_224" == self.model_name:
                x = self.model._process_input(images)
                n = x.shape[0]
                batch_class_token = self.model.class_token.expand(n, -1, -1)
                x = torch.cat([batch_class_token, x], dim=1)
                x = self.model.encoder(x)
                return x[:, 0]
            elif any(sub in self.model_name for sub in ["deit3", "beit", "vit"]):
                x = self.model.forward_features(images)
                return x[:, 0]
            else:
                raise NotImplementedError(f"Not implemented for {self.model_name}")

        if output == "features":
            raise NotImplementedError(f"Not implemented for {self.model_name}")

        raise NotImplementedError(f"Not implemented for {self.model_name}")


class BiTMPytorchModel(PytorchModel):

    def __init__(self, model, model_name, *args, **kwargs):
        super(BiTMPytorchModel, self).__init__(model, model_name, *args, **kwargs)

    def forward_batch(self, images, output="logits"):
        assert type(images) is torch.Tensor
        assert output in self.OUTPUT_TYPES

        if output == "logits":
            return self.model(images)

        if output == "cls":
            raise NotImplementedError(f"Not implemented for {self.model_name}")

        if output == "features":
            raise NotImplementedError(f"Not implemented for {self.model_name}")

        raise NotImplementedError(f"Not implemented for {self.model_name}")


class SwinPytorchModel(PytorchModel):

    def __init__(self, model, model_name, *args, **kwargs):
        super(SwinPytorchModel, self).__init__(model, model_name, *args, **kwargs)

    def forward_batch(self, images, output="logits"):
        assert type(images) is torch.Tensor
        assert output in self.OUTPUT_TYPES

        if output == "logits":
            return self.model(images)

        if output == "cls":
            raise NotImplementedError(f"Not implemented for {self.model_name}")

        if output == "features":
            raise NotImplementedError(f"Not implemented for {self.model_name}")

        raise NotImplementedError(f"Not implemented for {self.model_name}")


class ClipPytorchModel(PytorchModel):

    def __init__(self, model, model_name, *args, **kwargs):
        super(ClipPytorchModel, self).__init__(model, model_name, *args, **kwargs)
        self.zeroshot_weights = None

    def _get_zeroshot_weights(self, class_names, templates):
        with torch.no_grad():
            zeroshot_weights = []
            for class_name in tqdm(class_names):
                texts = [
                    template.format(class_name) for template in templates
                ]  # format with class
                texts = clip.tokenize(texts).cuda()  # tokenize
                class_embeddings = self.model.encode_text(
                    texts
                )  # embed with text encoder
                class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
                class_embedding = class_embeddings.mean(dim=0)
                class_embedding /= class_embedding.norm()
                zeroshot_weights.append(class_embedding)
            zeroshot_weights = torch.stack(zeroshot_weights, dim=1).cuda()

        return zeroshot_weights

    def forward_batch(self, images, output="logits"):
        if self.zeroshot_weights is None:
            self.zeroshot_weights = self._get_zeroshot_weights(
                imagenet_classes, imagenet_templates
            )
        assert type(images) is torch.Tensor
        assert output in self.OUTPUT_TYPES

        if output == "logits":
            with torch.no_grad():
                image_features = self.model.encode_image(images)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            return image_features @ self.zeroshot_weights

        if output == "cls":
            raise NotImplementedError(f"Not implemented for {self.model_name}")

        if output == "features":
            raise NotImplementedError(f"Not implemented for {self.model_name}")

        raise NotImplementedError(f"Not implemented for {self.model_name}")


class EfficientNetPytorchModel(PytorchModel):

    def __init__(self, model, model_name, *args, **kwargs):
        super(EfficientNetPytorchModel, self).__init__(
            model, model_name, *args, **kwargs
        )

    def forward_batch(self, images, output="logits"):
        assert type(images) is torch.Tensor
        assert output in self.OUTPUT_TYPES

        if output == "logits":
            return self.model(images)

        if output == "cls":
            x = self.model.forward_features(images)
            x = self.model.global_pool(x)
            return x.flatten(1)

        if output == "features":
            raise NotImplementedError(f"Not implemented for {self.model_name}")

        raise NotImplementedError("Output type not implemented")


class SwagPytorchModel(PytorchModel):

    def __init__(self, model, model_name, *args, **kwargs):
        super(SwagPytorchModel, self).__init__(model, model_name, *args, **kwargs)

    def forward_batch(self, images, output="logits"):
        assert type(images) is torch.Tensor
        assert output in self.OUTPUT_TYPES

        if output == "logits":
            return self.model(images)

        if output == "cls":
            n, c, h, w = images.shape
            p = self.model.patch_size
            n_h = h // p
            n_w = w // p

            # (n, c, h, w) -> (n, hidden_dim, n_h, n_w)
            x = self.model.conv_proj(images)
            # (n, hidden_dim, n_h, n_w) -> (n, hidden_dim, (n_h * n_w))
            x = x.reshape(n, self.model.hidden_dim, n_h * n_w)

            x = x.permute(2, 0, 1)

            batch_class_token = self.model.class_token.expand(-1, n, -1)
            x = torch.cat([batch_class_token, x], dim=0)

            x = self.model.encoder(x)
            x = x[0, :, :]
            return self.model.trunk_output(x)

        if output == "features":
            raise NotImplementedError(f"Not implemented for {self.model_name}")

        raise NotImplementedError(f"Not implemented for {self.model_name}")

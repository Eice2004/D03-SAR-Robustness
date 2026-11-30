"""联合训练增强，先加相干斑噪声，再施加单块遮挡。"""

from .occlusion import apply_occlusion
from .speckle_noise import apply_speckle_noise


def apply_joint_augmentation(image, *, noise_prob=1.0, looks=None,
                             occlusion_prob=1.0, area_ratio=0.10, fill_mode="mean"):
    noisy = apply_speckle_noise(image, p=noise_prob, L=looks)
    return apply_occlusion(noisy, area_ratio=area_ratio, prob=occlusion_prob,
                           patch_count=1, fill_mode=fill_mode)

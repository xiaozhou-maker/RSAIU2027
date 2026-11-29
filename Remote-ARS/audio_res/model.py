from torch import nn
from torch.nn import functional as F

from .models.audio_encoder import HubertAudioTokenEncoder
from .models.decoder import SegmentationDecoder
from .models.eupe_convnext import EUPEConvNeXtB


class AudioRES(nn.Module):
    """Segment a target image using its spoken referring expression."""

    def __init__(
        self, eupe_weights, hubert_model_path, pretrained=True, freeze_hubert=False,
        checkpoint_image_blocks=False,
    ):
        super().__init__()
        self.image_encoder = EUPEConvNeXtB(
            eupe_weights if pretrained else None, checkpoint_blocks=checkpoint_image_blocks,
        )
        self.audio_encoder = HubertAudioTokenEncoder(
            hubert_model_path, pretrained=pretrained, freeze_encoder=freeze_hubert
        )
        self.decoder = SegmentationDecoder(c4_dims=1024, factor=2, num_classes=2)

    def forward(self, image, audio_paths, return_audio_embeddings=False):
        if len(audio_paths) != image.shape[0] or any(not path for path in audio_paths):
            raise ValueError("Each image needs one audio path")
        audio = self.audio_encoder(audio_paths, image.device, return_embeddings=return_audio_embeddings)
        audio_tokens, audio_mask = audio[:2]
        features = self.image_encoder(image, audio_tokens, audio_mask)
        logits = self.decoder(*reversed(features))
        logits = F.interpolate(logits, size=image.shape[-2:], mode="bilinear", align_corners=True)
        if return_audio_embeddings:
            return logits, audio[2]
        return logits

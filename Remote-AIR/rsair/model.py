import math
import torch
from torch import nn
from torch.nn import functional as F
import open_clip
from transformers import HubertConfig, HubertModel

PROJECTION_KEYS = {"audio_projection.weight", "audio_projection.bias", "logit_scale"}


def read_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "model" in state:
        return state["model"]
    if "head" in state:
        return {f"audio_projection.{key}": value for key, value in state["head"].items()} | {
            "logit_scale": state["logit_scale"],
        }
    return state


class ProjectionHead(nn.Module):
    def __init__(self, cfg):
        super().__init__(); self.audio_projection = nn.Linear(768, 512)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / cfg['initial_temperature'])))
        self.cap = cfg['max_logit_scale']

    def forward(self, image, audio, mask=None):
        with torch.autocast('cuda', dtype=torch.bfloat16): z = self.audio_projection(audio)
        return image.detach(), F.normalize(z.float(), dim=-1), self.logit_scale.exp().clamp(max=self.cap)

class RetrievalModel(nn.Module):
    def __init__(self, cfg, pretrained=True):
        super().__init__()
        self.image_encoder, _, self.image_preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained=None)
        if pretrained:
            state = torch.load(cfg['remoteclip'], map_location='cpu', weights_only=True)
            self.image_encoder.load_state_dict(state.get('state_dict', state), strict=True)
            self.audio_encoder = HubertModel.from_pretrained(cfg['hubert'], local_files_only=True)
        else:
            self.audio_encoder = HubertModel(HubertConfig.from_pretrained(cfg['hubert'], local_files_only=True))
        assert not self.audio_encoder.config.do_stable_layer_norm
        self.audio_encoder.encoder.layers = nn.ModuleList(list(self.audio_encoder.encoder.layers)[:cfg['audio_layer']])
        self.audio_encoder.config.num_hidden_layers = cfg['audio_layer']
        self.audio_projection = nn.Linear(768, 512)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / cfg['initial_temperature'])))
        for module in [self.image_encoder, self.audio_encoder]: module.requires_grad_(False); module.eval()

    def audio_pool(self, audio, mask):
        with torch.autocast('cuda', dtype=torch.bfloat16): hidden = self.audio_encoder(audio, attention_mask=mask).last_hidden_state
        lengths = self.audio_encoder._get_feat_extract_output_lengths(mask.sum(-1))
        valid = (torch.arange(hidden.shape[1], device=hidden.device)[None] < lengths[:, None]).unsqueeze(-1)
        return (hidden.float() * valid).sum(1) / lengths[:, None]

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn
from torch.nn import functional as F

def gather_sizes(local_size, device, world_size):
    size_tensor = torch.tensor([local_size], device=device, dtype=torch.long)
    gathered = [torch.zeros_like(size_tensor) for _ in range(world_size)]
    dist.all_gather(gathered, size_tensor)
    return [int(x.item()) for x in gathered]

def pad_first_dimension(tensor, target_size):
    if tensor.shape[0] == target_size:
        return tensor
    padding = tensor.new_zeros(target_size - tensor.shape[0], *tensor.shape[1:])
    return torch.cat([tensor, padding], dim=0)

def ddp_global_contrastive_loss(ddp_model, images, audio, mask, device, rank, world_size, label_smoothing=0.2):
    (local_image, local_audio, scale) = ddp_model(images, audio, mask)
    local_size = local_image.shape[0]
    sizes = gather_sizes(local_size, device, world_size)
    max_size = max(sizes)
    global_size = sum(sizes)
    padded_image = pad_first_dimension(local_image.detach(), max_size)
    gathered_images = [torch.empty_like(padded_image) for _ in range(world_size)]
    dist.all_gather(gathered_images, padded_image)
    global_images = torch.cat([x[:n] for (x, n) in zip(gathered_images, sizes)], dim=0)
    padded_audio = pad_first_dimension(local_audio, max_size)
    gathered_audio = dist_nn.all_gather(padded_audio)
    global_audio = torch.cat([x[:n] for (x, n) in zip(gathered_audio, sizes)], dim=0)
    offset = sum(sizes[:rank])
    labels = torch.arange(local_size, device=device, dtype=torch.long) + offset
    logits_image = scale * (local_image @ global_audio.T)
    logits_audio = scale * (local_audio @ global_images.T)
    loss_image_sum = F.cross_entropy(logits_image, labels, reduction='sum', label_smoothing=label_smoothing)
    loss_audio_sum = F.cross_entropy(logits_audio, labels, reduction='sum', label_smoothing=label_smoothing)
    loss = (loss_image_sum + loss_audio_sum) * (0.5 * world_size / global_size)
    return (loss, loss_image_sum.detach(), loss_audio_sum.detach(), local_size, global_size)

def reduce_batch_loss_stats(loss_image_sum, loss_audio_sum, local_size, device, global_size):
    stats = torch.tensor([float(loss_image_sum.item()), float(loss_audio_sum.item()), float(local_size)], dtype=torch.float64, device=device)
    dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    total = float(stats[2].item())
    if int(total) != global_size:
        raise RuntimeError(f'全局 Batch 样本数不一致：{total} vs {global_size}')
    image_loss = float(stats[0].item() / total)
    audio_loss = float(stats[1].item() / total)
    return ((image_loss + audio_loss) / 2.0, image_loss, audio_loss)

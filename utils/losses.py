"""Loss functions for DCRNet.

Includes:
    - Online 3x3 morphological boundary extraction
    - Smooth Dice + clamped positive-weighted BCE boundary loss
    - Structure-weighted BCE + weighted IoU + differentiable E-loss
    - Progressive multi-scale deep supervision objective
"""

import torch
import torch.nn.functional as F


def morphological_edge(mask):
    """Parameter-free 3x3 morphological gradient boundary target."""
    return (
        F.max_pool2d(mask, kernel_size=3, stride=1, padding=1)
        + F.max_pool2d(-mask, kernel_size=3, stride=1, padding=1)
    ).clamp(0.0, 1.0)


def boundary_dice_loss(pred_logits, true_edges, smooth=1.0, max_pos_weight=5.0, bce_weight=0.5):
    """Smooth Dice + clamped positive-class-weighted BCE boundary loss."""
    true_edges = torch.clamp(true_edges, 0.0, 1.0)

    pred_probs = torch.sigmoid(pred_logits)
    intersection = (pred_probs * true_edges).sum(dim=(2, 3))
    union = pred_probs.sum(dim=(2, 3)) + true_edges.sum(dim=(2, 3))
    dice_loss = (1.0 - (2.0 * intersection + smooth) / (union + smooth)).mean()

    if bce_weight <= 0.0:
        return dice_loss

    pos_mask = (true_edges > 0.1).float()
    pos_weight = torch.clamp(
        (pos_mask.numel() - pos_mask.sum()) / (pos_mask.sum() + 1e-5),
        max=max_pos_weight,
    )
    bce_loss = F.binary_cross_entropy_with_logits(pred_logits, true_edges, pos_weight=pos_weight)
    return dice_loss + bce_weight * bce_loss


def hybrid_e_loss(pred, mask):
    """Joint structure-weighted BCE, weighted IoU, and differentiable E-loss."""
    mask = torch.clamp(mask, 0.0, 1.0)
    weit = 1.0 + 5.0 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)

    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction="none")
    wbce = ((weit * wbce).sum(dim=(2, 3)) + 1e-6) / (weit.sum(dim=(2, 3)) + 1e-6)

    pred_prob = torch.sigmoid(pred)
    phi_fm = pred_prob - pred_prob.mean(dim=(2, 3), keepdim=True)
    phi_gt = mask - mask.mean(dim=(2, 3), keepdim=True)
    efm = (2.0 * phi_fm * phi_gt + 1e-6) / (phi_fm * phi_fm + phi_gt * phi_gt + 1e-6)
    eloss = 1.0 - (((1.0 + efm) ** 2) / 4.0).mean(dim=(2, 3))

    inter = ((pred_prob * mask) * weit).sum(dim=(2, 3))
    union = ((pred_prob + mask) * weit).sum(dim=(2, 3))
    wiou = 1.0 - (inter + 1.0) / (union - inter + 1.0)

    return (wbce + eloss + wiou).mean()


def dcrnet_loss(outputs, gts, edge_weight=0.5, stage_weights=(0.3, 0.5, 0.75, 1.0)):
    """Compute total DCRNet loss (multi-scale segmentation + morphological boundary).

    Args:
        outputs: Tuple of (edge_logits, p1, p2, p3, p_final) at input resolution.
        gts: Ground-truth binary masks in [0, 1] of shape (B, 1, H, W).
        edge_weight (float): Weight lambda_edge for morphological boundary loss.
        stage_weights (tuple): Progressive weights (eta_1, eta_2, eta_3, eta_final).

    Returns:
        Tuple of (total_loss, seg_loss, edge_loss).
    """
    edge, out1, out2, out3, out4 = outputs
    gts_f = (gts.float() >= 0.5).float()

    w1, w2, w3, w4 = stage_weights
    seg_loss = (
        w4 * hybrid_e_loss(out4.float(), gts_f)
        + w3 * hybrid_e_loss(out3.float(), gts_f)
        + w2 * hybrid_e_loss(out2.float(), gts_f)
        + w1 * hybrid_e_loss(out1.float(), gts_f)
    )

    if edge is not None and edge.requires_grad and edge_weight > 0.0:
        gt_edge = morphological_edge(gts_f)
        edge_loss = boundary_dice_loss(edge.float(), gt_edge)
        total_loss = seg_loss + edge_weight * edge_loss
    else:
        edge_loss = torch.zeros((), device=gts.device)
        total_loss = seg_loss

    return total_loss, seg_loss, edge_loss

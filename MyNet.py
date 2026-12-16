"""DCRNet: Difference-Guided Contour Peeling and Semantic Residual Fusion Network
for Camouflaged Object Detection.

Modules:
    - OCE: Omni-scale Context Extractor
    - CGM: Contour Guidance Module
    - SRFM & BipolarSubspacePurifier: Semantic Residual Fusion Module
    - FullResCalibrationHead: Full-Resolution Calibration Head
    - DCRNet: Complete end-to-end network with PVTv2-B4 encoder
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from lib.pvtv2 import pvt_v2_b4


def resize_to(x, size):
    """Bilinearly resize feature map x to target spatial size (H, W)."""
    if x.shape[2:] == size:
        return x
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def pool_edge_to(edge_prob, size):
    """Parameter-free Soft-Peak Pooling preserving thin 1-pixel edges."""
    h, w = edge_prob.shape[2:]
    th, tw = size
    if (h, w) == (th, tw):
        return edge_prob
    bi = resize_to(edge_prob, size)
    if h == th * 2 and w == tw * 2:
        mx = F.max_pool2d(edge_prob, kernel_size=2, stride=2)
    elif h == th * 4 and w == tw * 4:
        mx = F.max_pool2d(edge_prob, kernel_size=4, stride=4)
    elif h > th and w > tw:
        mx = F.adaptive_max_pool2d(edge_prob, size)
    else:
        return bi
    return 0.5 * bi + 0.5 * mx


class BasicConv2d(nn.Module):
    """Standard Conv2d-BatchNorm-(ReLU) building block."""

    def __init__(
        self,
        in_channel,
        out_channel,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        relu=False,
    ):
        super().__init__()
        layers = [
            nn.Conv2d(
                in_channel,
                out_channel,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channel),
        ]
        if relu:
            layers.append(nn.ReLU(inplace=True))
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)


# ============================================================================
# Module 1: Omni-scale Context Extractor (OCE)
# ============================================================================

class OCE(nn.Module):
    """Omni-scale Context Extractor with residual-cascaded multi-scale branches,
    grouped Dynamic Scale Router (DSR), and 7x7 Spatial-Channel Gate (SC-Gate).
    """

    def __init__(self, dim_in, dim_out=96, dilation_rate=3, num_groups=4):
        super().__init__()
        assert dim_out % num_groups == 0
        self.num_groups = num_groups

        self.proj_in = BasicConv2d(dim_in, dim_out, kernel_size=1, relu=True)
        self.skip = (
            nn.Identity()
            if dim_in == dim_out
            else nn.Conv2d(dim_in, dim_out, kernel_size=1, bias=False)
        )

        # Residual-cascaded multi-scale and asymmetric strip branches
        self.b1 = BasicConv2d(dim_out, dim_out, kernel_size=1, relu=True)
        self.b2 = BasicConv2d(dim_out, dim_out, kernel_size=3, padding=1, relu=True)
        self.b3 = nn.Sequential(
            BasicConv2d(dim_out, dim_out, kernel_size=(1, 5), padding=(0, 2), relu=True),
            BasicConv2d(dim_out, dim_out, kernel_size=(5, 1), padding=(2, 0), relu=True),
        )
        self.b4 = BasicConv2d(
            dim_out, dim_out, kernel_size=3, padding=dilation_rate, dilation=dilation_rate, relu=True
        )
        gn_groups = 8 if dim_out % 8 == 0 else 4
        self.b5 = nn.Sequential(
            nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=False),
            nn.GroupNorm(gn_groups, dim_out),
            nn.ReLU(inplace=True),
        )

        # Grouped Dynamic Scale Router
        mid = max(32, dim_out // 2)
        self.router_local = BasicConv2d(dim_out, dim_out, kernel_size=3, padding=1, groups=dim_out, relu=True)
        self.router_global = nn.Sequential(
            nn.Conv2d(dim_out * 2, dim_out, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
        )
        self.scale_router = nn.Sequential(
            BasicConv2d(dim_out, mid, kernel_size=1, relu=True),
            nn.Conv2d(mid, num_groups * 5, kernel_size=1, bias=True),
        )

        # 7x7 Spatial-Channel Coupled Gate
        self.sc_gate = nn.Sequential(
            nn.Conv2d(dim_out, dim_out, kernel_size=7, padding=3, groups=dim_out, bias=False),
            nn.BatchNorm2d(dim_out),
            nn.Conv2d(dim_out, dim_out, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.fuse = BasicConv2d(dim_out, dim_out, kernel_size=3, padding=1, relu=True)

    def forward(self, x):
        u = self.proj_in(x)
        b, c, h, w = u.shape
        g = self.num_groups
        d = c // g

        u_mean = u.mean(dim=(2, 3), keepdim=True)
        u_std = u.float().var(dim=(2, 3), unbiased=False, keepdim=True).add(1e-5).sqrt().to(u.dtype)
        u_glb = self.router_global(torch.cat([u_mean, u_std], dim=1))

        route_logits = self.scale_router(self.router_local(u) + u_glb).view(b, g, 5, 1, h, w)
        weights = F.softmax(route_logits, dim=2)

        f1 = self.b1(u)
        f2 = self.b2(u)
        f3 = self.b3(u + f2)
        f4 = self.b4(u + f3)
        f5 = resize_to(self.b5(u_mean), (h, w))

        feats = torch.stack([f1, f2, f3, f4, f5], dim=1).view(b, 5, g, d, h, w).permute(0, 2, 1, 3, 4, 5)
        agg = (weights * feats).sum(dim=2).reshape(b, c, h, w)

        agg = agg * self.sc_gate(agg)
        return self.fuse(agg) + self.skip(x)


# ============================================================================
# Module 2: Contour Guidance Module (CGM)
# ============================================================================

class CGM(nn.Module):
    """Contour Guidance Module performing top-down progressive contour peeling
    constrained by a learned semantic envelope and confidence self-gating.
    """

    def __init__(self, channel=96):
        super().__init__()
        self.con1 = BasicConv2d(channel, channel, kernel_size=1, relu=True)
        self.con2 = BasicConv2d(channel, channel, kernel_size=1, relu=True)
        self.con3 = BasicConv2d(channel, channel, kernel_size=1, relu=True)
        self.con4 = BasicConv2d(channel, channel, kernel_size=1, relu=True)

        self.anchor_env = nn.Sequential(
            BasicConv2d(channel * 2, channel, kernel_size=3, padding=1, relu=True),
            nn.Conv2d(channel, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.env_gates = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(channel, channel, kernel_size=3, padding=1, groups=channel, bias=False),
                    nn.BatchNorm2d(channel),
                    nn.Conv2d(channel, channel, kernel_size=1, bias=True),
                    nn.Sigmoid(),
                )
                for _ in range(3)
            ]
        )

        self.smooth1 = BasicConv2d(channel, channel, kernel_size=3, padding=1, relu=True)
        self.smooth2 = BasicConv2d(channel, channel, kernel_size=3, padding=1, relu=True)
        self.smooth3 = BasicConv2d(channel, channel, kernel_size=3, padding=1, relu=True)

        self.aggr2 = BasicConv2d(channel * 2, channel, kernel_size=3, padding=1, relu=True)
        self.aggr3 = BasicConv2d(channel * 2, channel, kernel_size=3, padding=1, relu=True)
        self.aggr4 = BasicConv2d(channel * 2, channel, kernel_size=3, padding=1, relu=True)

        self.out_conv = nn.Sequential(
            BasicConv2d(channel, channel // 2, kernel_size=3, padding=1, relu=True),
            nn.Conv2d(channel // 2, 1, kernel_size=1),
        )

    def _peel_stage(self, prev_feat, curr_feat, smooth_conv, env_gate_layer, sem_env):
        tgt_hw = curr_feat.shape[2:]
        prev_up = smooth_conv(resize_to(prev_feat, tgt_hw))

        local_env = env_gate_layer(F.max_pool2d(prev_up, kernel_size=5, stride=1, padding=2))
        sem_band = F.max_pool2d(resize_to(sem_env, tgt_hw), kernel_size=3, stride=1, padding=1)
        env_gate = local_env * (0.4 + 0.6 * sem_band)

        return (prev_up * curr_feat) + env_gate * torch.abs(prev_up - curr_feat)

    def forward(self, x1, x2, x3, x4):
        f1, f2, f3, f4 = self.con1(x1), self.con2(x2), self.con3(x3), self.con4(x4)
        sem_env = self.anchor_env(torch.cat([resize_to(f1, f2.shape[2:]), f2], dim=1))

        edge2 = self._peel_stage(f1, f2, self.smooth1, self.env_gates[0], sem_env)
        edge3 = self._peel_stage(edge2, f3, self.smooth2, self.env_gates[1], sem_env)
        edge4 = self._peel_stage(edge3, f4, self.smooth3, self.env_gates[2], sem_env)

        aggr2 = self.aggr2(torch.cat([edge2, resize_to(f1, edge2.shape[2:])], dim=1))
        aggr3 = self.aggr3(torch.cat([edge3, resize_to(aggr2, edge3.shape[2:])], dim=1))
        edge_feat = self.aggr4(torch.cat([edge4, resize_to(aggr3, edge4.shape[2:])], dim=1))

        x_edge = self.out_conv(edge_feat)
        # Parameter-free confidence self-gating with stop-gradient decoupling
        edge_feat = edge_feat * (0.5 + 0.5 * torch.sigmoid(x_edge.detach()))
        return x_edge, edge_feat


# ============================================================================
# Module 3: Semantic Residual Fusion Module (SRFM) & BSP
# ============================================================================

class BipolarSubspacePurifier(nn.Module):
    """Multi-prototype Bipolar Subspace Purifier for foreground enhancement
    and background distractor subtraction.
    """

    def __init__(self, channels, num_groups=4, num_sub_protos=3):
        super().__init__()
        assert channels % num_groups == 0
        self.num_groups = num_groups
        self.num_sub_protos = num_sub_protos
        self.num_protos = 1 + num_sub_protos

        self.embed = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.val_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )

        self.sub_assign = nn.Conv2d(channels, num_sub_protos * 2, kernel_size=1, bias=True)
        nn.init.orthogonal_(self.sub_assign.weight)
        nn.init.zeros_(self.sub_assign.bias)

        self.sim_temp_delta = nn.Parameter(torch.zeros(1))
        self.recon_temp_delta = nn.Parameter(torch.zeros(1))
        self.gamma_fg_delta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma_bg_delta = nn.Parameter(torch.zeros(1, channels, 1, 1))

        self.out_refine = BasicConv2d(channels, channels, kernel_size=3, padding=1, relu=True)

    @staticmethod
    def _build_subspace_weights(w_region, assign_sub):
        w_global = w_region.flatten(2)
        w_subs = (assign_sub * w_region).flatten(2)
        w_all = torch.cat([w_global, w_subs], dim=1)
        return w_all / w_all.sum(dim=-1, keepdim=True).clamp(min=1e-4)

    def forward(self, x, w_fg, w_bg):
        b, c, h, w = x.shape
        n = h * w
        g, k, ks = self.num_groups, self.num_protos, self.num_sub_protos
        d = c // g
        orig_dtype = x.dtype

        w_fg_f, w_bg_f = w_fg.float(), w_bg.float()

        emb_f = self.embed(x).float()
        emb_c = emb_f - emb_f.mean(dim=(2, 3), keepdim=True)
        val_f = self.val_proj(x).float()

        sub_logits = self.sub_assign(emb_c.to(orig_dtype)).float()
        assign_fg = F.softmax(sub_logits[:, :ks], dim=1)
        assign_bg = F.softmax(sub_logits[:, ks:], dim=1)

        m_fg = self._build_subspace_weights(w_fg_f, assign_fg)
        m_bg = self._build_subspace_weights(w_bg_f, assign_bg)

        emb_flat = emb_c.flatten(2)
        val_flat = val_f.flatten(2)

        e_fg = torch.bmm(m_fg, emb_flat.transpose(1, 2))
        e_bg = torch.bmm(m_bg, emb_flat.transpose(1, 2))
        v_fg = torch.bmm(m_fg, val_flat.transpose(1, 2))
        v_bg = torch.bmm(m_bg, val_flat.transpose(1, 2))

        emb_g = F.normalize(emb_flat.view(b, g, d, n), dim=2, eps=1e-5)
        fg_g = F.normalize(e_fg.view(b, k, g, d).permute(0, 2, 1, 3), dim=3, eps=1e-5)
        bg_g = F.normalize(e_bg.view(b, k, g, d).permute(0, 2, 1, 3), dim=3, eps=1e-5)

        sim_fg_all = torch.matmul(fg_g, emb_g)
        sim_bg_all = torch.matmul(bg_g, emb_g)

        sim_fg_max = sim_fg_all.amax(dim=2).view(b, g, h, w)
        sim_bg_max = sim_bg_all.amax(dim=2).view(b, g, h, w)
        sim_temp = (2.5 + self.sim_temp_delta.float()).clamp(min=0.5, max=10.0)
        sim_margin = (sim_fg_max - sim_bg_max) * sim_temp

        alpha = torch.sigmoid(sim_margin).unsqueeze(2).expand(b, g, d, h, w).reshape(b, c, h, w)

        recon_temp = (4.0 + self.recon_temp_delta.float()).clamp(min=0.5, max=16.0)
        attn_fg = F.softmax(sim_fg_all * recon_temp, dim=2)
        attn_bg = F.softmax(sim_bg_all * recon_temp, dim=2)

        v_fg_g = v_fg.view(b, k, g, d).permute(0, 2, 3, 1)
        v_bg_g = v_bg.view(b, k, g, d).permute(0, 2, 3, 1)

        recon_fg = torch.matmul(v_fg_g, attn_fg).reshape(b, c, h, w)
        recon_bg = torch.matmul(v_bg_g, attn_bg).reshape(b, c, h, w)

        pos_scale = F.softplus(self.gamma_fg_delta.float() - 2.2)
        neg_scale = F.softplus(self.gamma_bg_delta.float() - 2.2)
        bg_conf = (1.0 - alpha) * (1.0 - 0.5 * w_fg_f.clamp(0.0, 1.0))

        f_purified = (
            x.float()
            + pos_scale * (alpha * recon_fg)
            - neg_scale * (bg_conf * recon_bg)
        ).to(orig_dtype)

        return self.out_refine(f_purified)


class SRFM(nn.Module):
    """Two-stage Semantic Residual Fusion Module combining contour-protected
    multiplicative gating and Bipolar Subspace Purification.
    """

    def __init__(self, in_channel, out_channel, num_groups=4, num_sub_protos=3):
        super().__init__()
        self.sem_gate = nn.Sequential(
            nn.Conv2d(in_channel, in_channel, kernel_size=3, padding=1, groups=in_channel, bias=False),
            nn.BatchNorm2d(in_channel),
            nn.Conv2d(in_channel, in_channel, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.edge_protect_gate = nn.Sequential(
            nn.Conv2d(in_channel + 1, in_channel, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channel),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channel, in_channel, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.pre_fuse = nn.Sequential(
            BasicConv2d(in_channel * 3, out_channel, kernel_size=3, padding=1, relu=True),
            BasicConv2d(out_channel, out_channel, kernel_size=3, padding=1, relu=True),
        )
        self.purifier = BipolarSubspacePurifier(
            out_channel, num_groups=num_groups, num_sub_protos=num_sub_protos
        )
        self.pred = nn.Sequential(
            BasicConv2d(out_channel, out_channel // 2, kernel_size=3, padding=1, relu=True),
            nn.Conv2d(out_channel // 2, 1, kernel_size=1),
        )

    def forward(self, current_feat, prev_feat, prev_mask_logits, edge_prob, edge_feat):
        tgt_hw = current_feat.shape[2:]
        prev_up = resize_to(prev_feat, tgt_hw)
        edge_p_up = pool_edge_to(edge_prob.detach(), tgt_hw)
        edge_f_up = resize_to(edge_feat, tgt_hw)

        # Step 1: Contour-protected semantic gating (M_keep in (0, 1))
        g_fg = self.sem_gate(prev_up)
        g_edge = self.edge_protect_gate(torch.cat([edge_f_up, edge_p_up], dim=1))
        m_keep = 1.0 - (1.0 - g_fg) * (1.0 - g_edge)
        f0 = self.pre_fuse(torch.cat([current_feat * m_keep, prev_up, edge_f_up], dim=1))

        # Step 2: Bipolar subspace purification with peak-normalized priors
        p = resize_to(torch.sigmoid(prev_mask_logits.detach()), tgt_hw)
        p_norm = (p / p.amax(dim=(2, 3), keepdim=True).clamp(min=0.25)).clamp(0.0, 1.0)
        w_fg = 0.5 * (p * p) + 0.5 * (p_norm * p_norm)
        w_bg = (1.0 - p) * (1.0 - p)
        f_out = self.purifier(f0, w_fg, w_bg)

        pred = self.pred(f_out)
        return f_out, pred


# ============================================================================
# Module 4: Full-Resolution Calibration Head (FRC)
# ============================================================================

class FullResCalibrationHead(nn.Module):
    """Lightweight Full-Resolution Calibration Head refining upsampled predictions
    using boundary probabilities, compressed decoder features, and 9x9 local RGB contrast.
    """

    def __init__(self, channel=96, mid_ch=24):
        super().__init__()
        self.feat_proj = nn.Sequential(
            nn.Conv2d(channel, 8, kernel_size=1, bias=False),
            nn.BatchNorm2d(8),
            nn.GELU(),
        )
        self.calib = nn.Sequential(
            nn.Conv2d(13, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.GELU(),
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.GELU(),
            nn.Conv2d(mid_ch, 1, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.calib[-1].weight)
        nn.init.zeros_(self.calib[-1].bias)

    def forward(self, pred_raw, f_out, raw_img, edge_prob):
        full_hw = raw_img.shape[2:]
        pred_up = resize_to(pred_raw, full_hw)
        edge_up = resize_to(edge_prob.detach(), full_hw)
        feat_up = resize_to(self.feat_proj(f_out), full_hw)
        rgb_local = raw_img - F.avg_pool2d(raw_img, kernel_size=9, stride=1, padding=4)
        return pred_up + self.calib(torch.cat([pred_up, edge_up, feat_up, rgb_local], dim=1))


# ============================================================================
# Complete Network: DCRNet (PVTv2-B4)
# ============================================================================

class DCRNet(nn.Module):
    """Difference-Guided Contour Peeling and Semantic Residual Fusion Network (DCRNet).

    Args:
        channel (int): Unified decoder channel width C (default: 96).
        pretrained (bool): Whether to load ImageNet-1K pretrained PVTv2-B4 weights.
        pretrained_path (str, optional): Local path to pvt_v2_b4.pth.
        drop_path_rate (float): Stochastic depth rate for PVTv2-B4 encoder.
    """

    def __init__(self, channel=96, pretrained=True, pretrained_path=None, drop_path_rate=0.1):
        super().__init__()
        self.channel = channel
        self.context_encoder = pvt_v2_b4(
            pretrained=pretrained,
            pretrained_path=pretrained_path,
            drop_path_rate=drop_path_rate,
        )

        self.reduce1 = OCE(dim_in=512, dim_out=channel, dilation_rate=2)
        self.reduce2 = OCE(dim_in=320, dim_out=channel, dilation_rate=3)
        self.reduce3 = OCE(dim_in=128, dim_out=channel, dilation_rate=4)
        self.reduce4 = OCE(dim_in=64, dim_out=channel, dilation_rate=5)

        self.cgm = CGM(channel)

        self.anchor_head = nn.Sequential(
            BasicConv2d(channel, channel, kernel_size=3, padding=1, relu=True),
            nn.Conv2d(channel, 1, kernel_size=1),
        )

        self.decoder2 = SRFM(channel, channel, num_groups=4, num_sub_protos=3)
        self.decoder3 = SRFM(channel, channel, num_groups=4, num_sub_protos=3)
        self.decoder4 = SRFM(channel, channel, num_groups=4, num_sub_protos=3)

        self.frc = FullResCalibrationHead(channel, mid_ch=24)

    def _extract_backbone(self, x):
        endpoints = self.context_encoder.extract_endpoints(x)
        return (
            endpoints["reduction_2"],
            endpoints["reduction_3"],
            endpoints["reduction_4"],
            endpoints["reduction_5"],
        )

    def forward(self, x):
        img_size = x.shape[2:]
        x4, x3, x2, x1 = self._extract_backbone(x)

        xr1 = self.reduce1(x1)
        xr2 = self.reduce2(x2)
        xr3 = self.reduce3(x3)
        xr4 = self.reduce4(x4)

        x_edge, edge_feat = self.cgm(xr1, xr2, xr3, xr4)
        edge_prob = torch.sigmoid(x_edge)

        y1 = self.anchor_head(xr1)
        f2, y2 = self.decoder2(xr2, xr1, y1, edge_prob, edge_feat)
        f3, y3 = self.decoder3(xr3, f2, y2, edge_prob, edge_feat)
        f4, y4 = self.decoder4(xr4, f3, y3, edge_prob, edge_feat)

        y4 = self.frc(y4, f4, x, edge_prob)

        return (
            resize_to(x_edge, img_size),
            resize_to(y1, img_size),
            resize_to(y2, img_size),
            resize_to(y3, img_size),
            resize_to(y4, img_size),
        )

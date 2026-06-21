"""AudioVAE in MLX: encoder/decoder around the Qwen2 trunk + ISTFT head.

Mirrors audio_tokenizer/{modeling_audio_vae,vae_modules}.py for the config in
this project (semantic_module=None, patch_size=4). The Qwen2 trunk is reused
from models/qwen2.py. The final spectrogram -> waveform step is delegated to
the numpy ISTFT bridge (bridge/istft.py).

Note: the backbone config has use_sliding_window=True (window=64). Decode chunks
are small (a few frames), so plain causal attention matches within a chunk. A
sliding-window mask would only be needed for sequences longer than 64 frames.
"""

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_ming.models.qwen2 import Qwen2Model


def linear_upsample(x, scale_factor, align_corners=False):
    """Match torch nn.Upsample(mode='linear', align_corners=False).

    x: (B, C, L) -> (B, C, L*scale_factor). Implemented in numpy on the time
    axis; called on small tensors during decode.
    """
    x_np = np.array(x.astype(mx.float32), copy=False)
    B, C, L = x_np.shape
    out_len = L * scale_factor
    # align_corners=False sampling grid (PyTorch convention)
    out_idx = np.arange(out_len, dtype=np.float64)
    src = (out_idx + 0.5) / scale_factor - 0.5
    src = np.clip(src, 0, L - 1)
    left = np.floor(src).astype(np.int64)
    right = np.minimum(left + 1, L - 1)
    frac = (src - left).astype(np.float32)
    out = x_np[:, :, left] * (1 - frac) + x_np[:, :, right] * frac
    return mx.array(out.astype(np.float32))


class Encoder(nn.Module):
    def __init__(self, backbone_cfg, input_dim=882, hop_size=320, latent_dim=64,
                 patch_size=4):
        super().__init__()
        self.input_dim = input_dim
        self.hop_size = hop_size
        self.latent_dim = latent_dim
        self.patch_size = patch_size
        self.fc1 = nn.Linear(input_dim, backbone_cfg["hidden_size"], bias=False)
        self.fc2 = nn.Linear(backbone_cfg["hidden_size"], backbone_cfg["hidden_size"])
        self.fc3 = nn.Linear(backbone_cfg["hidden_size"], latent_dim * 2)
        self.norm = nn.LayerNorm(backbone_cfg["hidden_size"])
        self.encoder = Qwen2Model(backbone_cfg)
        if patch_size != -1:
            agg_cfg = dict(backbone_cfg)
            agg_cfg["num_hidden_layers"] = 4
            self.aggregator = Qwen2Model(agg_cfg)
            self.cls_embed = mx.zeros((1, 1, backbone_cfg["hidden_size"]))

    def get_frames(self, x):
        # x: (B, T_wav) -> (B, num_frames, input_dim) via unfold(size, step)
        B, Lw = x.shape
        num_frames = (Lw + self.hop_size - 1) // self.hop_size
        expected = (num_frames - 1) * self.hop_size + self.input_dim
        pad = expected - Lw
        if pad > 0:
            x = mx.concatenate([x, mx.zeros((B, pad))], axis=1)
        frames = mx.stack(
            [x[:, i * self.hop_size : i * self.hop_size + self.input_dim] for i in range(num_frames)],
            axis=1,
        )
        return frames

    def pad_patch_insert_cls(self, x):
        bsz, num_frame, dim = x.shape
        r = num_frame % self.patch_size
        pad_num = (self.patch_size - r) if r else 0
        if pad_num:
            x = mx.concatenate([x, mx.zeros((bsz, pad_num, dim))], axis=1)
        x = x.reshape(-1, self.patch_size, dim)
        cls = mx.broadcast_to(self.cls_embed, (x.shape[0], 1, dim))
        x = mx.concatenate([x, cls], axis=1)
        x = x.reshape(bsz, -1, dim)
        return x

    def __call__(self, waveform):
        x = self.get_frames(waveform)
        x = self.fc1(x)
        x = self.fc2(x)
        x, _ = self.encoder(inputs_embeds=x)
        if self.patch_size != -1:
            x = self.pad_patch_insert_cls(x)
            x, _ = self.aggregator(inputs_embeds=x)
            bsz = waveform.shape[0]
            dim = x.shape[-1]
            x = x.reshape(-1, self.patch_size + 1, dim)
            x = x[:, -1:, :].reshape(bsz, -1, dim)
        x = self.fc3(x)
        return x


class Decoder(nn.Module):
    def __init__(self, backbone_cfg, output_dim=882, latent_dim=64, patch_size=4):
        super().__init__()
        self.output_dim = output_dim
        self.latent_dim = latent_dim
        self.patch_size = patch_size
        self.hop_length = output_dim
        self.n_fft = output_dim * 4
        self.fc1 = nn.Linear(latent_dim, backbone_cfg["hidden_size"])
        self.decoder = Qwen2Model(backbone_cfg)
        # ISTFT head: only the linear projection lives in MLX; the irfft+OLA
        # reconstruction runs in the numpy bridge.
        self.head_out = nn.Linear(backbone_cfg["hidden_size"], self.n_fft + 2)

    def project_spectrogram(self, latent, upsample=True):
        """latent (B, T, latent_dim) -> (mag, phase) numpy arrays (B, N, T').

        Mirrors the MLX-side of ISTFTHead.forward up to the complex spectrogram.
        """
        x = self.fc1(latent)
        if self.patch_size != -1 and upsample:
            x = linear_upsample(x.transpose(0, 2, 1), self.patch_size).transpose(0, 2, 1)
        x, _ = self.decoder(inputs_embeds=x)
        x_pred = self.head_out(x)  # (B, T', n_fft+2)
        x_pred = x_pred.transpose(0, 2, 1)  # (B, n_fft+2, T')
        n = (self.n_fft + 2) // 2
        mag = mx.exp(x_pred[:, :n, :])
        mag = mx.clip(mag, a_min=None, a_max=1e2)
        phase = x_pred[:, n:, :]
        return mag, phase


class AudioVAE(nn.Module):
    """Encoder + Decoder. Reconstruction tail delegated to bridge/istft."""

    def __init__(self, atc):
        super().__init__()
        enc_bb = atc["enc_kwargs"]["backbone"]
        dec_bb = atc["dec_kwargs"]["backbone"]
        patch = atc["patch_size"]
        self.encoder = Encoder(
            enc_bb, input_dim=atc["enc_kwargs"]["input_dim"],
            hop_size=atc["enc_kwargs"].get("hop_size", 320),
            latent_dim=atc["enc_kwargs"]["latent_dim"], patch_size=patch,
        )
        self.decoder = Decoder(
            dec_bb, output_dim=atc["dec_kwargs"]["output_dim"],
            latent_dim=atc["dec_kwargs"]["latent_dim"], patch_size=patch,
        )
        self.input_dim = atc["enc_kwargs"]["input_dim"]
        self.latent_dim = atc["enc_kwargs"]["latent_dim"]
        self.patch_size = patch

    def encode_latent(self, waveform, noise=None):
        """Encode prompt waveform to acoustic latents.

        Mirrors AudioVAE.encode_latent: encoder -> Oobleck diagonal Gaussian
        sample -> transpose back to (B, T, latent_dim). `noise` is optional for
        deterministic tests; normal sampling matches the torch inference path.
        """
        frame_num = mx.ceil(mx.array([waveform.shape[1]], dtype=mx.float32) / self.input_dim).astype(mx.int32)
        if self.patch_size != -1:
            frame_num = mx.ceil(frame_num.astype(mx.float32) / self.patch_size).astype(mx.int32)
        h = self.encoder(waveform).transpose(0, 2, 1)
        mean, scale = mx.split(h, 2, axis=1)
        std = nn.softplus(scale) + 1e-4
        if noise is None:
            noise = mx.random.normal(mean.shape, dtype=mean.dtype)
        latent = mean + std * noise
        return latent.transpose(0, 2, 1), frame_num

    def decode_full(self, latent):
        """Non-streaming decode of a full latent sequence -> waveform (np 1-D).

        Equivalent to the original generate()'s non-streaming path: project the
        whole sequence to a spectrogram, then run the numpy ISTFT bridge once.
        """
        from mlx_ming.bridge.istft import ISTFT

        mag, phase = self.decoder.project_spectrogram(latent)
        mag = np.array(mag.astype(mx.float32), copy=False)
        phase = np.array(phase.astype(mx.float32), copy=False)
        spec = mag * (np.cos(phase) + 1j * np.sin(phase))
        istft = ISTFT(n_fft=self.decoder.n_fft, hop_length=self.decoder.hop_length,
                      win_length=self.decoder.n_fft, padding="same")
        wav, _, _ = istft(spec, streaming=False)
        return wav.squeeze()

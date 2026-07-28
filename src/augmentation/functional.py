# Taken from selfEEG's source code and simplified

from __future__ import annotations

import math
import random
from typing import List, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F

__all__ = [
    "add_band_noise",
    "add_gaussian_noise",
    "add_noise_SNR",
    "channel_dropout",
    "crop_and_resize",
    "flip_horizontal",
    "flip_vertical",
    "identity",
    "masking",
    "moving_avg",
    "permutation_signal",
    "phase_swap",
    "random_FT_phase",
    "scaling",
    "shift_frequency",
    "shift_horizontal",
    "shift_vertical",
    "warp_signal",
]


# ----- SHIFTS AND FLIPS -------
def identity(x: torch.Tensor) -> torch.Tensor:
    return x


def shift_vertical(x: torch.Tensor, value: float) -> torch.Tensor:
    x_shift = x + value
    return x_shift


def shift_horizontal(
    x: torch.Tensor,
    shift_time: float,
    Fs: float,
    forward: bool = None,
    random_shift: bool = False,
    batch_equal: bool = True,
) -> torch.Tensor:
    """
    Shift a time-series tensor along its last (temporal) dimension.

    The last dimension of `x` is assumed to represent time (e.g., EMG samples).
    The signal is shifted and zero-padded at the boundaries. The output shape
    is identical to the input.

    Parameters
    ----------
    x : torch.Tensor
        Input tensor of shape [..., time].

    shift_time : float
        Maximum shift in seconds.

    Fs : float
        Sampling frequency in Hz (used to convert seconds to samples).

    forward : bool, optional
        Shift direction: True (forward/right), False (backward/left).
        If None, the direction is randomly selected. Default is None.

    random_shift : bool, optional
        If True, the shift magnitude is sampled uniformly from
        [0, shift_time]. Otherwise, the shift equals `shift_time`.
        Default is False.

    batch_equal : bool, optional
        If True, the same shift is applied to all batch elements.
        If False, shifts may differ across samples (when randomness is used).
        Default is True.

    Returns
    -------
    torch.Tensor
        Shifted tensor with the same shape as `x`.
    """

    if shift_time < 0:
        raise ValueError(
            "shift time must be a positive value. "
            "To shift backward set forward to False"
        )
    Ndim = len(x.shape)
    x_shift = torch.clone(x)
    if not (batch_equal):
        if not (random_shift or (forward is None)):
            print("set batch equal to true")
            batch_equal = True

    if batch_equal or Ndim < 3:
        if forward is None:
            forward = bool(random.getrandbits(1))

        if random_shift:
            shift = random.randint(1, int(shift_time * Fs))
        else:
            shift = int(shift_time * Fs)

        if forward:
            x_shift[..., :shift] = 0
            x_shift[..., shift:] = x[..., :-shift]
        else:
            x_shift[..., :-shift] = x[..., shift:]
            x_shift[..., -shift:] = 0
    else:
        for i in range(x_shift.shape[0]):
            x_shift[i] = shift_horizontal(
                x[i],
                shift_time=shift_time,
                Fs=Fs,
                forward=forward,
                random_shift=random_shift,
                batch_equal=batch_equal,
            )
    return x_shift


def _UnitStep(x):
    N = x.shape[-1]
    h = torch.zeros_like(x, device=x.device)
    if N % 2 == 0:
        h[..., 0] = h[..., N // 2] = 1
        h[..., 1 : N // 2] = 2
    else:
        h[..., 0] = 1
        h[..., 1 : (N + 1) // 2] = 2
    return h


def torch_hilbert(x, h: torch.Tensor = None):
    if torch.is_complex(x):
        raise ValueError("x must be real tensor.")

    N = x.shape[-1]
    f = torch.fft.fft(x, N, dim=-1)
    if h is None:
        h = torch.zeros_like(f, device=x.device)
        if N % 2 == 0:
            h[..., 0] = h[..., N // 2] = 1
            h[..., 1 : N // 2] = 2
        else:
            h[..., 0] = 1
            h[..., 1 : (N + 1) // 2] = 2
    Xa = torch.fft.ifft(f * h, dim=-1)
    return Xa


def _shift_frequency(
    x: torch.Tensor,
    shift_freq: float,
    Fs: float,
    forward: bool = None,
    random_shift: bool = False,
    batch_equal: bool = True,
    t=None,
    h=None,
) -> torch.Tensor:
    if shift_freq < 0:
        raise ValueError(
            "shift freq must be a positive value. To shift backward set forward to False"
        )
    Ndim = len(x.shape)
    x_shift = torch.clone(x)
    if not (batch_equal):
        if not (random_shift or (forward is None)):
            print("set batch equal to true")
            batch_equal = True

    if batch_equal or Ndim < 3:
        shift = shift_freq
        if forward is None:
            forward = bool(random.getrandbits(1))
        if random_shift:
            shift = np.random.uniform(-shift_freq, shift_freq)
        if not (forward) and shift > 0:
            shift = -shift

        if t is None:
            T = x.shape[-1] / Fs
            t = torch.linspace(0, T - (1 / Fs), int(Fs * T), device=x.device)

        Xa = torch_hilbert(x) if h is None else torch_hilbert(x, h)
        x_shift = torch.real(Xa * torch.exp(1j * 2 * math.pi * shift * t))

    else:
        for i in range(x_shift.shape[0]):
            x_shift[i] = _shift_frequency(
                x[i],
                shift_freq=shift_freq,
                Fs=Fs,
                forward=forward,
                random_shift=random_shift,
                batch_equal=batch_equal,
                t=t,
                h=h[i] if h is not None else None,
            )
    return x_shift


def shift_frequency(
    x: torch.Tensor,
    shift_freq: float,
    Fs: float,
    forward: bool = None,
    random_shift: bool = False,
    batch_equal: bool = True,
) -> torch.Tensor:
    """
    Shift the frequency content of a signal tensor.
    
    The transformation is applied in the frequency domain.
    The output tensor has the same shape as the input.
    
    Parameters
    ----------
    x : torch.Tensor
        Input tensor of shape [..., channels, samples].
    
    shift_freq : float
        Maximum frequency shift in Hz (must be positive).
    
    Fs : float
        Sampling frequency in Hz.
    
    forward : bool, optional
        Shift direction: True (positive shift), False (negative shift).
        If None, the direction is randomly selected. Default is None.
    
    random_shift : bool, optional
        If True, the shift is sampled uniformly from
        [-shift_freq, shift_freq]. Otherwise, the shift magnitude
        equals `shift_freq`. Default is False.
    
    batch_equal : bool, optional
        If True, the same shift is applied to all batch elements.
        If False, shifts may differ across samples (when randomness is used).
        Default is True.
    
    Returns
    -------
    torch.Tensor
        Frequency-shifted tensor with the same shape as `x`.
    """
    T = x.shape[-1] / Fs
    t = torch.linspace(0, T - (1 / Fs), int(Fs * T), device=x.device)
    h = _UnitStep(x)
    return _shift_frequency(x, shift_freq, Fs, forward, random_shift, batch_equal, t, h)


def phase_swap(x: torch.Tensor) -> torch.Tensor:
    """
    Apply phase swap augmentation in the frequency domain.
    
    This augmentation recombines amplitude and phase components from
    different EMG samples. For randomly selected pairs, the Fourier
    transform is used to extract amplitude and phase; new samples are
    generated by combining the amplitude of one signal with the phase
    of another, followed by inverse transformation (see [phaseswap]_).
    
    Parameters
    ----------
    x : torch.Tensor
        Input tensor of shape [batch, channels, samples].
    
    Returns
    -------
    torch.Tensor
        Augmented tensor with the same shape as `x`.
    
    Notes
    -----
    Class labels are ignored when pairing samples.
    """

    Ndim = len(x.shape)
    if Ndim != 3:
        raise ValueError("x must be a 3-dimensional array or tensor")

    N = x.shape[0]
    
    # Compute fft, module and phase
    xfft = torch.fft.fft(x)
    amplitude = xfft.abs()
    phase = xfft.angle()
    x_aug = torch.clone(xfft)

    # Random shuffle indeces
    idx_shuffle = torch.randperm(N).to(device=x.device)
    idx_shuffle_1 = idx_shuffle[: (N // 2)]
    idx_shuffle_2 = idx_shuffle[(N // 2) : (N // 2) * 2]

    # Apply phase swap
    x_aug[idx_shuffle_1] = amplitude[idx_shuffle_1] * torch.exp(1j * phase[idx_shuffle_2])
    x_aug[idx_shuffle_2] = amplitude[idx_shuffle_2] * torch.exp(1j * phase[idx_shuffle_1])

    # Reconstruct the signal
    x_aug = (torch.fft.ifft(x_aug)).real.to(device=x.device)
    return x_aug


def flip_vertical(x: torch.Tensor) -> torch.Tensor:
    x_flip = x * (-1)
    return x_flip


def flip_horizontal(x: torch.Tensor) -> torch.Tensor:
    x_flip = torch.flip(x, [len(x.shape) - 1])
    return x_flip


def add_gaussian_noise(
    x: torch.Tensor, std: float = 1.0, mean: float = 0.0, get_noise: bool = False
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Add Gaussian noise to a tensor.
    
    Noise is sampled from a normal distribution with standard deviation
    `std` and mean `mean`. If `mean` ≠ 0, the noise is no longer zero-mean
    and therefore not strictly white.
    
    Parameters
    ----------
    x : torch.Tensor
        Input tensor.
    
    std : float, optional
        Standard deviation of the Gaussian distribution.
        Default is 1.
    
    mean : float, optional
        Mean of the Gaussian noise (vertical shift).
        Default is 0.
    
    get_noise : bool, optional
        If True, also return the generated noise.
        Default is False.
    
    Returns
    -------
    torch.Tensor
        Noisy tensor with the same shape as `x`.
    
    torch.Tensor, optional
        Generated noise (only if `get_noise=True`).
    """
    noise = mean + std * torch.randn(*x.shape, device=x.device)
    x_noise = x + noise
    if get_noise:
        return x_noise, noise
    else:
        return x_noise


def add_noise_SNR(
    x: torch.Tensor, target_snr: float = 5.0, get_noise: bool = False
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Adjust a tensor to achieve a target SNR by adding noise.
    
    The function adds noise to scale the signal-to-noise ratio (SNR) of `x`
    to `target_snr`. Existing noise in the signal is accounted for; see [snr1]_ 
    for details.
    
    Parameters
    ----------
    x : torch.Tensor
        Input tensor.
    
    target_snr : float, optional
        Desired SNR. Default is 5.
    
    get_noise : bool, optional
        If True, also return the generated noise. Default is False.
    
    Returns
    -------
    torch.Tensor
        Tensor with adjusted SNR, same shape as `x`.
    
    torch.Tensor, optional
        Generated noise (only if `get_noise=True`).
    """

    N = len(x.shape)
    if N == 1:
        axis = 0
        new_size = (x.shape[-1],)
    elif N == 2:
        axis = 1
        new_size = (1, x.shape[-1])
    else:
        axis = -1
        new_size = (*x.shape[0:-2], 1, x.shape[-1])

    # get signal power. Not exactly true since we have an already noised signal
    factor = 10 ** (-target_snr / 20)
    
    xpow = torch.pow(x, 2)
    xpow = torch.mean(xpow, axis, keepdim=True)
    xpow = torch.sqrt(xpow)
    
    noise = torch.randn(size=new_size).to(device=x.device)
    noise = factor * noise
    noise = xpow * noise
    x_noise = x + noise

    if get_noise:
        return x_noise, noise
    else:
        return x_noise


def add_band_noise(
    x: torch.Tensor,
    bandwidth: list[tuple[float, float], float],
    samplerate: float = 256,
    noise_range: float or list[float, float] = None,
    std: float = None,
    get_noise: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Add noise restricted to specific frequency bands.
    
    Generates noise whose spectrum is nonzero only in the specified `bandwidths`.
    By default, the noise has the same standard deviation as `x`, but it can be
    rescaled via `noise_range` or `std`.
    
    Parameters
    ----------
    x : torch.Tensor
        Input tensor.
    
    bandwidth : list
        Frequency components to include in the noise. Each element can be:
            - scalar → single frequency component
            - tuple of two scalars → frequency band (start, end)
    
    samplerate : float, optional
        Sampling rate in Hz. Default is 256.
    
    noise_range : float or list, optional
        Target value range of the noise. Single scalar → [-range, range],
        two-element list → [min, max]. Overrides `std` if provided. Default is None.
    
    std : float, optional
        Target standard deviation of the noise (ignored if `noise_range` is set). Default is None.
    
    get_noise : bool, optional
        If True, also return the generated noise. Default is False.
    
    Returns
    -------
    torch.Tensor
        Tensor with band-limited noise added, same shape as `x`.
    
    torch.Tensor, optional
        Generated noise (only if `get_noise=True`).
    """

    # converting to list if single string or integer is given
    if not (isinstance(bandwidth, list)):
        bandwidth = [bandwidth]
    if noise_range != None:
        if isinstance(noise_range, list):
            if len(noise_range) == 2:
                noise_range.sort()
            else:
                raise ValueError("if given as a list, noise_range must be of length 2")
        else:
            if noise_range > 0:
                noise_range = [-noise_range, noise_range]
            else:
                noise_range = [noise_range, -noise_range]

    # transform all elements in 2 floats tuple
    for i in range(len(bandwidth)):
        # change single frequency call to tuple
        if np.isscalar(bandwidth[i]):
            bandwidth[i] = (bandwidth[i], bandwidth[i])

    N = len(bandwidth)
    samples = x.shape[-1]
    device = "cpu" if x.device.type == "mps" else x.device
    
    f = torch.zeros(samples, dtype=torch.complex64, device=device)
    for i in range(N):
        start = int(bandwidth[i][0] * samples / samplerate)
        end = int(bandwidth[i][1] * samples / samplerate + 1)
        f[start:end] = 1
    
    Np = (samples - 1) // 2
    phases = torch.rand(Np, device=device)
    phases = phases * 2 * math.pi
    phases = torch.cos(phases) + 1j * torch.sin(phases)
    f[1 : Np + 1] *= phases
    f[-Np:] = torch.flip(torch.conj(f[1 : Np + 1]), [0])
    noise = torch.fft.ifft(f).real
    if x.device.type == "mps":
        noise = noise.to(device="mps")
    
    if noise_range == None:
        if std != None:
            G = std / torch.std(noise)
        else:
            G = torch.std(x) / torch.std(noise)
        noise *= G
    else:
        max_noise = torch.max(noise)
        min_noise = torch.min(noise)
        range_noise = max_noise - min_noise
        target_range = noise_range[1] - noise_range[0]
        noise = ((noise - min_noise) / range_noise) * (target_range)
        noise = noise + noise_range[0]
    x_noise = x + noise

    if get_noise:
        return x_noise, noise
    else:
        return x_noise


def scaling(x: torch.Tensor, value: float = None, batch_equal: bool = True) -> torch.Tensor:
    """
    Rescale a tensor by a specified or random amplitude.
    
    The last two dimensions of `x` are assumed to represent
    (channels, samples). The output tensor has the same shape as input.
    
    Parameters
    ----------
    x : torch.Tensor
        Input tensor of shape [..., channels, samples].
    
    value : float, optional
        Rescaling factor. If None, a random value is sampled uniformly
        from [0.5, 2]. Default is None.
    
    batch_equal : bool, optional
        If True, the same factor is applied to all batch elements.
        If False, each element may be scaled differently (requires `value=None`).
        Default is True.
    
    Returns
    -------
    torch.Tensor
        Rescaled tensor with the same shape as `x`.
    """
    Ndim = len(x.shape)
    x_scale = torch.clone(x)
    if not (batch_equal) and (value is None):
        batch_equal = True  # speed up computation
    if batch_equal or Ndim < 3:
        if value is None:
            value = random.uniform(0.5, 2)  # nosec
        x_scale *= value
    else:
        for i in range(x_scale.shape[0]):
            x_scale[i] = scaling(x[i], value, batch_equal)
    return x_scale


def new_random_fft_phase_odd(n, to_torch_tensor: bool = False, device="cpu"):
    if to_torch_tensor:
        random_phase = 2j * np.pi * torch.rand((n - 1) // 2)
        new_random_phase = torch.cat(
            (torch.tensor([0.0]), random_phase, -torch.flipud(random_phase))
        ).to(device=device)
    else:
        random_phase = 2j * np.pi * np.random.rand((n - 1) // 2)
        new_random_phase = np.concatenate([[0.0], random_phase, -random_phase[::-1]])
    return new_random_phase


def new_random_fft_phase_even(n, to_torch_tensor: bool = False, device="cpu"):
    if to_torch_tensor:
        random_phase = 2j * np.pi * torch.rand(n // 2 - 1)
        new_random_phase = torch.cat(
            (torch.tensor([0.0]), random_phase, torch.tensor([0.0]), -torch.flipud(random_phase))
        ).to(device=device)
    else:
        random_phase = 2j * np.pi * np.random.rand(n // 2 - 1)
        new_random_phase = np.concatenate([[0.0], random_phase, [0.0], -random_phase[::-1]])
    return new_random_phase


def random_FT_phase(x: torch.Tensor, value: float = 1, batch_equal: bool = True) -> torch.Tensor:
    """
    Randomize the phase of signals in a tensor.
    
    The last two dimensions of `x` are assumed to represent
    (channels, samples). All channels of a given sample are perturbed
    together to preserve cross-channel correlations. Output has the
    same shape as input.
    
    Parameters
    ----------
    x : torch.Tensor
        Input tensor of shape [..., channels, samples].
    
    value : float, optional
        Magnitude of phase perturbation in (0, 1]. The phase is scaled to
        [0, value * 2 * pi]. Default is 1.
    
    batch_equal : bool, optional
        If True, the same perturbation is applied to all batch elements.
        Default is True.
    
    Returns
    -------
    torch.Tensor
        Phase-randomized tensor with the same shape as `x`.
    """
    if value <= 0 or value > 1:
        raise ValueError("value must be a float in range (0,1]")
    Ndim = len(x.shape)
    x_phase = torch.clone(x)
    if batch_equal or Ndim < 3:
        n = x.shape[-1]
        random_phase = (
            new_random_fft_phase_even(n, True, x.device)
            if n % 2 == 0
            else new_random_fft_phase_odd(n, True, x.device)
        )
        FT_coeff = torch.fft.fft(x)
        x_phase = torch.fft.ifft(FT_coeff * torch.exp(value * random_phase)).real
            
    else:
        for i in range(x_phase.shape[0]):
            x_phase[i] = random_FT_phase(x[i], value, batch_equal)
    return x_phase


def moving_avg(x: torch.Tensor, order: int = 5) -> torch.Tensor:
    """
    Apply a moving average filter along the last dimension of a tensor.
    
    The last two dimensions of `x` are assumed to represent
    (channels, samples). Output has the same shape as input.
    
    Parameters
    ----------
    x : torch.Tensor
        Input tensor of shape [..., channels, samples].
    
    order : int, optional
        Order (window size) of the moving average filter. Default is 5.
    
    Returns
    -------
    torch.Tensor
        Filtered tensor with the same shape as `x`.
    """
    Ndim = len(x.shape)
    shape = x.shape
    # adapt to x to conv2d functions
    if Ndim == 1:
        x = x.view(1, 1, 1, *x.shape)
    elif Ndim == 2:
        x = x.view(1, 1, *x.shape)
    elif Ndim == 3:
        x = x.unsqueeze(1)
    x_avg = torch.empty_like(x)
    filt = torch.ones((1, 1, 1, order), device=x.device) / order

    # call recursively if the dimension is larger than 4
    if Ndim > 4:
        for i in range(x.shape[0]):
            x_avg[i] = moving_avg(x[i], order=order)
    else:
        if x.shape[1] > 1:
            # to solve problem of conv channel dimension bigger than 1
            for i in range(x.shape[1]):
                x_avg[..., i, :, :] = F.conv2d(
                    x[..., i, :, :].unsqueeze(1), filt, padding="same"
                ).squeeze(1)
        else:
            x_avg = F.conv2d(x, filt, padding="same")
        x_avg = torch.reshape(x_avg, shape)

    return x_avg



def permutation_signal(
    x: torch.Tensor, segments: int = 10, seg_to_per: int = -1, batch_equal: bool = True
) -> torch.Tensor:
    """
    Permute segments of a tensor along the last dimension.
    
    The last two dimensions of `x` are assumed to represent
    (channels, samples). The last dimension is divided into `segments`;
    `seg_to_per` segments are randomly shuffled. All channels of a
    given sample are permuted together to preserve intra-sample structure.
    Output has the same shape as input.
    
    Parameters
    ----------
    x : torch.Tensor
        Input tensor of shape [..., channels, samples].
    
    segments : int, optional
        Number of segments to divide the last dimension into (must be >1). Default is 1.
    
    seg_to_per : int, optional
        Number of segments to permute (must be >1 and ≤ segments). 
        Use -1 to permute all segments. Default is -1.
    
    batch_equal : bool, optional
        If True, the same permutation is applied to all batch elements.
        If False, each element may have a different permutation. Default is True.
    
    Returns
    -------
    torch.Tensor
        Tensor with permuted segments, same shape as `x`.
    """

    if segments < 1:
        raise ValueError("segments cannot be less than 2")
    if seg_to_per < 1:
        if seg_to_per >= 0:
            raise ValueError(
                "seg_to_per must be greater than 1 (use -1 to permute all segments)"
            )
        elif seg_to_per == -1:
            seg_to_per = segments
        elif seg_to_per < (-1):
            raise ValueError(
                "got a negative number of segments to permute. "
                "Only -1 to permute all segments is allowed"
            )
    elif seg_to_per > segments:
        raise ValueError(
            "number of segment to permute is bigger than the number of segment"
        )

    Ndim = len(x.shape)
    if (Ndim < 3) or (batch_equal):

        segment_len = x.shape[-1] // segments
        idx1 = np.arange(segments)
        np.random.shuffle(idx1)
        idx2 = np.sort(idx1[:seg_to_per])
        idx1 = np.sort(idx1)
        idx3 = np.copy(idx2)
        while len(np.where(idx2 == idx3)[0]) > 0:
            np.random.shuffle(idx3)
        idx1[idx2] = idx3
        full_idx = np.arange(x.shape[-1])
        for k in range(len(idx1)):
            if idx1[k] != k:
                start = segment_len * idx1[k]
                start2 = segment_len * k
                newidx = np.arange(start, start + segment_len)
                full_idx[start2 : start2 + segment_len] = newidx

        full_idx2 = torch.from_numpy(full_idx).to(device=x.device)
        x2 = x[..., full_idx2]

    else:
        x2 = torch.empty_like(x)
        for i in range(x.shape[0]):
            x2[i] = permutation_signal(
                x[i], segments=segments, seg_to_per=seg_to_per, batch_equal=batch_equal
            )

    return x2


# --- CROP AND RESIZE ---
def warp_signal(
    x: torch.Tensor,
    segments: int = 10,
    stretch_strength: float = 2.0,
    squeeze_strength: float = 0.5,
    batch_equal: bool = True,
) -> torch.Tensor:
    """
    Stretch and squeeze portions of a tensor along the last dimension.
    
    The last two dimensions of `x` are assumed to represent
    (channels, samples). The signal is divided into `segments`; a random
    subset is stretched and another subset is squeezed according to
    `stretch_strength` and `squeeze_strength`. The result is resampled
    to the original length using PCHIP interpolation. Output has the
    same shape as input.
    
    Parameters
    ----------
    x : torch.Tensor
        Input tensor of shape [..., channels, samples].
    
    segments : int, optional
        Number of segments to divide the last dimension into. Default is 10.
    
    stretch_strength : float, optional
        Factor to stretch selected segments. Default is 2.0.
    
    squeeze_strength : float, optional
        Factor to squeeze selected segments. Default is 0.5.
    
    batch_equal : bool, optional
        If True, the same warp is applied to all batch elements. Default is True.
    
    Returns
    -------
    torch.Tensor
        Warped tensor with the same shape as `x`.
    """
    Ndim = len(x.shape)
    x_warped_final = torch.empty_like(x, device=x.device)

    if batch_equal or Ndim < 3:

        # set segment do stretch or squeeze
        seglen = x.shape[-1] / segments
        seg_range = np.arange(segments)
        stretch = np.random.choice(
            seg_range, random.randint(1, segments // 2), replace=False
        )
        squeeze = np.setdiff1d(seg_range, stretch)

        # pre-allocate warped vector to avoid continuous stack call
        Lseg = np.zeros((segments, 2), dtype=int)
        Lseg[:, 0] = (seg_range * seglen).astype(int)
        Lseg[:, 1] = ((seg_range + 1) * seglen).astype(int)
        Lseg = Lseg[:, 1] - Lseg[:, 0]
        Lsegsum = np.zeros(segments + 1)
        Lsegsum[1:] = np.cumsum(Lseg)

        # iterate over segments and stretch or squeeze each segment,
        # then allocate to x_warped
        new_tgrid = [None] * (segments)
        for i in range(segments):
            if i in stretch:
                new_piece_dim = int(np.ceil(Lseg[i] * stretch_strength))
            else:
                new_piece_dim = int(np.ceil(Lseg[i] * squeeze_strength))
            L = torch.arange(math.ceil(new_piece_dim))
            L = L * (Lsegsum[i + 1] - Lsegsum[i]) / (len(L) - 1) + Lsegsum[i]
            new_tgrid[i] = L[:-1] if i < segments - 1 else L

        device = x.device
        new_tgrid = torch.cat(new_tgrid).to(device=device)
        old_tgrid = torch.arange(x.shape[-1]).to(device=device)
        x_warped = torch_pchip(old_tgrid, x, new_tgrid)
        new_tgrid = torch.linspace(0, old_tgrid[-1], x_warped.shape[-1]).to(device=device)
        x_warped_final = torch_pchip(new_tgrid, x_warped, old_tgrid)

    else:
        # Recursively call until second to last dim is reached
        for i in range(x.shape[0]):
            x_warped_final[i] = warp_signal(
                x[i], segments, stretch_strength, squeeze_strength, batch_equal
            )

    return x_warped_final


def warp_signal_2(
    x: torch.Tensor,
    segments: int = 10,
    stretch_strength: float = 2.0,
    squeeze_strength: float = 0.5,
    batch_equal: bool = True,
) -> torch.Tensor:
    """
    Stretch and squeeze portions of a tensor along the last dimension.
    
    The last two dimensions of `x` are assumed to represent
    (channels, samples). The signal is divided into `segments`; a random
    subset is stretched and another subset is squeezed according to
    `stretch_strength` and `squeeze_strength`. The result is resampled
    to the original length using PCHIP interpolation. Output has the
    same shape as input.
    
    Parameters
    ----------
    x : torch.Tensor
        Input tensor of shape [..., channels, samples].
    
    segments : int, optional
        Number of segments to divide the last dimension into. Default is 10.
    
    stretch_strength : float, optional
        Factor to stretch selected segments. Default is 2.0.
    
    squeeze_strength : float, optional
        Factor to squeeze selected segments. Default is 0.5.
    
    batch_equal : bool, optional
        If True, the same warp is applied to all batch elements. Default is True.
    
    Returns
    -------
    torch.Tensor
        Warped tensor with the same shape as `x`.
    """
    Ndim = len(x.shape)
    x_warped_final = torch.empty_like(x, device=x.device)

    if batch_equal or Ndim < 3:
        device = x.device
        N = x.shape[-1]

        # --- vectorized segment computation (all torch, no numpy) ---
        seg_range = torch.arange(segments)
        boundaries = torch.linspace(0, N, segments + 1).long()
        Lseg = boundaries[1:] - boundaries[:-1]  # length of each segment

        n_stretch = random.randint(1, segments // 2)
        perm = torch.randperm(segments)
        stretch_mask = torch.zeros(segments, dtype=torch.bool)
        stretch_mask[perm[:n_stretch]] = True

        factors = torch.where(stretch_mask, stretch_strength, squeeze_strength)
        new_lens = torch.ceil(Lseg.float() * factors).long().clamp(min=2)

        # --- build warped grid in one shot ---
        pieces = []
        cum = boundaries.float()
        for i in range(segments):
            t = torch.linspace(cum[i], cum[i + 1], new_lens[i] + 1)[:-1]
            pieces.append(t)
        pieces[-1] = torch.cat([pieces[-1], cum[-1:]])  # include endpoint
        new_tgrid = torch.cat(pieces).to(device)

        old_tgrid = torch.arange(N, dtype=torch.float, device=device)
        uniform_new = torch.linspace(0, old_tgrid[-1], new_tgrid.shape[0], device=device)
        composed_grid = torch_pchip(uniform_new, new_tgrid.unsqueeze(0), old_tgrid).squeeze(0)
        composed_grid = composed_grid.clamp(0, N - 1)
        x_warped_final = torch_pchip(old_tgrid, x, composed_grid)

    else:
        # Recursively call until second to last dim is reached
        for i in range(x.shape[0]):
            x_warped_final[i] = warp_signal(
                x[i], segments, stretch_strength, squeeze_strength, batch_equal
            )

    return x_warped_final


def crop_and_resize(
    x: torch.Tensor,
    segments: int = 10,
    N_cut: int = 1,
    batch_equal: bool = True,
) -> torch.Tensor:
    """
    Randomly crop segments of a tensor along the last dimension.
    
    The last two dimensions of `x` are assumed to represent
    (channels, samples). The signal is divided into `segments`;
    `N_cut` segments are randomly removed. The cropped signal is then
    resampled to the original length using PCHIP interpolation. Output
    has the same shape as input.
    
    Parameters
    ----------
    x : torch.Tensor
        Input tensor of shape [..., channels, samples].
    
    segments : int, optional
        Number of segments to divide the last dimension into. Default is 10.
    
    N_cut : int, optional
        Number of segments to remove. Default is 1.
    
    batch_equal : bool, optional
        If True, the same crop is applied to all batch elements. Default is True.
    
    Returns
    -------
    torch.Tensor
        Cropped and resampled tensor with the same shape as `x`.
    """
    x_crop = torch.empty_like(x, device=x.device)
    Ndim = len(x.shape)
    if (batch_equal) or (Ndim < 3):

        segment_len = x.shape[-1] // segments
        seg_to_rem = torch.randperm(segments)[:N_cut]
        idx_to_rem = torch.cat(
            [torch.arange(segment_len * seg, segment_len * (seg + 1)) for seg in seg_to_rem]
        )

        allidx = torch.arange(x.shape[-1])
        combined = torch.cat((allidx, idx_to_rem, idx_to_rem))
        uniques, counts = combined.unique(return_counts=True)
        difference = uniques[counts == 1]
        difference = difference.to(device=x.device)
        new_x = x[..., difference]
        x_crop = torch_pchip(
            torch.linspace(0, x.shape[-1] - 1, new_x.shape[-1], device=x.device),
            new_x,
            torch.linspace(0, x.shape[-1] - 1, x.shape[-1], device=x.device),
        )

    else:
        for i in range(x.shape[0]):
            x_crop[i] = crop_and_resize(x[i], segments, N_cut, batch_equal)

    return x_crop


def masking(
    x: torch.Tensor,
    mask_number: int = 1,
    masked_ratio: float = 0.1,
    batch_equal: bool = True
) -> torch.Tensor:
    """
    Randomly mask portions of a tensor along the last dimension.
    
    The last two dimensions of `x` are assumed to represent
    (channels, samples). The same masking is applied to all channels
    of a given sample. `mask_number` blocks are randomly placed so that
    the total masked ratio is approximately `masked_ratio`. Output has
    the same shape as input.
    
    Parameters
    ----------
    x : torch.Tensor
        Input tensor of shape [..., channels, samples].
    
    mask_number : int, optional
        Number of masked blocks. Default is 1.
    
    masked_ratio : float, optional
        Total fraction of the signal to mask (0–1). Default is 0.1.
    
    batch_equal : bool, optional
        If True, the same masking is applied to all batch elements
        (only relevant for tensors with more than 2 dimensions). Default is True.
    
    Returns
    -------
    torch.Tensor
        Tensor with masked portions, same shape as `x`.
    
    Notes
    -----
    `mask_number` and `masked_ratio` control the number and size of masked blocks.
    For example, `masked_ratio=0.5` and `mask_number=3` results in three random
    blocks totaling ~50% of the signal length.
    """

    if not (isinstance(mask_number, int)) or mask_number <= 0:
        raise ValueError("mask_number must be a positive integer")
    if masked_ratio <= 0 or masked_ratio >= 1:
        raise ValueError(
            "mask_ratio must be in range (0,1), i.e. all values between 0 and 1 excluded"
        )

    Ndim = len(x.shape)
    x_masked = torch.clone(x)
    if Ndim < 3 or batch_equal:

        # IDENTIFY LENGTH OF MASKED PIECES
        sample2mask = int(masked_ratio * x.shape[-1])
        pieces = [0] * mask_number
        piece_sum = 0
        for i in range(mask_number - 1):

            left = sample2mask - piece_sum - (mask_number - i + 1)
            minval = max(1, int((left / (mask_number - i) + 1) * 0.75))
            maxval = min(left, int((left / (mask_number - i) + 1) * 1.25))
            pieces[i] = random.randint(minval, maxval)
            piece_sum += pieces[i]
        pieces[-1] = sample2mask - piece_sum

        # IDENTIFY POSITION OF MASKED PIECES
        maxspace = x.shape[-1] - sample2mask
        spaces = [0] * mask_number
        space_sum = 0
        for i in range(mask_number):
            left = maxspace - space_sum - (mask_number - i + 1)
            spaces[i] = random.randint(1, int(left / (mask_number - i) + 1))
            space_sum += spaces[i]

        # APPLYING MASKING
        cnt = 0
        for i in range(mask_number):
            cnt += spaces[i]
            x_masked[..., cnt : cnt + pieces[i]] = 0
            cnt += pieces[i]

    else:
        for i in range(x.shape[0]):
            x_masked[i] = masking(
                x[i],
                mask_number=mask_number,
                masked_ratio=masked_ratio,
                batch_equal=batch_equal
            )

    return x_masked


def channel_dropout(x: torch.Tensor, Nchan: int = None, batch_equal: bool = True) -> torch.Tensor:
    """
    Randomly drop channels of a tensor by setting them to zero.
    
    The last two dimensions of `x` are assumed to represent
    (channels, samples). Channels are selected randomly. Output has
    the same shape as input.
    
    Parameters
    ----------
    x : torch.Tensor
        Input tensor of shape [..., channels, samples].
    
    Nchan : int, optional
        Number of channels to drop. If None, a random number is chosen
        in [1, total_channels//4 + 1]. Default is None.
    
    batch_equal : bool, optional
        If True, the same channels are dropped for all batch elements.
        Default is True.
    
    Returns
    -------
    torch.Tensor
        Tensor with dropped channels, same shape as `x`.
    """

    Ndim = len(x.shape)
    x_drop = torch.clone(x)

    if batch_equal or Ndim < 3:
        if Nchan is None:
            Nchan = random.randint(1, (x.shape[-2] // 4) + 1)
        else:
            if Nchan > x.shape[-2]:
                raise ValueError(
                    "Nchan can't be higher than the actual number"
                    " of channels in the given EMG"
                )
            else:
                Nchan = int(Nchan)
        drop_chan = np.random.permutation(x.shape[-2])[:Nchan]
        drop_chan = torch.from_numpy(drop_chan).to(device=x.device)
        x_drop[..., drop_chan, :] = 0
    else:
        for i in range(x.shape[0]):
            x_drop[i] = channel_dropout(x[i], Nchan=Nchan, batch_equal=batch_equal)

    return x_drop


def torch_pchip(
    x: "1D Tensor",
    y: "ND Tensor",
    xv: "1D Tensor",
    save_memory: bool = True,
    new_y_max_numel: int = 4194304,
) -> torch.Tensor:
    """
    Perform PCHIP interpolation along the last dimension of a tensor.
    
    This is a PyTorch adaptation of SciPy's `pchip_interpolate` [pchip]_.
    Shape-Preserving Piecewise Cubic Hermite Interpolation (PCHIP) is applied
    along the last dimension of `y`. `x` is the original grid, `xv` is the
    new virtual grid. Returns `y` values evaluated at `xv`. Compatible with GPU.
    
    Parameters
    ----------
    x : 1D Tensor
        Original grid, length must match the last dimension of `y`.
    
    y : ND Tensor
        Tensor to interpolate. The last dimension is the time dimension.
    
    xv : 1D Tensor
        Target grid points where interpolation is evaluated.
    
    save_memory : bool, optional
        If True, interpolates `y` in smaller subsets via recursion to reduce memory usage.
        If False, memory usage may increase but computation can be faster. Default is True.
    
    new_y_max_numel : int, optional
        Maximum number of elements in `y` before recursive memory-saving is triggered.
        Lower values reduce memory usage. Default is 4194304 (~16s of 256-channel EMG at 1024 Hz).
    
    Returns
    -------
    torch.Tensor
        Interpolated tensor with the same shape as `y` except along the last dimension,
        which matches `xv`.
    """

    if len(x.shape) != 1:
        raise ValueError(
            ["Expected 1D Tensor for x but received a ", str(len(x.shape)), "-D Tensor"]
        )
    if len(xv.shape) != 1:
        raise ValueError(
            ["Expected 1D Tensor for xv but received a ", str(len(xv.shape)), "-D Tensor"]
        )
    if x.shape[0] != y.shape[-1]:
        raise ValueError("x must have the same length than the last dimension of y")

    # Initialize the new interpolated tensor
    Ndim = len(y.shape)
    new_y = torch.empty((*y.shape[: (Ndim - 1)], xv.shape[0]), device=y.device)

    # If save_memory and the new Tensor size is huge, call recursively for
    # each element in the first dimension
    if save_memory:
        if Ndim > 1:
            if ((torch.numel(y) / y.shape[-1]) * xv.shape[0]) > new_y_max_numel:
                for i in range(new_y.shape[0]):
                    new_y[i] = torch_pchip(x, y[i], xv)
                return new_y

    # This is a common part for every channel
    if x.device.type == "mps" or xv.device.type == "mps":
        # torch bucketize is not already implemented in mps unfortunately
        # need to pass in cpu and return to mps. Note that this is very slow
        # like 500 times slower. But at least it doesn't throw an error
        bucket = torch.bucketize(xv.to(device="cpu"), x.to(device="cpu")) - 1
        bucket = bucket.to(device=x.device)
    else:
        bucket = torch.bucketize(xv, x) - 1
    bucket = torch.clamp(bucket, 0, x.shape[0] - 2)
    tv_minus = (xv - x[bucket]).unsqueeze(1)
    infer_tv = torch.cat(
        (tv_minus**3, tv_minus**2, tv_minus, torch.ones(tv_minus.shape, device=tv_minus.device)), 1
    )

    h = x[1:] - x[:-1]
    Delta = (y[..., 1:] - y[..., :-1]) / h
    k = torch.sign(Delta[..., :-1] * Delta[..., 1:]) > 0
    w1 = 2 * h[1:] + h[:-1]
    w2 = h[1:] + 2 * h[:-1]
    whmean = (w1 / Delta[..., :-1] + w2 / Delta[..., 1:]) / (w1 + w2)

    slope = torch.zeros(y.shape, device=y.device)
    slope[..., 1:-1][k] = whmean[k].reciprocal()

    slope[..., 0] = ((2 * h[0] + h[1]) * Delta[..., 0] - h[0] * Delta[..., 1]) / (h[0] + h[1])
    slope_cond = torch.sign(slope[..., 0]) != torch.sign(Delta[..., 0])
    slope[..., 0][slope_cond] = 0
    slope_cond = torch.logical_and(
        torch.sign(Delta[..., 0]) != torch.sign(Delta[..., 1]),
        torch.abs(slope[..., 0]) > torch.abs(3 * Delta[..., 0]),
    )
    slope[..., 0][slope_cond] = 3 * Delta[..., 0][slope_cond]

    slope[..., -1] = ((2 * h[-1] + h[-2]) * Delta[..., -1] - h[-1] * Delta[..., -2]) / (
        h[-1] + h[-2]
    )
    slope_cond = torch.sign(slope[..., -1]) != torch.sign(Delta[..., -1])
    slope[..., -1][slope_cond] = 0
    slope_cond = torch.logical_and(
        torch.sign(Delta[..., -1]) != torch.sign(Delta[..., -1]),
        torch.abs(slope[..., -1]) > torch.abs(3 * Delta[..., 1]),
    )
    slope[..., -1][slope_cond] = 3 * Delta[..., -1][slope_cond]

    t = (slope[..., :-1] + slope[..., 1:] - Delta - Delta) / h
    a = (t) / h
    b = (Delta - slope[..., :-1]) / h - t

    py_coef = torch.stack((a, b, slope[..., :-1], y[..., :-1]), -1)
    new_y = (py_coef[..., bucket, :] * infer_tv).sum(axis=-1)
    return new_y


import numpy as np
import pywt
import torch
import torch.nn.functional as F

__all__ = ["extract_all_features_vec", "extract_all_features_pt"]

def extract_rms_vec(X):
    return np.sqrt(np.mean(X**2, axis=-1))

def extract_hudgins_td_vec(X, deadband=0.0):
    
    # 1. Mean Absolute Value
    mav = np.mean(np.abs(X), axis=-1)
    
    # 2. Waveform Length
    wl = np.sum(np.abs(np.diff(X, axis=-1)), axis=-1)
    
    # 3. Zero Crossings
    zc = np.sum(np.abs(np.diff(np.sign(X), axis=-1)) > deadband, axis=-1)
    
    # 4. Slope Sign Changes
    ssc = np.sum(np.abs(np.diff(np.sign(np.diff(X, axis=-1)), axis=-1)) > deadband, axis=-1)
    
    # Concatenate along the feature axis (axis=1)
    return np.concatenate((mav, wl, zc, ssc), axis=-1)

def extract_histogram_vec(X, bins=20):
    N, C, T = X.shape
    
    # Calculate std deviation, keeping dimensions for broadcasting: (N, C, 1)
    sigma = np.std(X, axis=-1, keepdims=True)
    # Prevent division by zero for completely flat signals
    sigma = np.where(sigma == 0, 1e-6, sigma)
    
    # Define bounds and bin width based on 3-sigma
    min_bound = -3 * sigma
    bin_width = (6 * sigma) / bins
    
    # Shift X so the minimum bound starts at 0, then divide by bin_width
    # to get the bin index for every single element in the tensor
    bin_indices = np.floor((X - min_bound) / bin_width).astype(int)
    
    # Clip indices to ensure they fall strictly into [0, bins-1]
    bin_indices = np.clip(bin_indices, 0, bins - 1)
    
    # Use one-hot encoding trick to count frequencies
    hist_counts = np.sum(np.eye(bins)[bin_indices], axis=2) # Shape: (N, C, bins)
    
    return hist_counts.reshape(N, -1)

def extract_mdwt_vec(X, wavelet='db7', level=3):
    """
    Vectorized Marginal Discrete Wavelet Transform.
    """
    coeffs = pywt.wavedec(X, wavelet, level=level, axis=-1)
    
    # coeffs is a list of arrays: [cA3, cD3, cD2, cD1]
    # Each array has shape (N, C, T_downsampled)
    # We take the mean absolute value along the time axis for each level
    marginal_coeffs = [np.mean(np.abs(c), axis=-1) for c in coeffs]

    return np.concatenate(marginal_coeffs, axis=-1)

@torch.no_grad()
def extract_all_features_vec(X):
    istensor = isinstance(X, torch.Tensor)
    if istensor:
        device = X.device
        dtype = X.dtype
        X = X.cpu().numpy()
    
    rms = extract_rms_vec(X)              # (N, 12)  C
    td = extract_hudgins_td_vec(X)        # (N, 48)  C*4
    hist = extract_histogram_vec(X)       # (N, 240) C*20
    mdwt = extract_mdwt_vec(X)            # (N, 48)  C*4
    
    # Final concatenation along the feature axis
    if istensor:
        Xfeat = torch.from_numpy(np.concatenate((rms, td, hist, mdwt), axis=-1))
        return Xfeat.to(device=device, dtype=dtype)
    else:
        return np.concatenate((rms, td, hist, mdwt), axis=-1)


def extract_rms_pt(X):
    return torch.sqrt(torch.mean(X**2, dim=-1))

def extract_hudgins_td_pt(X, deadband=0.0):
    # 1. Mean Absolute Value
    mav = torch.mean(torch.abs(X), dim=-1)
    
    # 2. Waveform Length
    wl = torch.sum(torch.abs(torch.diff(X, dim=-1)), dim=-1)
    
    # 3. Zero Crossings
    zc = torch.sum(torch.abs(torch.diff(torch.sign(X), dim=-1)) > deadband, dim=-1)
    
    # 4. Slope Sign Changes
    ssc = torch.sum(torch.abs(torch.diff(torch.sign(torch.diff(X, dim=-1)), dim=-1)) > deadband, dim=-1)
    
    # Concatenate along the feature axis
    return torch.cat((mav, wl, zc, ssc), dim=-1)

def extract_histogram_pt(X, bins=20):
    N, C, T = X.shape
    
    # Calculate std deviation, keeping dimensions for broadcasting
    sigma = torch.std(X, dim=-1, keepdim=True)
    # Prevent division by zero (creates a tensor of 1e-6 on the correct device)
    sigma = torch.where(sigma == 0, torch.tensor(1e-6, device=X.device, dtype=X.dtype), sigma)
    
    min_bound = -3 * sigma
    bin_width = (6 * sigma) / bins
    
    # Calculate bin indices
    bin_indices = torch.floor((X - min_bound) / bin_width).to(torch.int64)
    bin_indices = torch.clamp(bin_indices, 0, bins - 1)
    
    # One-hot encoding
    hist_counts = F.one_hot(bin_indices, num_classes=bins).sum(dim=2)
    
    return hist_counts.view(N, -1).to(X.dtype)

def extract_mdwt_pt(X, wavelet='db7', level=3):
    N, C, T = X.shape
    device = X.device
    dtype = X.dtype
    
    w = pywt.Wavelet(wavelet)

    # Flip coefficients because F.conv1d computes cross-correlation, not convolution
    dec_lo = torch.tensor(w.dec_lo[::-1], dtype=dtype, device=device)
    dec_hi = torch.tensor(w.dec_hi[::-1], dtype=dtype, device=device)
    K = len(dec_lo)
    
    # Reshape weights for Grouped 1D Convolution: (out_channels, in_channels/groups, kernel_size)
    # We want to process C channels independently, so groups=C
    weight_lo = dec_lo.view(1, 1, K).expand(C, 1, K)
    weight_hi = dec_hi.view(1, 1, K).expand(C, 1, K)
    
    current_X = X
    marginal_coeffs = []
    
    for _ in range(level):
        # Pad sequence to mimic wavelet boundary conditions
        padded_X = F.pad(current_X, (K - 1, K - 1), mode='reflect')
        
        # Apply Low-pass and High-pass filters via grouped convolution with stride=2
        cA = F.conv1d(padded_X, weight_lo, stride=2, groups=C)
        cD = F.conv1d(padded_X, weight_hi, stride=2, groups=C)
        
        # Center crop the output to match PyWavelets downsampling length precisely
        out_len = (current_X.shape[-1] + K - 1) // 2
        cA = cA[..., 1:out_len+1] 
        cD = cD[..., 1:out_len+1]
        
        # Take the mean absolute value along the time dimension for the detailed coefficients
        marginal_coeffs.append(torch.mean(torch.abs(cD), dim=-1))
        current_X = cA
        
    # Append the final approximation coefficients
    marginal_coeffs.append(torch.mean(torch.abs(current_X), dim=-1))
    
    # Reverse to match PyWavelets output list structure [cA_n, cD_n, ..., cD_1]
    marginal_coeffs.reverse()
    
    return torch.cat(marginal_coeffs, dim=-1)

@torch.no_grad()
def extract_all_features_pt(X):
    rms = extract_rms_pt(X)              # (N, C)
    td = extract_hudgins_td_pt(X)        # (N, C*4)
    hist = extract_histogram_pt(X)       # (N, C*20)
    mdwt = extract_mdwt_pt(X)            # (N, C*4)
    
    return torch.cat((rms, td, hist, mdwt), dim=-1)

def get_mean_and_std_handcrafted(loader):
    Xtrain = None

    for Xi, Yi in loader:
        if Xtrain is None:
            if len(Xi)==2 and Xi[0].shape[1]==8 and Xi[1].shape[1]==4:
                Xtrain = torch.cat((Xi[0].cpu(), Xi[1].cpu()), dim=1).numpy()
            else:
                Xtrain = Xi[0].cpu().numpy()
        else:
            if len(Xi)==2 and Xi[0].shape[1]==8 and Xi[1].shape[1]==4:
                Xtrain = np.concatenate((Xtrain, torch.cat((Xi[0].cpu(), Xi[1].cpu()), dim=1).numpy()))
            else:
                Xtrain = np.concatenate((Xtrain, Xi[0].cpu().numpy()))
    
    Xfeat = extract_all_features_vec(Xtrain)
    
    mean_hc = torch.from_numpy(np.mean(Xfeat, axis=0))
    std_hc = torch.from_numpy(np.std(Xfeat, axis=0))
    
    return mean_hc, std_hc
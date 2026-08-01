import torch
import os
import spaudiopy as spa
import math
import torchaudio
import sounddevice as sd
import soundfile as sf
from typing import Optional
from torch.nn import functional as F
from scipy.io import loadmat
from diffau.util.other import create_sh_matrix, complex_to_real_ambisonics, real_to_complex_ambisonics,quick_convolve,sh_freq_complement,rotate_sh
import grids
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Literal
import torchaudio


def trim_zero_columns_from_right(C):
    # RIR: of shape ((N+1)**2, T)
    nonzero_cols = torch.any(C != 0, dim=0)  # shape (T,)
    if not torch.any(nonzero_cols):
        return C[:, :0]  # All columns are zero
    last_nonzero_idx = torch.where(nonzero_cols)[0][-1]
    return C[:, :last_nonzero_idx + 1]

def encode_signal(
    s : torch.tensor,
    dry_fs : int,
    sh_order : int = 1,
    ph : Optional[float] = None,
    th : Optional[float] = None,
    dir_type  : Literal["deg","rad"] = "rad",
    encoding_type : Literal["real","complex"] = "real",
    signal_domain  : Literal["time","freq"]= "time",
    n_fft : int  = 1024,        # Number of FFT points
    plot  = False,
    rir_path : Optional[str] = None,
    hoa_t_cutoff :int = -1,
    phi_rotation : float = 0.0,
    theta_rotation : float = 0.0
):
    
    if rir_path is not None:
        try:
            rir,fs = torchaudio.load(rir_path)
        except:
            rir,fs = sf.read(rir_path)
            rir = torch.tensor(rir).T
        assert rir.is_complex() == False , "Assumes RIR is in real SH - received complex SH"
        rir = torchaudio.functional.resample(rir,orig_freq=fs,new_freq=dry_fs)
        if hoa_t_cutoff > 0:
            print(f"Applying HOA T cutoff of {hoa_t_cutoff} ms, which corresponds to {(hoa_t_cutoff * fs)//1000} samples at {dry_fs} Hz")
            rir[4:,(hoa_t_cutoff * fs)//1000 :] = 0 # Cutoff in ms
        rir = trim_zero_columns_from_right(rir)
        
        if phi_rotation != 0.0:
            rir = rotate_sh(rir.T, azimuth_deg=phi_rotation, elevation_deg=theta_rotation).T
        
        encoded_signal = quick_convolve(s.reshape(1,-1),rir).t() # Convolve with RIR
        if encoding_type == 'complex':
            encoded_signal = real_to_complex_ambisonics(encoded_signal)
        encoded_signal = encoded_signal.T #[channels,samples]
    else:
        if dir_type == "deg":
            ph = math.radians(ph)
            th = math.radians(th)
        ph = torch.tensor(ph)
        th = torch.tensor(th)

        assert ph is not None and th is not None, "If no RIR is provided, azimuth and elevation angles must be provided"
        y = create_sh_matrix(N=sh_order, azi=ph, zen=th, sh_type=encoding_type)

        if plot:
            # The plot function mirrors the complex - not sure why, so just plot it with real (audio is fine)
            y_plot =  create_sh_matrix(N=sh_order, azi=ph, zen=th, sh_type='real')
            spa.plot.sh_coeffs(y_plot.T/y.abs().sum(), cbar=False, sh_type = 'real')

        if signal_domain == "freq":
            raise NotImplementedError
        elif signal_domain == 'time':
            s = s.to(y.dtype)
            encoded_signal =  y.reshape(-1,1) @ s.reshape(1,-1)#torch.outer(s.squeeze(),y.squeeze())
        else:
            raise ValueError(f"{signal_domain} signal dom is not known")

    return encoded_signal


def create_soundfield(
    speakers: list,
    sh_order: int = 3,
    encoding_type: str = 'complex',
    fs: int = 16000,
) -> torch.Tensor:
    """
    Build a (multi-)speaker ambisonics soundfield by encoding each speaker
    and summing them together.

    Args:
        speakers: List of speaker dicts. Each dict contains:
            - 'audio': torch.Tensor - dry mono signal ([1, T] or [T])
            - EITHER 'rir_path': str/Path - path to ambisonics RIR
              OR 'th': float, 'ph': float - DOA in radians (free-field plane wave)
            - (optional) 'gain_db': float - gain to apply in dB (default 0.0)
            - (optional) 'phi_rotation': float - azimuth rotation in degrees (default 0.0)
            - (optional) 'theta_rotation': float - elevation rotation in degrees (default 0.0)
            - (optional) 'offset_sec': float - time offset in seconds before speaker starts (default 0.0)
              The speaker's signal will be zero-padded at the beginning by offset_sec * fs samples.
        sh_order: Spherical harmonics order (default 3)
        encoding_type: 'real' or 'complex' (default 'complex')
        fs: Sample rate in Hz (default 16000)

    Returns:
        torch.Tensor of shape [C, T] - summed ambisonics signal, where C = (sh_order+1)^2
        T is the length of the longest encoded speaker signal.
    """
    encoded_signals = []
    for spk in speakers:
        audio = spk['audio'].clone()
        gain_db = spk.get('gain_db', 0.0)
        if gain_db != 0.0:
            audio = audio * 10 ** (gain_db / 20)

        enc = encode_signal(
            s=audio,
            dry_fs=fs,
            sh_order=sh_order,
            th=spk.get('th'),
            ph=spk.get('ph'),
            encoding_type=encoding_type,
            rir_path=spk.get('rir_path'),
            phi_rotation=spk.get('phi_rotation', 0.0),
            theta_rotation=spk.get('theta_rotation', 0.0),
        )  # [C, T_i]

        # Apply time offset: prepend silence so this speaker starts later
        offset_sec = spk.get('offset_sec', 0.0)
        if offset_sec > 0:
            offset_samples = int(offset_sec * fs)
            enc = torch.cat([torch.zeros(enc.shape[0], offset_samples, dtype=enc.dtype, device=enc.device), enc], dim=1)

        encoded_signals.append(enc)

    # Align lengths: pad shorter signals to the longest
    max_len = max(s.shape[1] for s in encoded_signals)
    n_ch = encoded_signals[0].shape[0]
    dtype = encoded_signals[0].dtype
    device = encoded_signals[0].device
    soundfield = torch.zeros(n_ch, max_len, dtype=dtype, device=device)
    for enc in encoded_signals:
        soundfield[:, :enc.shape[1]] += enc

    return soundfield

def MagLS(hrtf_time : torch.tensor,fs : int,Yp : torch.tensor, N_fft : int = 2048, freq_cutoff : int = 2000,test = None,return_freq : bool = False,**kwargs):
#   Implementation based on Ambisonics book (https://link.springer.com/book/10.1007/978-3-030-17207-7)
#   Eqs.(4.57)-(4.59)

    fc_low = freq_cutoff * 2 **(-1/2)
    fc_high = freq_cutoff * 2 **(1/2)
    f_bin = fs/N_fft
    low_fc_index = int(fc_low/f_bin)
    high_fc_index = int(fc_high/f_bin)
    hrtf_time_padded = F.pad(hrtf_time, (0, 0, 0, N_fft - hrtf_time.shape[1]))
    HRTF_f= torch.fft.rfft(hrtf_time_padded, n=N_fft, dim=1)
    HRTF_f_l = HRTF_f[:, :, 0]
    HRTF_f_r = HRTF_f[:, :, 1]

    Yp_inv = torch.linalg.pinv(Yp)

    num_freq_bins = N_fft//2  + 1
    num_channels = Yp.shape[1]
    H_l_nm_f_MagLS = torch.zeros(num_channels,num_freq_bins,dtype=HRTF_f.dtype)
    H_r_nm_f_MagLS = torch.zeros(num_channels,num_freq_bins,dtype=HRTF_f.dtype)


    # When < fc_low do regular LS
    H_l_nm_f_MagLS[:,:low_fc_index] = Yp_inv @ HRTF_f_l[:,:low_fc_index]
    H_r_nm_f_MagLS[:,:low_fc_index] = Yp_inv @ HRTF_f_r[:,:low_fc_index]

    for freq_id in range(low_fc_index,high_fc_index + 1):
        alpha = 0.5 + math.log2(freq_id * f_bin / freq_cutoff)

        phi_left = torch.angle(Yp @ H_l_nm_f_MagLS[:,freq_id-1])
        H_l_nm_f_MagLS[:,freq_id] = alpha * Yp_inv @ (torch.abs(HRTF_f_l[:,freq_id]).to(torch.cdouble) * torch.exp(1j*phi_left)) + (1-alpha) * Yp_inv @ HRTF_f_l[:,freq_id] # Eq. (4.59)

        phi_right = torch.angle(Yp @ H_r_nm_f_MagLS[:,freq_id-1])
        H_r_nm_f_MagLS[:,freq_id] = alpha * Yp_inv @ (torch.abs(HRTF_f_r[:,freq_id]).to(torch.cdouble) * torch.exp(1j*phi_right)) + (1-alpha) * Yp_inv @ HRTF_f_r[:,freq_id] # Eq. (4.59)

    for freq_id in range(high_fc_index,HRTF_f.shape[1]):
        phi_left = torch.angle(Yp @ H_l_nm_f_MagLS[:,freq_id-1])
        H_l_nm_f_MagLS[:,freq_id] = Yp_inv @ (torch.abs(HRTF_f_l[:,freq_id]).to(torch.cdouble) * torch.exp(1j*phi_left))

        phi_right = torch.angle(Yp @ H_r_nm_f_MagLS[:,freq_id-1])
        H_r_nm_f_MagLS[:,freq_id] = Yp_inv @ (torch.abs(HRTF_f_r[:,freq_id]).to(torch.cdouble) * torch.exp(1j*phi_right))


    H_l_nm_f_MagLS = sh_freq_complement(H_l_nm_f_MagLS)
    H_r_nm_f_MagLS = sh_freq_complement(H_r_nm_f_MagLS)
    if return_freq:
        return H_l_nm_f_MagLS, H_r_nm_f_MagLS
    else:
        H_l_nm_t_MagLS = torch.roll(torch.fft.ifft(H_l_nm_f_MagLS, n=N_fft, dim=1),shifts = 250)
        H_r_nm_t_MagLS = torch.roll(torch.fft.ifft(H_r_nm_f_MagLS, n=N_fft, dim=1),shifts = 250)
        return H_l_nm_t_MagLS, H_r_nm_t_MagLS

def render_binaural(
    signal: torch.tensor,
    signal_fs: int,
    theta: Optional[float] = None,
    phi: Optional[float] = None,
    sh_order: Optional[int] = 3,
    HRTF_time: Optional[torch.tensor] = None,
    hrtf_fs: Optional[int] = None,
    play : bool = True,
    MagLS_flag : bool = False,
    save_path : Optional[str] = None,
    name_suffix : Optional[str] = None,
    nfft = 2048,
    upsample_fs = 48000,
    **kwargs
):
    if signal_fs < upsample_fs:
        print(f"Upsampling signal from {signal_fs} to {upsample_fs}")
        is_complex = False
        if torch.is_complex(signal):
            signal = complex_to_real_ambisonics(signal)
            is_complex = True
        resampler = torchaudio.transforms.Resample(orig_freq=signal_fs, new_freq=upsample_fs)
        signal = resampler(signal)
        if is_complex:
            signal = real_to_complex_ambisonics(signal)
        signal_fs = upsample_fs
    # If no HRTF is provided, load the default HRTF
    if HRTF_time is None:
        if hrtf_fs is None:
            if signal_fs == 16000:
                _hrtf = loadmat(r"C:\Users\amitmils\Documents\Repo\DiffAU\HRTF_time_16k.mat")
            elif signal_fs == 48000:
                _hrtf = loadmat(Path().cwd().parent / "HRTF_time_48k.mat")
            else:
                raise ValueError(f"Unsupported signal fs {signal_fs}. Supported fs are 16kHz and 48kHz.")
            hrtf_fs = signal_fs
        else:
            if hrtf_fs == 16000:
                _hrtf = loadmat(Path().cwd().parent / "HRTF_time_16k.mat")
            elif hrtf_fs == 48000:
                _hrtf = loadmat(Path().cwd().parent / "HRTF_time_48k.mat")
            else:
                raise ValueError(f"Unsupported HRTF fs {hrtf_fs}. Supported fs are 16kHz and 48kHz.")
        HRTF_time = _hrtf['HRTF_time']

    elif HRTF_time.shape[0] != 2702:
        raise NotImplementedError("HRTF not in Lebedev grid")

    # If dry signal, encode to ambisonic
    if signal.dim() == 1 or (signal.dim() == 2 and signal.shape[0] == 1):
        raise DeprecationWarning("Use encode_signal - this might not work as expected") #TODO call encode_signal 
        # Dry signal
        if hrtf_fs != signal_fs:
            print(f"Resampling signal from {signal_fs} to {hrtf_fs}")
            resampler = torchaudio.transforms.Resample(orig_freq=signal_fs, new_freq=hrtf_fs)
            signal = resampler(signal)
        signal = signal.squeeze()
        sh_vec = create_sh_matrix(sh_order,zen=torch.tensor(math.radians(theta)),azi=torch.tensor(math.radians(phi)),sh_type = 'real').reshape(-1)  # Shape: [num_channels]
        ambi_signal = torch.outer(sh_vec,signal)
        print(f"Encoded signal to order {sh_order} SH")
    elif signal.dim() == 2:
        sh_order = int(math.sqrt(signal.shape[0]) - 1)
        ambi_signal = signal
        assert signal_fs == hrtf_fs, f"Signal fs {signal_fs} does not match HRTF fs {hrtf_fs}"
        print(f"Signal is already in order {sh_order} SH - ignoring inputs theta, phi, sh_order")
    else:
        raise ValueError(f"Signal dimension {signal.dim()} not supported. Expected 1D or 2D tensor.")
    
    P_th, P_ph, _ = grids.create_grid('lebedev')
    # The signal is assumed to be in the TIME domain. If its complex --> Complex SH otherwise its Real SH
    sh_type = 'complex' if torch.is_complex(ambi_signal) else 'real'
    print(f"Encoding with {sh_type} SH")
    if MagLS_flag == True and sh_type == 'real':
        raise TypeError("For MagLS signal must be encoded with complex SH")#TODO convert real SH to Complex
    Yp = create_sh_matrix(sh_order,zen=P_th,azi=P_ph,sh_type = sh_type)

    ambi_signal_f = torch.stft(
                    ambi_signal, 
                    n_fft=nfft, 
                    hop_length=nfft//2, 
                    win_length=nfft, 
                    window=torch.hann_window(nfft), 
                    return_complex=True,
                    onesided=False if sh_type == 'complex' else True
                )
    if MagLS_flag:
        test_path = None
        if kwargs.get('old_version',False):
            SH_HRTF_left, SH_HRTF_right =  MagLS(torch.tensor(HRTF_time),fs=hrtf_fs,Yp=Yp,test=test_path,Y_p_real=create_sh_matrix(sh_order,zen=P_th,azi=P_ph,sh_type="real"),return_freq=False,**kwargs)
            SH_HRTF_left = complex_to_real_ambisonics(SH_HRTF_left.T).T
            SH_HRTF_right = complex_to_real_ambisonics(SH_HRTF_right.T).T
        else:
            SH_HRTF_left_f, SH_HRTF_right_f =  MagLS(torch.tensor(HRTF_time),fs=hrtf_fs,Yp=Yp,test=test_path,Y_p_real=create_sh_matrix(sh_order,zen=P_th,azi=P_ph,sh_type="real"),return_freq=True,**kwargs)

    else:
        Yp_inv = torch.linalg.pinv(Yp)
        SH_HRTF_left = Yp_inv @ HRTF_time[:, :, 0]  # shape: [num_channels, num_samples]
        SH_HRTF_right = Yp_inv @ HRTF_time[:, :, 1]  # shape: [num_channels, num_samples]
        if torch.is_complex(ambi_signal) or torch.is_complex(Yp):
            fft = torch.fft.fft
        else:
            fft = torch.fft.rfft
        SH_HRTF_left_f = fft(SH_HRTF_left, n=nfft,dim=1)
        SH_HRTF_right_f = fft(SH_HRTF_right, n=nfft,dim=1)

    if kwargs.get('old_version',False):
        print("Using old version of convolution")
        y_left = torch.sum(quick_convolve(ambi_signal,SH_HRTF_left),dim=0)
        y_right = torch.sum(quick_convolve(ambi_signal,SH_HRTF_right),dim=0)
    else:
        y_left =  torch.istft((ambi_signal_f * SH_HRTF_left_f[...,None]).sum(0), n_fft=nfft, 
                hop_length=nfft//2, 
                win_length=nfft, 
                window=torch.hann_window(nfft))
        y_right =  torch.istft((ambi_signal_f * SH_HRTF_right_f[...,None]).sum(0), n_fft=nfft, 
                hop_length=nfft//2, 
                win_length=nfft, 
                window=torch.hann_window(nfft))


    # --- Stack and normalize ---
    binaural = torch.stack([y_left, y_right])      # [2, L]
    binaural /=binaural.abs().max()

    if play:
        sd.play(binaural.T, samplerate=hrtf_fs)

    if save_path is not None:
        os.makedirs(save_path, exist_ok=True)
        name = f"binaural_{sh_order}SH_{'MagLS' if MagLS_flag else 'LS'}"
        if name_suffix is not None:
            name = f"{name}_{name_suffix}"
        torchaudio.save(os.path.join(save_path,f"{name}.wav"), binaural, hrtf_fs)
        print(f"Saved binaural audio to {os.path.join(save_path,f'{name}.wav')}")

    return binaural
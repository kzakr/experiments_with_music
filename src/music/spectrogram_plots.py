import librosa
import matplotlib.pyplot as plt
import numpy as np

_hop_length = 512

class PlotMixin:
    pass



class SpectogramPlots(PlotMixin):
    """Class for plotting audio spectrograms and related visualizations."""

    def __init__(self, colorbar_format_string: str = "%+2.f", x_axis: str = "time", y_axis: str = "linear"):
        """
        Initialize SpectogramPlots with audio data.
        
        Args:
            
        """
        self.colorforamt_string = colorbar_format_string
        self.x_axis = x_axis
        self.y_axis = y_axis

    def plot_spectrogram(self, y: np.ndarray, sr: int, hop_length: int = _hop_length):
        """
        Plot the spectrogram of the audio signal.
        
        Args:
            y (np.ndarray): Audio time series as a 1D NumPy floating-point array
                           representing the audio signal's amplitude normalized between -1 and 1.
            sr (int): Sampling rate of the audio signal (samples per second).
            hop_length (int, optional): Number of samples between successive STFT frames. 
                                       Defaults to 512.
            x_axis (str, optional): Type of x-axis scale. Defaults to "time".
                                    Options include "time", "frames", etc.
            y_axis (str, optional): Type of y-axis scale. Defaults to "linear".
                                    Options include "linear", "log", "mel", etc.
            colorbar_format_string (str, optional): Format string for colorbar. Defaults to "%+2.f".
        """
        plt.figure(figsize=(12, 5))
        librosa.display.specshow(self.y, 
                                 sr=self.sr, 
                                 hop_length=hop_length, 
                                 x_axis=self.x_axis, 
                                 y_axis=self.y_axis)
        plt.colorbar(format=self.colorbar_format_string)

    def plot_spectrogram_mfcc(self, mfccs: np.ndarray, y_axis: str = "linear"):
        """
        Plot MFCC (Mel-Frequency Cepstral Coefficients) spectrogram.
        
        Args:
            mfccs (np.ndarray): MFCC features as a 2D NumPy array.
            y_axis (str, optional): Type of y-axis scale. Defaults to "linear".
                                   Options include "linear", "log", etc.
        """
        plt.figure(figsize=(12, 5))
        librosa.display.specshow(mfccs, 
                                 x_axis=self.x_axis, 
                                 y_axis=self.y_axis)
        plt.colorbar(format=self.colorbar_format_string)

    def plot_tonetz(self, tonnetz: np.ndarray):
        """
        Plot Tonnetz (Tonal Centroid Features) visualization.
        
        Args:
            tonnetz (np.ndarray): Tonnetz features as a 2D NumPy array.
        """
        plt.figure(figsize=(12, 5))
        librosa.display.specshow(tonnetz, x_axis=self.x_axis)
        plt.colorbar(format=self.colorbar_format_string)
        
    def plot_mel(self, log_mel_spectrogram: np.ndarray, sr: int = None):
        """
        Plot log-scaled Mel spectrogram.
        
        Args:
            log_mel_spectrogram (np.ndarray): Log-scaled Mel spectrogram as a 2D NumPy array.
            sr (int, optional): Sampling rate. Defaults to instance sr if not provided.
        """
        sr = sr or self.sr
        plt.figure(figsize=(12, 5))
        librosa.display.specshow(log_mel_spectrogram, 
                                 x_axis=self.x_axis,
                                 y_axis=self.y_axis, 
                                 sr=sr)
        plt.colorbar(format=self.colorbar_format_string)
    
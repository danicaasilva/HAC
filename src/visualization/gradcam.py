"""1D Grad-CAM for ECG explainability.

Provides implementations for both TensorFlow/Keras and PyTorch models.
"""


from typing import Tuple, Optional, List
import numpy as np

# Try importing TensorFlow
try:
    import tensorflow as tf
    from tensorflow import keras
    HAS_TENSORFLOW = True
except ImportError:
    HAS_TENSORFLOW = False
    tf = None
    keras = None

# Try importing PyTorch
try:
    import torch
    import torch.nn.functional as F
    HAS_PYTORCH = True
except ImportError:
    HAS_PYTORCH = False
    torch = None


class GradCAM1D:
    """1D Grad-CAM implementation for ECG model explainability (TensorFlow/Keras).

    Generates heatmaps highlighting which regions of the ECG signal
    were most important for the model's predictions.

    Attributes:
        model: The trained Keras model.
        last_conv_layer_name: Name of the last convolutional layer.
    """

    def __init__(
        self,
        model: 'keras.Model',
        last_conv_layer_name: str = 'block3_conv'
    ):
        """Initialize Grad-CAM.

        Args:
            model: Trained Keras model.
            last_conv_layer_name: Name of the last conv layer.
        """
        if not HAS_TENSORFLOW:
            raise RuntimeError("TensorFlow is required for GradCAM1D but not installed.")

        self.model = model
        self.last_conv_layer_name = last_conv_layer_name

        # Create submodels
        self._build_gradcam_model()

    def _build_gradcam_model(self) -> None:
        """Build models for Grad-CAM computation."""
        # Get the last conv layer
        last_conv_layer = self.model.get_layer(self.last_conv_layer_name).output

        # Get output predictions
        predictions = self.model.output

        # Build submodel that outputs conv features and predictions
        self.grad_model = keras.Model(
            inputs=self.model.inputs,
            outputs=[last_conv_layer, predictions]
        )

    def compute_heatmap(
        self,
        image: np.ndarray,
        class_idx: Optional[int] = None
    ) -> np.ndarray:
        """Compute Grad-CAM heatmap.

        Args:
            image: Input ECG signal (1, timesteps, 1).
            class_idx: Class index for attribution. If None, uses predicted class.

        Returns:
            Heatmap of shape (timesteps,).
        """
        # Get predictions
        with tf.GradientTape() as tape:
            conv_outputs, predictions = self.grad_model(image)

            if class_idx is None:
                class_idx = tf.argmax(predictions[0])

            # Get gradient of the predicted class w.r.t. conv outputs
            class_output = predictions[:, class_idx]

        # Compute gradients
        grads = tape.gradient(class_output, conv_outputs)

        # Global average pooling of gradients
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1))

        # Weight conv outputs by gradients
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)

        # Normalize
        heatmap = tf.maximum(heatmap, 0)
        heatmap /= tf.reduce_max(heatmap) + tf.keras.backend.epsilon()

        return heatmap.numpy()

    def superimpose(
        self,
        signal: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.5
    ) -> Tuple:
        """Superimpose heatmap on ECG signal.

        Args:
            signal: Original ECG signal.
            heatmap: Computed heatmap.
            alpha: Transparency factor.

        Returns:
            RGB image with heatmap overlay.
        """
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors

        # Resample heatmap to match signal length if needed
        if len(heatmap) != len(signal):
            from scipy import interpolate
            x_orig = np.linspace(0, 1, len(heatmap))
            x_new = np.linspace(0, 1, len(signal))
            f = interpolate.interp1d(x_orig, heatmap, kind='linear')
            heatmap = f(x_new)

        # Create RGB image
        fig, ax = plt.subplots(figsize=(12, 3))

        # Plot signal with heatmap overlay
        x = np.arange(len(signal))

        # Color the signal based on heatmap
        colors = plt.cm.jet(heatmap)

        for i in range(len(signal) - 1):
            ax.plot(x[i:i+2], signal[i:i+2], color=colors[i], linewidth=1.5)

        ax.set_xlabel('Time (samples)')
        ax.set_ylabel('Amplitude (mV)')
        ax.set_title('ECG with Grad-CAM Visualization')

        plt.tight_layout()
        return fig, ax


class PyTorchGradCAM1D:
    """1D Grad-CAM implementation for PyTorch ECG models.

    Generates heatmaps highlighting which regions of the ECG signal
    were most important for the model's predictions.

    Attributes:
        model: The trained PyTorch model.
        target_layer: The target convolutional layer for Grad-CAM.
    """

    def __init__(
        self,
        model: 'torch.nn.Module',
        target_layer: 'torch.nn.Module'
    ):
        """Initialize PyTorch Grad-CAM.

        Args:
            model: Trained PyTorch model.
            target_layer: Target convolutional layer (typically the last conv layer).
        """
        if not HAS_PYTORCH:
            raise RuntimeError("PyTorch is required for PyTorchGradCAM1D but not installed.")

        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None

        # Register hooks
        self._register_hooks()

    def _register_hooks(self) -> None:
        """Register forward and backward hooks on the target layer."""
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def compute_heatmap(
        self,
        input_tensor: 'torch.Tensor',
        class_idx: Optional[int] = None
    ) -> np.ndarray:
        """Compute Grad-CAM heatmap for PyTorch model.

        Args:
            input_tensor: Input ECG signal tensor of shape (1, timesteps, 1) or (batch, timesteps, 1).
            class_idx: Class index for attribution. If None, uses predicted class.

        Returns:
            Heatmap of shape (timesteps,) as numpy array.
        """
        self.model.eval()

        # Ensure input is on correct device
        device = next(self.model.parameters()).device
        input_tensor = input_tensor.to(device)

        # Forward pass
        output = self.model(input_tensor)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        # Backward pass for specific class
        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, class_idx] = 1
        output.backward(gradient=one_hot, retain_graph=True)

        # Get activations and gradients
        activations = self.activations  # Shape: (batch, channels, time)
        gradients = self.gradients      # Shape: (batch, channels, time)

        # Global average pooling of gradients
        pooled_grads = torch.mean(gradients, dim=(0, 2))  # Shape: (channels,)

        # Weight activations by pooled gradients
        weighted_activations = activations[0] * pooled_grads.unsqueeze(1)  # Shape: (channels, time)

        # Sum over channels
        heatmap = torch.sum(weighted_activations, dim=0)  # Shape: (time,)

        # ReLU
        heatmap = F.relu(heatmap)

        # Normalize
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()

        return heatmap.cpu().numpy()

    def superimpose(
        self,
        signal: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.5
    ) -> Tuple:
        """Superimpose heatmap on ECG signal.

        Args:
            signal: Original ECG signal.
            heatmap: Computed heatmap.
            alpha: Transparency factor.

        Returns:
            matplotlib figure and axes with heatmap overlay.
        """
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors

        # Resample heatmap to match signal length if needed
        if len(heatmap) != len(signal):
            from scipy import interpolate
            x_orig = np.linspace(0, 1, len(heatmap))
            x_new = np.linspace(0, 1, len(signal))
            f = interpolate.interp1d(x_orig, heatmap, kind='linear')
            heatmap = f(x_new)

        # Create RGB image
        fig, ax = plt.subplots(figsize=(12, 3))

        # Plot signal with heatmap overlay
        x = np.arange(len(signal))

        # Color the signal based on heatmap
        colors = plt.cm.jet(heatmap)

        for i in range(len(signal) - 1):
            ax.plot(x[i:i+2], signal[i:i+2], color=colors[i], linewidth=1.5)

        ax.set_xlabel('Time (samples)')
        ax.set_ylabel('Amplitude (mV)')
        ax.set_title('ECG with Grad-CAM Visualization')

        plt.tight_layout()
        return fig, ax


def generate_class_activation_map(
    model,
    input_signal: np.ndarray,
    class_idx: int,
    layer_name: str = 'block3_conv'
) -> np.ndarray:
    """Generate class activation map for a given input (TensorFlow/Keras).

    Convenience function for quick Grad-CAM generation.

    Args:
        model: Trained Keras model.
        input_signal: Input ECG signal.
        class_idx: Target class index.
        layer_name: Name of last conv layer.

    Returns:
        Heatmap array.
    """
    if not HAS_TENSORFLOW:
        raise RuntimeError("TensorFlow is required but not installed.")
    gradcam = GradCAM1D(model, layer_name)
    return gradcam.compute_heatmap(input_signal, class_idx)


def generate_class_activation_map_pytorch(
    model: 'torch.nn.Module',
    target_layer: 'torch.nn.Module',
    input_signal: np.ndarray,
    class_idx: int
) -> np.ndarray:
    """Generate class activation map for a given input (PyTorch).

    Convenience function for quick Grad-CAM generation.

    Args:
        model: Trained PyTorch model.
        target_layer: Target convolutional layer.
        input_signal: Input ECG signal (batch, timesteps, 1) or (timesteps, 1).
        class_idx: Target class index.

    Returns:
        Heatmap array.
    """
    if not HAS_PYTORCH:
        raise RuntimeError("PyTorch is required but not installed.")
    gradcam = PyTorchGradCAM1D(model, target_layer)

    # Ensure proper shape for PyTorch (batch, channels, timesteps)
    if input_signal.ndim == 2:
        input_signal = input_signal[np.newaxis, ...]  # Add batch dim
    if input_signal.shape[-1] == 1 and input_signal.shape[1] != 1:
        # Convert from (batch, timesteps, 1) to (batch, 1, timesteps)
        input_signal = input_signal.transpose(0, 2, 1)

    input_tensor = torch.tensor(input_signal, dtype=torch.float32)
    return gradcam.compute_heatmap(input_tensor, class_idx)
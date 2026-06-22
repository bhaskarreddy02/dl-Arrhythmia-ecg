import tensorflow as tf
from tensorflow.keras import layers, models

def attention_gate(x, g, inter_filters):
    """
    1D Attention Gate module.
    x: skip connection from encoder
    g: gating signal from decoder
    inter_filters: number of filters in intermediate space
    """
    # Get shape info
    theta_x = layers.Conv1D(inter_filters, kernel_size=1, strides=1, padding="same")(x)
    phi_g = layers.Conv1D(inter_filters, kernel_size=1, strides=1, padding="same")(g)
    
    # Add theta_x and phi_g
    concat = layers.add([theta_x, phi_g])
    act = layers.Activation('relu')(concat)
    
    # Sigmoid activation to get attention coefficients
    psi = layers.Conv1D(1, kernel_size=1, strides=1, padding="same", activation='sigmoid')(act)
    
    # Multiply skip connection by attention coefficients
    out = layers.multiply([x, psi])
    return out

def attention_unet(input_shape=(512, 12), num_classes=4):
    """
    1D Attention U-Net model for ECG segmentation.
    input_shape: (length, channels) -> (512, 12)
    num_classes: 4 classes (0: Background, 1: P-wave, 2: QRS-complex, 3: T-wave)
    """
    inputs = layers.Input(shape=input_shape)
    
    # Encoder Block 1
    conv1 = layers.Conv1D(32, 3, padding="same", activation="relu")(inputs)
    conv1 = layers.Conv1D(32, 3, padding="same", activation="relu")(conv1)
    pool1 = layers.MaxPooling1D(2)(conv1) # shape: (256, 32)
    
    # Encoder Block 2
    conv2 = layers.Conv1D(64, 3, padding="same", activation="relu")(pool1)
    conv2 = layers.Conv1D(64, 3, padding="same", activation="relu")(conv2)
    pool2 = layers.MaxPooling1D(2)(conv2) # shape: (128, 64)
    
    # Encoder Block 3
    conv3 = layers.Conv1D(128, 3, padding="same", activation="relu")(pool2)
    conv3 = layers.Conv1D(128, 3, padding="same", activation="relu")(conv3)
    pool3 = layers.MaxPooling1D(2)(conv3) # shape: (64, 128)
    
    # Bottleneck (Bridge)
    conv_bridge = layers.Conv1D(256, 3, padding="same", activation="relu")(pool3)
    conv_bridge = layers.Conv1D(256, 3, padding="same", activation="relu")(conv_bridge) # shape: (64, 256)
    
    # Decoder Block 3
    up3 = layers.UpSampling1D(size=2)(conv_bridge) # shape: (128, 256)
    up3 = layers.Conv1D(128, 2, padding="same", activation="relu")(up3) # shape: (128, 128)
    att3 = attention_gate(x=conv3, g=up3, inter_filters=128)
    merge3 = layers.concatenate([up3, att3], axis=-1) # shape: (128, 256)
    dec3 = layers.Conv1D(128, 3, padding="same", activation="relu")(merge3)
    dec3 = layers.Conv1D(128, 3, padding="same", activation="relu")(dec3)
    
    # Decoder Block 2
    up2 = layers.UpSampling1D(size=2)(dec3) # shape: (256, 128)
    up2 = layers.Conv1D(64, 2, padding="same", activation="relu")(up2) # shape: (256, 64)
    att2 = attention_gate(x=conv2, g=up2, inter_filters=64)
    merge2 = layers.concatenate([up2, att2], axis=-1) # shape: (256, 128)
    dec2 = layers.Conv1D(64, 3, padding="same", activation="relu")(merge2)
    dec2 = layers.Conv1D(64, 3, padding="same", activation="relu")(dec2)
    
    # Decoder Block 1
    up1 = layers.UpSampling1D(size=2)(dec2) # shape: (512, 64)
    up1 = layers.Conv1D(32, 2, padding="same", activation="relu")(up1) # shape: (512, 32)
    att1 = attention_gate(x=conv1, g=up1, inter_filters=32)
    merge1 = layers.concatenate([up1, att1], axis=-1) # shape: (512, 64)
    dec1 = layers.Conv1D(32, 3, padding="same", activation="relu")(merge1)
    dec1 = layers.Conv1D(32, 3, padding="same", activation="relu")(dec1)
    
    # Output Layer
    outputs = layers.Conv1D(num_classes, 1, activation="softmax")(dec1) # shape: (512, 4)
    
    model = models.Model(inputs=inputs, outputs=outputs, name="Attention_UNet_1D")
    return model

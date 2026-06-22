import sys
import os
import glob
import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks

# Add paths to sys.path
sys.path.append("unet-seg")
import unet_model
import delineator
import wfdb

def load_unet_data(data_dir=r"12leaddata/files", num_records=12, segment_len=512):
    """
    Generate segments and masks for training the U-Net.
    """
    hea_files = glob.glob(os.path.join(data_dir, "*.hea"))
    record_ids = [os.path.splitext(os.path.basename(f))[0] for f in hea_files]
    record_ids.sort()
    record_ids = record_ids[:num_records]
    
    print("Loading data from records:", record_ids)
    
    X_segments = []
    y_segments = []
    
    for rid in record_ids:
        record_path = os.path.join(data_dir, rid)
        record = wfdb.rdrecord(record_path)
        annotation = wfdb.rdann(record_path, "atr")
        
        sig = record.p_signal
        fs = record.fs
        ann_samples = annotation.sample
        
        num_samples = len(sig)
        num_seg = num_samples // segment_len
        
        for i in range(num_seg):
            start = i * segment_len
            end = start + segment_len
            sig_segment = sig[start:end]
            
            # Find R-peaks in this segment
            r_peaks = [int(s - start) for s in ann_samples if start <= s < end]
            
            # Keep only segments with 1 to 4 R-peaks to ensure rich data
            if 1 <= len(r_peaks) <= 4:
                mask = delineator.delineate_segment(sig_segment, r_peaks, fs)
                
                # Z-score normalization for segment
                mean = np.mean(sig_segment, axis=0, keepdims=True)
                std = np.std(sig_segment, axis=0, keepdims=True) + 1e-8
                sig_norm = (sig_segment - mean) / std
                
                X_segments.append(sig_norm)
                y_segments.append(mask)
                
    X = np.array(X_segments, dtype=np.float32)
    y = np.array(y_segments, dtype=np.int32)
    
    print(f"Total extracted segments: {len(X)}")
    return X, y

def train():
    X, y = load_unet_data()
    
    # Shuffle and sample 1500 segments to keep CPU training time under 1-2 minutes
    np.random.seed(42)
    indices = np.arange(len(X))
    np.random.shuffle(indices)
    
    sample_size = min(1500, len(X))
    indices = indices[:sample_size]
    X = X[indices]
    y = y[indices]
    
    print(f"Sampled {len(X)} segments for training.")
    
    # One-hot encode targets
    y_oh = tf.keras.utils.to_categorical(y, num_classes=4)
    
    # Split train/val
    split = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y_oh[:split], y_oh[split:]
    
    model = unet_model.attention_unet(input_shape=(512, 12), num_classes=4)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    model.summary()
    
    model_path = os.path.join("unet-seg", "unetmodel.h5")
    
    cb = [
        callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        callbacks.ModelCheckpoint(filepath=model_path, monitor="val_loss", save_best_only=True)
    ]
    
    print("Starting Attention U-Net training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=5,
        batch_size=64,
        callbacks=cb,
        verbose=1
    )
    
    print("Attention U-Net training completed successfully!")
    print(f"Saved best model to {model_path}")

if __name__ == "__main__":
    train()

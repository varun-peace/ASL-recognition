
"""
ASL Recognition Model Training Script
Trains CNN and LSTM models on collected hand landmark data
"""

import tensorflow as tf
import numpy as np
import json
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from datetime import datetime
import argparse

class ASLModelTrainer:
    def __init__(self, data_path="data/raw", model_output_path="models"):
        self.data_path = data_path
        self.model_output_path = model_output_path
        self.asl_letters = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", 
                           "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"]

        # Ensure output directory exists
        os.makedirs(model_output_path, exist_ok=True)

    def load_dataset(self, dataset_file="complete_asl_dataset.json"):
        """Load and preprocess the ASL dataset"""
        filepath = os.path.join(self.data_path, dataset_file)

        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Dataset file not found: {filepath}")

        print(f"Loading dataset from {filepath}")

        with open(filepath, 'r') as f:
            data = json.load(f)

        # Extract features and labels
        X = []
        y = []

        for sample in data:
            landmarks = sample['landmarks']
            label = sample['label']

            # Flatten landmarks to 1D array (21 * 3 = 63 features)
            features = np.array(landmarks).flatten()

            X.append(features)
            y.append(label)

        X = np.array(X)
        y = np.array(y)

        print(f"Loaded {len(X)} samples with {X.shape[1]} features each")
        print(f"Unique labels: {len(np.unique(y))}")

        return X, y

    def preprocess_data(self, X, y, test_size=0.2, val_size=0.1):
        """Preprocess data for training"""
        # Encode labels
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)

        # Convert to categorical
        num_classes = len(self.asl_letters)
        y_categorical = tf.keras.utils.to_categorical(y_encoded, num_classes)

        # Split data
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y_categorical, test_size=test_size, random_state=42, stratify=y_encoded
        )

        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size/(1-test_size), random_state=42
        )

        # Normalize features
        mean = X_train.mean(axis=0)
        std = X_train.std(axis=0)

        X_train = (X_train - mean) / (std + 1e-8)
        X_val = (X_val - mean) / (std + 1e-8)
        X_test = (X_test - mean) / (std + 1e-8)

        print(f"Training set: {X_train.shape}")
        print(f"Validation set: {X_val.shape}")
        print(f"Test set: {X_test.shape}")

        # Save preprocessing parameters
        preprocessing_params = {
            'mean': mean.tolist(),
            'std': std.tolist(),
            'label_encoder_classes': label_encoder.classes_.tolist()
        }

        with open(os.path.join(self.model_output_path, 'preprocessing_params.json'), 'w') as f:
            json.dump(preprocessing_params, f, indent=2)

        return (X_train, X_val, X_test), (y_train, y_val, y_test), label_encoder

    def create_cnn_model(self, input_shape, num_classes):
        """Create CNN model for ASL recognition"""
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=input_shape),

            # Reshape for 1D CNN
            tf.keras.layers.Reshape((input_shape[0], 1)),

            # Convolutional layers
            tf.keras.layers.Conv1D(64, 3, activation='relu', padding='same'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling1D(2),
            tf.keras.layers.Dropout(0.3),

            tf.keras.layers.Conv1D(128, 3, activation='relu', padding='same'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling1D(2),
            tf.keras.layers.Dropout(0.3),

            tf.keras.layers.Conv1D(256, 3, activation='relu', padding='same'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.GlobalAveragePooling1D(),

            # Dense layers
            tf.keras.layers.Dense(512, activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.5),

            tf.keras.layers.Dense(256, activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.5),

            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dropout(0.3),

            tf.keras.layers.Dense(num_classes, activation='softmax')
        ])

        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        return model

    def create_lstm_model(self, sequence_length, num_features, num_classes):
        """Create LSTM model for temporal ASL recognition"""
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(sequence_length, num_features)),

            # LSTM layers
            tf.keras.layers.LSTM(128, return_sequences=True, dropout=0.3),
            tf.keras.layers.LSTM(64, return_sequences=True, dropout=0.3),
            tf.keras.layers.LSTM(32, dropout=0.3),

            # Dense layers
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(64, activation='relu'),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(num_classes, activation='softmax')
        ])

        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        return model

    def create_hybrid_model(self, input_shape, num_classes):
        """Create hybrid CNN-LSTM model"""
        # Input layer
        inputs = tf.keras.layers.Input(shape=input_shape)

        # CNN branch
        x1 = tf.keras.layers.Reshape((input_shape[0], 1))(inputs)
        x1 = tf.keras.layers.Conv1D(64, 3, activation='relu', padding='same')(x1)
        x1 = tf.keras.layers.BatchNormalization()(x1)
        x1 = tf.keras.layers.MaxPooling1D(2)(x1)
        x1 = tf.keras.layers.Conv1D(128, 3, activation='relu', padding='same')(x1)
        x1 = tf.keras.layers.BatchNormalization()(x1)
        cnn_features = tf.keras.layers.GlobalAveragePooling1D()(x1)

        # Dense branch for spatial features
        x2 = tf.keras.layers.Dense(256, activation='relu')(inputs)
        x2 = tf.keras.layers.BatchNormalization()(x2)
        x2 = tf.keras.layers.Dropout(0.3)(x2)
        x2 = tf.keras.layers.Dense(128, activation='relu')(x2)
        spatial_features = tf.keras.layers.Dropout(0.3)(x2)

        # Combine features
        combined = tf.keras.layers.concatenate([cnn_features, spatial_features])

        # Final layers
        x = tf.keras.layers.Dense(512, activation='relu')(combined)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(0.5)(x)
        x = tf.keras.layers.Dense(256, activation='relu')(x)
        x = tf.keras.layers.Dropout(0.3)(x)
        outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)

        model = tf.keras.Model(inputs=inputs, outputs=outputs)

        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        return model

    def train_model(self, model, X_train, y_train, X_val, y_val, epochs=100, batch_size=32):
        """Train the model with callbacks"""
        # Callbacks
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=15,
                restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=7,
                min_lr=1e-7
            ),
            tf.keras.callbacks.ModelCheckpoint(
                os.path.join(self.model_output_path, 'best_model.h5'),
                monitor='val_accuracy',
                save_best_only=True
            )
        ]

        # Data augmentation for landmarks (small random noise)
        def add_noise(x, y):
            noise = tf.random.normal(tf.shape(x), stddev=0.01)
            return x + noise, y

        train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))
        train_ds = train_ds.batch(batch_size)
        train_ds = train_ds.map(add_noise)
        train_ds = train_ds.prefetch(tf.data.AUTOTUNE)

        val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val))
        val_ds = val_ds.batch(batch_size)
        val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

        # Train model
        history = model.fit(
            train_ds,
            epochs=epochs,
            validation_data=val_ds,
            callbacks=callbacks,
            verbose=1
        )

        return history

    def evaluate_model(self, model, X_test, y_test, label_encoder):
        """Evaluate model performance"""
        # Predictions
        y_pred = model.predict(X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true_classes = np.argmax(y_test, axis=1)

        # Classification report
        report = classification_report(
            y_true_classes, y_pred_classes,
            target_names=self.asl_letters,
            output_dict=True
        )

        print("Classification Report:")
        print(classification_report(
            y_true_classes, y_pred_classes,
            target_names=self.asl_letters
        ))

        # Confusion matrix
        cm = confusion_matrix(y_true_classes, y_pred_classes)

        # Plot confusion matrix
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.asl_letters,
                   yticklabels=self.asl_letters)
        plt.title('ASL Recognition Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.savefig(os.path.join(self.model_output_path, 'confusion_matrix.png'))
        plt.close()

        # Save evaluation results
        evaluation_results = {
            'accuracy': float(report['accuracy']),
            'macro_avg': report['macro avg'],
            'weighted_avg': report['weighted avg'],
            'per_class': report,
            'confusion_matrix': cm.tolist(),
            'evaluation_date': datetime.now().isoformat()
        }

        with open(os.path.join(self.model_output_path, 'evaluation_results.json'), 'w') as f:
            json.dump(evaluation_results, f, indent=2)

        return evaluation_results

    def plot_training_history(self, history):
        """Plot training history"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

        # Accuracy
        ax1.plot(history.history['accuracy'], label='Training Accuracy')
        ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)

        # Loss
        ax2.plot(history.history['loss'], label='Training Loss')
        ax2.plot(history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()
        plt.savefig(os.path.join(self.model_output_path, 'training_history.png'))
        plt.close()

    def convert_to_tfjs(self, model_path, output_path):
        """Convert trained model to TensorFlow.js format"""
        import subprocess

        try:
            cmd = [
                'tensorflowjs_converter',
                '--input_format', 'keras',
                model_path,
                output_path
            ]

            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            print(f"Model converted to TensorFlow.js format: {output_path}")

        except subprocess.CalledProcessError as e:
            print(f"Error converting model to TensorFlow.js: {e}")
            print("Make sure tensorflowjs is installed: pip install tensorflowjs")

    def train_complete_pipeline(self, model_type='hybrid', epochs=100):
        """Complete training pipeline"""
        print("Starting ASL Recognition Model Training Pipeline")
        print("=" * 60)

        # Load and preprocess data
        X, y = self.load_dataset()
        (X_train, X_val, X_test), (y_train, y_val, y_test), label_encoder = self.preprocess_data(X, y)

        # Create model
        input_shape = (X_train.shape[1],)
        num_classes = len(self.asl_letters)

        print(f"\nCreating {model_type} model...")
        if model_type == 'cnn':
            model = self.create_cnn_model(input_shape, num_classes)
        elif model_type == 'hybrid':
            model = self.create_hybrid_model(input_shape, num_classes)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")

        print(f"Model created with {model.count_params():,} parameters")
        model.summary()

        # Train model
        print("\nStarting training...")
        history = self.train_model(model, X_train, y_train, X_val, y_val, epochs=epochs)

        # Plot training history
        self.plot_training_history(history)

        # Load best model
        best_model = tf.keras.models.load_model(
            os.path.join(self.model_output_path, 'best_model.h5')
        )

        # Evaluate model
        print("\nEvaluating model...")
        results = self.evaluate_model(best_model, X_test, y_test, label_encoder)

        # Save final model
        final_model_path = os.path.join(self.model_output_path, f'asl_{model_type}_model.h5')
        best_model.save(final_model_path)

        # Convert to TensorFlow.js
        tfjs_output_path = os.path.join(self.model_output_path, 'tfjs_model')
        self.convert_to_tfjs(final_model_path, tfjs_output_path)

        print(f"\n✅ Training completed!")
        print(f"Final accuracy: {results['accuracy']:.4f}")
        print(f"Model saved to: {final_model_path}")
        print(f"TensorFlow.js model: {tfjs_output_path}")

        return best_model, results

def main():
    parser = argparse.ArgumentParser(description='ASL Model Training')
    parser.add_argument('--data-path', default='data/raw',
                       help='Path to dataset directory')
    parser.add_argument('--model-output', default='models',
                       help='Model output directory')
    parser.add_argument('--model-type', choices=['cnn', 'hybrid'], default='hybrid',
                       help='Type of model to train')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')

    args = parser.parse_args()

    trainer = ASLModelTrainer(args.data_path, args.model_output)
    model, results = trainer.train_complete_pipeline(args.model_type, args.epochs)

if __name__ == "__main__":
    main()

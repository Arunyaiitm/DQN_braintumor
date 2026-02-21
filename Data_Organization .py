"""
Brain Tumor Data Preprocessing for Q-Learning
Prepares MRI images for tumor detection using reinforcement learning
"""

import os
import numpy as np
from PIL import Image
import random
from pathlib import Path
import matplotlib.pyplot as plt
from collections import defaultdict

class BrainTumorDataPreprocessor:
    """
    Loads and prepares brain MRI images for Q-learning tumor detection
    """
    
    def __init__(self, base_path):
        """
        Set up the preprocessor with your data folder path
        
        Args:
            base_path: Path to your BTL23 folder
        """
        self.base_path = Path(base_path)
        self.training_path = self.base_path / "Training_png"
        
        print("Brain Tumor Data Preprocessor")
        print("Organizing patient data...")
        
        # Group all patient folders together
        self.patients = self._organize_patients()
        
        # Empty lists to store processed data
        self.training_data = []
        self.testing_data = []
    
    def _organize_patients(self):
        """
        Groups folders by patient ID since each patient has multiple folders
        (one for T1c scan, one for segmentation, etc.)
        """
        all_folders = list(self.training_path.iterdir())
        patients = defaultdict(dict)
        
        # Go through each folder
        for folder in all_folders:
            if folder.is_dir():
                # Split folder name like "BraTS-GLI-01234-000-t1c"
                parts = folder.name.split('-')
                
                if len(parts) >= 5:
                    # Last part is scan type (t1c, seg, etc.)
                    sequence_type = parts[-1]
                    # Everything else is the patient ID
                    patient_id = '-'.join(parts[:-1])
                    
                    # Store this folder under the patient's ID
                    patients[patient_id][sequence_type] = folder
        
        # Convert to list of patient records
        patient_list = []
        for patient_id, sequences in patients.items():
            # Make sure patient has both T1c and segmentation
            if 't1c' in sequences and 'seg' in sequences:
                patient_list.append({
                    'patient_id': patient_id,
                    't1c_folder': sequences['t1c'],
                    'seg_folder': sequences['seg']
                })
        
        print(f"Found {len(patient_list)} patients with complete data")
        return patient_list
    
    def select_and_process_patients(self, n_patients=60, train_split=30):
        """
        Main function that processes patients and splits them into training/testing
        
        Args:
            n_patients: How many patients to process
            train_split: How many go to training (rest go to testing)
        """
        print(f"\nProcessing {n_patients} patients...")
        print(f"Training: {train_split}, Testing: {n_patients - train_split}")
        
        # Make sure we don't request more patients than we have
        if n_patients > len(self.patients):
            n_patients = len(self.patients)
            print(f"Note: Only {n_patients} patients available")
        
        # Randomly select patients to avoid bias
        selected = random.sample(self.patients, n_patients)
        
        # Process each selected patient
        successful = 0
        for i, patient_info in enumerate(selected):
            patient_id = patient_info['patient_id']
            print(f"\n[{i+1}/{n_patients}] {patient_id}")
            
            # Find the slice with the clearest tumor
            best_slice = self._find_best_slice(patient_info)
            
            if best_slice is None:
                print("  No good slice found")
                continue
            
            slice_num, tumor_pixels = best_slice
            print(f"  Slice {slice_num}: {tumor_pixels} tumor pixels")
            
            # Load the brain scan and tumor mask
            images = self._load_images(patient_info, slice_num)
            
            if images is None:
                print("  Failed to load images")
                continue
            
            t1c_image, seg_mask = images
            
            # Store all the data for this patient
            data_entry = {
                'patient_id': patient_id,
                'slice_num': slice_num,
                't1c_image': t1c_image,      # The brain scan
                'seg_mask': seg_mask,        # Where the tumor is
                'tumor_pixels': tumor_pixels  # How big the tumor is
            }
            
            # First patients go to training, rest to testing
            if successful < train_split:
                self.training_data.append(data_entry)
                print("  Added to training")
            else:
                self.testing_data.append(data_entry)
                print("  Added to testing")
            
            successful += 1
        
        # Print summary
        print(f"\nProcessing complete!")
        print(f"Training samples: {len(self.training_data)}")
        print(f"Testing samples: {len(self.testing_data)}")
        
        return self.training_data, self.testing_data
    
    def _find_best_slice(self, patient_info, slice_range=(60, 100)):
        """
        Finds which brain slice has the biggest/clearest tumor
        
        We check slices 60-100 because that's the middle of the brain
        where tumors usually appear
        """
        seg_folder = patient_info['seg_folder'] / 'vol' / 'images'
        patient_id = patient_info['patient_id']
        
        if not seg_folder.exists():
            return None
        
        best_slice_num = None
        max_tumor_pixels = 0
        
        # Check each slice in the middle brain region
        for slice_num in range(slice_range[0], slice_range[1] + 1):
            # Build the filename (your files use 3 digits like 075 not 75)
            filename = f"{patient_id}-seg_vol_axial_{slice_num:03d}.png"
            seg_path = seg_folder / filename
            
            if seg_path.exists():
                # Load the segmentation image
                seg_img = Image.open(seg_path).convert('L')
                seg_array = np.array(seg_img)
                
                # Count how many pixels are tumor (non-zero pixels)
                tumor_pixels = np.sum(seg_array > 0)
                
                # Keep track of which slice has the most tumor
                if tumor_pixels > max_tumor_pixels:
                    max_tumor_pixels = tumor_pixels
                    best_slice_num = slice_num
        
        # Only return if we found a decent-sized tumor (at least 50 pixels)
        if max_tumor_pixels >= 50:
            return (best_slice_num, max_tumor_pixels)
        else:
            return None
    
    def _load_images(self, patient_info, slice_num):
        """
        Loads the brain scan (T1c) and tumor mask (segmentation) for a specific slice
        """
        patient_id = patient_info['patient_id']
        
        # Build the filenames
        t1c_filename = f"{patient_id}-t1c_vol_axial_{slice_num:03d}.png"
        seg_filename = f"{patient_id}-seg_vol_axial_{slice_num:03d}.png"
        
        t1c_path = patient_info['t1c_folder'] / 'vol' / 'images' / t1c_filename
        seg_path = patient_info['seg_folder'] / 'vol' / 'images' / seg_filename
        
        # Make sure both files exist
        if not t1c_path.exists() or not seg_path.exists():
            return None
        
        try:
            # Load T1c brain scan
            t1c_img = Image.open(t1c_path).convert('L')  # L = grayscale
            t1c_array = np.array(t1c_img, dtype=np.float32)
            t1c_array = t1c_array / 255.0  # Scale to 0-1 range
            
            # Load tumor mask
            seg_img = Image.open(seg_path).convert('L')
            seg_array = np.array(seg_img, dtype=np.float32)
            seg_array = (seg_array > 0).astype(np.float32)  # Make binary: 0 or 1
            
            # Make sure images are 240x240 pixels
            if t1c_array.shape != (240, 240):
                t1c_img = t1c_img.resize((240, 240))
                t1c_array = np.array(t1c_img, dtype=np.float32) / 255.0
            
            if seg_array.shape != (240, 240):
                seg_img = seg_img.resize((240, 240))
                seg_array = (np.array(seg_img) > 0).astype(np.float32)
            
            return (t1c_array, seg_array)
            
        except Exception as e:
            print(f"Error loading: {e}")
            return None
    
    def save_sample_images(self, n_samples=2):
        """
        Saves example images to check everything loaded correctly
        """
        if not self.training_data:
            print("No data to visualize")
            return
        
        # Pick random samples to show
        samples = random.sample(self.training_data, min(n_samples, len(self.training_data)))
        
        # Create a figure with 4 columns per sample
        fig, axes = plt.subplots(n_samples, 4, figsize=(16, 4*n_samples))
        if n_samples == 1:
            axes = axes.reshape(1, -1)
        
        for i, sample in enumerate(samples):
            # Column 1: Brain scan
            axes[i, 0].imshow(sample['t1c_image'], cmap='gray')
            axes[i, 0].set_title('Brain Scan (T1c)')
            axes[i, 0].axis('off')
            
            # Column 2: Tumor mask
            axes[i, 1].imshow(sample['seg_mask'], cmap='hot')
            axes[i, 1].set_title('Tumor Location')
            axes[i, 1].axis('off')
            
            # Column 3: Both overlaid
            axes[i, 2].imshow(sample['t1c_image'], cmap='gray')
            axes[i, 2].imshow(sample['seg_mask'], cmap='Reds', alpha=0.3)
            axes[i, 2].set_title('Overlay')
            axes[i, 2].axis('off')
            
            # Column 4: Show the 4x4 grid for Q-learning
            axes[i, 3].imshow(sample['t1c_image'], cmap='gray')
            axes[i, 3].set_title('Q-Learning Grid')
            
            # Draw grid lines
            for j in range(1, 4):
                axes[i, 3].axhline(y=j*60, color='lime', linewidth=1)
                axes[i, 3].axvline(x=j*60, color='lime', linewidth=1)
            
            # Number each grid position
            for row in range(4):
                for col in range(4):
                    position = row * 4 + col
                    axes[i, 3].text(col*60 + 30, row*60 + 30, str(position),
                                   color='yellow', fontsize=10, ha='center')
            axes[i, 3].axis('off')
        
        # Save the figure
        plt.tight_layout()
        plt.savefig('sample_data.png', dpi=100)
        plt.close()
        print("Sample images saved to 'sample_data.png'")
    
    def show_statistics(self):
        """
        Print summary statistics about the data
        """
        if self.training_data:
            tumor_sizes = [d['tumor_pixels'] for d in self.training_data]
            print(f"\nTraining Data Statistics:")
            print(f"  Number of samples: {len(self.training_data)}")
            print(f"  Average tumor size: {np.mean(tumor_sizes):.0f} pixels")
            print(f"  Smallest tumor: {np.min(tumor_sizes):.0f} pixels")
            print(f"  Largest tumor: {np.max(tumor_sizes):.0f} pixels")
        
        if self.testing_data:
            tumor_sizes = [d['tumor_pixels'] for d in self.testing_data]
            print(f"\nTesting Data Statistics:")
            print(f"  Number of samples: {len(self.testing_data)}")
            print(f"  Average tumor size: {np.mean(tumor_sizes):.0f} pixels")
            print(f"  Smallest tumor: {np.min(tumor_sizes):.0f} pixels")
            print(f"  Largest tumor: {np.max(tumor_sizes):.0f} pixels")


# Run the preprocessing
if __name__ == "__main__":
    # Your data folder path
    DATA_PATH = "/Users/arunyahooda/Desktop/BTL23"
    
    # Create the preprocessor
    preprocessor = BrainTumorDataPreprocessor(DATA_PATH)
    
    # Process 10 patients (7 training, 3 testing)
    # Change to (100, 70) when ready for full dataset
    train_data, test_data = preprocessor.select_and_process_patients(
        n_patients=10,
        train_split=7
    )
    
    # Save some example images to check
    preprocessor.save_sample_images(n_samples=2)
    
    # Show statistics
    preprocessor.show_statistics()
    
    print("\nData preprocessing complete! Ready for Q-learning.")
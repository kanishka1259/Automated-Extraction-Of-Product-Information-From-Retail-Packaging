import os
import json
import matplotlib.pyplot as plt
from PIL import Image

def visualize_groups(groups_json, image_dir, num_groups=5):
    if not os.path.exists(groups_json):
        print(f"File {groups_json} not found. Run the audit pipeline first.")
        return
        
    with open(groups_json, 'r', encoding='utf-8') as f:
        group_summary = json.load(f)
        
    # Filter out singleton groups for more interesting visualization, or just sort by size
    groups = sorted(group_summary.items(), key=lambda x: len(x[1]), reverse=True)
    
    # Take top N groups
    groups = groups[:num_groups]
    
    for group_id, filenames in groups:
        n_images = len(filenames)
        print(f"Rendering {group_id} ({n_images} images)")
        
        # Create a grid for this group
        fig, axes = plt.subplots(1, n_images, figsize=(3 * n_images, 4))
        if n_images == 1:
            axes = [axes]
            
        fig.suptitle(f"{group_id}", fontsize=16)
        
        for ax, fname in zip(axes, filenames):
            path = os.path.join(image_dir, fname)
            try:
                img = Image.open(path).convert('RGB')
                ax.imshow(img)
            except Exception as e:
                ax.set_title("Error")
            ax.axis('off')
            ax.set_title(fname[:15] + "..." if len(fname) > 15 else fname, fontsize=8)
            
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    visualize_groups('groups.json', 'dataset', num_groups=5)

#!/usr/bin/env python3
"""
Create better sample images for 3D reconstruction testing.
"""

import numpy as np
import cv2
import os

def create_better_sample_images():
    """Create sample images with better features for 3D reconstruction."""
    print("Creating better sample images...")
    
    # Create output directory
    os.makedirs("data/input_images", exist_ok=True)
    
    # Create images with more complex scenes and better features
    for i in range(5):
        # Create a larger image with more detail
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        
        # Add background gradient (fixed to stay within uint8 bounds)
        for y in range(720):
            for x in range(1280):
                b = min(255, 50 + y//8)
                g = min(255, 50 + x//16)
                r = min(255, 100 + (x+y)//12)
                img[y, x] = [b, g, r]
        
        # Add different objects based on view
        if i == 0:
            # Front view - building with windows
            cv2.rectangle(img, (300, 200), (800, 600), (120, 120, 120), -1)
            # Windows
            for row in range(4):
                for col in range(5):
                    x = 350 + col * 80
                    y = 250 + row * 80
                    cv2.rectangle(img, (x, y), (x+50, y+50), (200, 200, 100), -1)
            # Door
            cv2.rectangle(img, (550, 500), (650, 600), (80, 40, 20), -1)
            
        elif i == 1:
            # Side view - same building from angle
            cv2.rectangle(img, (400, 250), (900, 650), (100, 100, 100), -1)
            # Windows at angle
            for row in range(4):
                for col in range(5):
                    x = 450 + col * 80
                    y = 300 + row * 80
                    cv2.rectangle(img, (x, y), (x+50, y+50), (180, 180, 80), -1)
            # Door at angle
            cv2.rectangle(img, (650, 550), (750, 650), (60, 30, 15), -1)
            
        elif i == 2:
            # Top view - roof
            cv2.rectangle(img, (350, 300), (850, 700), (80, 80, 80), -1)
            # Chimney
            cv2.rectangle(img, (700, 350), (750, 450), (60, 60, 60), -1)
            # Skylight
            cv2.ellipse(img, (600, 500), (80, 60), 0, 0, 360, (150, 150, 150), -1)
            
        elif i == 3:
            # Corner view
            cv2.rectangle(img, (350, 250), (850, 650), (110, 110, 110), -1)
            # Windows
            for row in range(3):
                for col in range(4):
                    x = 400 + col * 100
                    y = 300 + row * 100
                    cv2.rectangle(img, (x, y), (x+60, y+60), (190, 190, 90), -1)
            # Corner detail
            cv2.line(img, (350, 250), (850, 650), (50, 50, 50), 3)
            
        else:
            # Back view
            cv2.rectangle(img, (300, 200), (800, 600), (130, 130, 130), -1)
            # Back windows
            for row in range(4):
                for col in range(3):
                    x = 400 + col * 120
                    y = 250 + row * 80
                    cv2.rectangle(img, (x, y), (x+80, y+50), (210, 210, 110), -1)
            # Back door
            cv2.rectangle(img, (550, 450), (650, 600), (90, 45, 25), -1)
        
        # Add some ground/floor
        cv2.rectangle(img, (0, 600), (1280, 720), (40, 80, 40), -1)
        
        # Add some texture/noise to make features more detectable
        noise = np.random.randint(0, 30, (720, 1280, 3), dtype=np.uint8)
        img = cv2.add(img, noise)
        
        # Add text
        cv2.putText(img, f"View {i+1}", (50, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
        
        # Save image
        filename = f"data/input_images/sample_view_{i+1:02d}.jpg"
        cv2.imwrite(filename, img)
        print(f"  Created {filename}")
    
    print("Better sample images created successfully!")

if __name__ == "__main__":
    create_better_sample_images() 
import cv2

def create_test_blur(image_path, output_path, blur_level=7):
    # Load your original image
    img = cv2.imread(image_path)
    
    # Apply Gaussian Blur
    # The (blur_level, blur_level) must be odd numbers (e.g., 3, 5, 7, 9)
    # Higher numbers = more blur
    blurry_img = cv2.GaussianBlur(img, (blur_level, blur_level), 0)
    
    # Save the blurry image to test your main project code
    cv2.imwrite(output_path, blurry_img)
    print(f"Blurry test image saved as: {output_path}")

# Run it
create_test_blur('sample_image1.jpg', 'blurry_accounts_test.jpg', blur_level=9)
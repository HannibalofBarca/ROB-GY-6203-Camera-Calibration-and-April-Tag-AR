import numpy as np
import cv2
from pupil_apriltags import Detector

# Load camera parameters from npz file
def load_camera_params(npz_file):
    """
    Load camera calibration parameters from npz file.
    Expected to contain 'camera_matrix' and 'dist_coeffs'.
    """
    data = np.load(npz_file)
    camera_matrix = data['camera_matrix']
    dist_coeffs = data['dist_coeffs']
    return camera_matrix, dist_coeffs

def draw_cube_on_tag(image, corners, camera_matrix, dist_coeffs, tag_size=0.1):
    """
    Draw a 3D cube on top of a detected AprilTag.
    
    Parameters:
    - image: Input image (numpy array)
    - corners: 4 corner points of the AprilTag in image coordinates (shape: 4x2)
    - camera_matrix: Camera intrinsic matrix (3x3)
    - dist_coeffs: Lens distortion coefficients
    - tag_size: Physical size of the AprilTag in meters (default: 0.1m)
    
    Returns:
    - image: Image with cube drawn on it
    """
    
    # Define 3D coordinates of the AprilTag corners in world space
    # Tag lies in the XY plane at Z=0
    object_points = np.array([
        [-tag_size/2, -tag_size/2, 0],
        [ tag_size/2, -tag_size/2, 0],
        [ tag_size/2,  tag_size/2, 0],
        [-tag_size/2,  tag_size/2, 0]
    ], dtype=np.float32)
    
    # Ensure corners are in the correct format
    image_points = np.array(corners, dtype=np.float32).reshape(4, 2)
    
    # Solve for pose (rotation and translation vectors)
    success, rvec, tvec = cv2.solvePnP(
        object_points, 
        image_points, 
        camera_matrix, 
        dist_coeffs
    )
    
    if not success:
        return image
    
    # Define the 3D points of the cube vertices
    # Bottom face at Z=0, top face at Z=tag_size
    cube_points = np.array([
        # Bottom face (on the tag)
        [-tag_size/2, -tag_size/2, 0],
        [ tag_size/2, -tag_size/2, 0],
        [ tag_size/2,  tag_size/2, 0],
        [-tag_size/2,  tag_size/2, 0],
        # Top face (above the tag)
        [-tag_size/2, -tag_size/2, tag_size],
        [ tag_size/2, -tag_size/2, tag_size],
        [ tag_size/2,  tag_size/2, tag_size],
        [-tag_size/2,  tag_size/2, tag_size]
    ], dtype=np.float32)
    
    # Project 3D cube points to 2D image plane
    projected_points, _ = cv2.projectPoints(
        cube_points,
        rvec,
        tvec,
        camera_matrix,
        dist_coeffs
    )
    
    # Reshape to 2D array for easier indexing
    pts = projected_points.reshape(-1, 2).astype(int)
    
    # Draw the cube edges
    # Bottom face
    cv2.line(image, tuple(pts[0]), tuple(pts[1]), (0, 0, 255), 2)
    cv2.line(image, tuple(pts[1]), tuple(pts[2]), (0, 0, 255), 2)
    cv2.line(image, tuple(pts[2]), tuple(pts[3]), (0, 0, 255), 2)
    cv2.line(image, tuple(pts[3]), tuple(pts[0]), (0, 0, 255), 2)
    
    # Top face
    cv2.line(image, tuple(pts[4]), tuple(pts[5]), (0, 0, 255), 2)
    cv2.line(image, tuple(pts[5]), tuple(pts[6]), (0, 0, 255), 2)
    cv2.line(image, tuple(pts[6]), tuple(pts[7]), (0, 0, 255), 2)
    cv2.line(image, tuple(pts[7]), tuple(pts[4]), (0, 0, 255), 2)
    
    # Vertical edges
    cv2.line(image, tuple(pts[0]), tuple(pts[4]), (0, 0, 255), 2)
    cv2.line(image, tuple(pts[1]), tuple(pts[5]), (0, 0, 255), 2)
    cv2.line(image, tuple(pts[2]), tuple(pts[6]), (0, 0, 255), 2)
    cv2.line(image, tuple(pts[3]), tuple(pts[7]), (0, 0, 255), 2)
    
    return image


def detect_and_display_apriltags(image_path, npz_path, tag_size=0.1):
    """
    Main function to detect AprilTags and overlay 3D cubes.
    
    Parameters:
    - image_path: Path to input image
    - npz_path: Path to npz file containing camera parameters
    - tag_size: Real-world size of AprilTag in meters (default: 0.1m = 10cm)
    """
    # Load camera parameters
    camera_matrix, dist_coeffs = load_camera_params(npz_path)
    
    # Extract camera parameters for detector
    fx = camera_matrix[0, 0]
    fy = camera_matrix[1, 1]
    cx = camera_matrix[0, 2]
    cy = camera_matrix[1, 2]
    
    # Initialize AprilTag detector
    detector = Detector(
        families='tag25h9',
        nthreads=1,
        quad_decimate=1.0,
        quad_sigma=0.0,
        refine_edges=1,
        decode_sharpening=0.25,
        debug=0
    )
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image from {image_path}")
        return
    
    # Convert to grayscale for detection
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Detect AprilTags
    detections = detector.detect(
        gray,
        estimate_tag_pose=True,
        camera_params=[fx, fy, cx, cy],
        tag_size=tag_size
    )
    
    print(f"Detected {len(detections)} AprilTag(s)")
    
    # Process each detection
    for detection in detections:
        # Get corners (order: bottom-left, bottom-right, top-right, top-left)
        corners = detection.corners
        
        # Draw tag boundaries
        corners_int = corners.astype(int)
        for i in range(4):
            pt1 = tuple(corners_int[i])
            pt2 = tuple(corners_int[(i + 1) % 4])
            cv2.line(image, pt1, pt2, (0, 255, 255), 2)
        
        # Draw tag ID
        center = detection.center.astype(int)
        cv2.putText(
            image,
            f"ID: {detection.tag_id}",
            tuple(center),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )
        
        # Draw 3D cube on the tag
        image = draw_cube_on_tag(image, corners, camera_matrix, dist_coeffs, tag_size)
    
    # Display result
    cv2.imshow('AprilTag Detection with 3D Cubes', image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    # Save result
    output_path = image_path.rsplit('.', 1)[0] + '_with_cubes.jpg'
    cv2.imwrite(output_path, image)
    print(f"Result saved to {output_path}")
    
    return image

# Example usage
if __name__ == "__main__":
    # Specify your paths
    image_path = "./AR sample Image.jpg"  # Your input image
    npz_path = "./camera_parameters.npz"     # Your camera calibration file
    tag_size = 0.15  # Tag size in meters (adjust to your actual tag size)
    
    # Run detection
    detect_and_display_apriltags(image_path, npz_path, tag_size)

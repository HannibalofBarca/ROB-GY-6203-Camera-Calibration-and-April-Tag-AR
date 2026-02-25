import os
import math
import numpy as np
import cv2
import cv2.aruco as aruco
from scipy.optimize import least_squares

IMAGE_DIR = './Calibration Images'
SAVE_DETECTIONS_DIR = './'
TAG_SIZE = 0.10
TAG_DICT = aruco.getPredefinedDictionary(aruco.DICT_APRILTAG_25H9)
os.makedirs(SAVE_DETECTIONS_DIR, exist_ok=True)
s = TAG_SIZE/2
obj_corners = np.array([[-s,  s, 0.0],[ s,  s, 0.0],[ s, -s, 0.0],[-s, -s, 0.0]], dtype=np.float64)
aruco_params = aruco.DetectorParameters()
detector = aruco.ArucoDetector(TAG_DICT, aruco_params)
all_img_pts = []
valid_paths = []
img_size = None

for fname in sorted(os.listdir(IMAGE_DIR)):
    if not fname.lower().endswith(('.jpg')):
        continue
    path = os.path.join(IMAGE_DIR, fname)
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        print(f"Skip unreadable: {fname}")
        continue
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img_size is None:
        img_size = (gray.shape[1], gray.shape[0])
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None or len(corners) == 0:
        print(f"No tag in {fname}")
        continue
    areas = [cv2.contourArea(c.reshape(-1,2).astype(np.float32)) for c in corners]
    i_max = int(np.argmax(areas))
    img_corners = corners[i_max].reshape(4,2).astype(np.float64)
    vis = img.copy()
    aruco.drawDetectedMarkers(vis, [corners[i_max]], ids[i_max:i_max+1])
    cv2.imwrite(os.path.join(SAVE_DETECTIONS_DIR, fname), vis)
    all_img_pts.append(img_corners)
    valid_paths.append(path)

print(f"Using {len(all_img_pts)} images with detections.")
if len(all_img_pts) < 3:
    raise RuntimeError("Need at least 3 views for stable calibration.")

W, H = img_size
cx0, cy0 = W/2.0, H/2.0
hfov = math.radians(60.0)
fx0 = W / (2.0 * math.tan(hfov/2.0))
fy0 = fx0
k10, k20 = 0.0, 0.0
K_init = np.array([[fx0, 0, cx0],[0, fy0, cy0],[0, 0, 1]], dtype=np.float64)
D_init = np.array([k10, k20], dtype=np.float64)

rvecs0, tvecs0 = [], []
for img_pts in all_img_pts:
    ok, rvec, tvec = cv2.solvePnP(obj_corners, img_pts, K_init, None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise RuntimeError("solvePnP failed on an image; try better init or check detections")
    rvecs0.append(rvec.reshape(3))
    tvecs0.append(tvec.reshape(3))
rvecs0 = np.array(rvecs0)
tvecs0 = np.array(tvecs0)

def rodrigues(r):
    R, _ = cv2.Rodrigues(r.reshape(3,1))
    return R

def project_points(X, rvec, tvec, fx, fy, cx, cy, k1, k2):
    R = rodrigues(rvec)
    Xc = (R @ X.T).T + tvec
    x = Xc[:,0] / Xc[:,2]
    y = Xc[:,1] / Xc[:,2]
    r2 = x*x + y*y
    radial = 1.0 + k1*r2 + k2*(r2**2)
    xd = x * radial
    yd = y * radial
    u = fx * xd + cx
    v = fy * yd + cy
    return np.stack([u, v], axis=1)

def pack_params(fx, fy, cx, cy, k1, k2, rvecs, tvecs):
    return np.concatenate(([fx, fy, cx, cy, k1, k2], rvecs.ravel(), tvecs.ravel()))

def unpack_params(p, N):
    fx, fy, cx, cy, k1, k2 = p[:6]
    r_block = p[6:6+3*N].reshape(N,3)
    t_block = p[6+3*N:6+6*N].reshape(N,3)
    return fx, fy, cx, cy, k1, k2, r_block, t_block

obs_2d = np.stack(all_img_pts, axis=0)
N = obs_2d.shape[0]
X = obj_corners.copy()

def residuals(p):
    fx, fy, cx, cy, k1, k2, rB, tB = unpack_params(p, N)
    res = []
    for i in range(N):
        pred = project_points(X, rB[i], tB[i], fx, fy, cx, cy, k1, k2)
        res.append((pred - obs_2d[i]).ravel())
    return np.concatenate(res, axis=0)

p0 = pack_params(fx0, fy0, cx0, cy0, k10, k20, rvecs0, tvecs0)
lower = [0.25*fx0, 0.25*fy0, 0, 0, -1.0, -10.0] + [-np.inf]*(6*N)
upper = [4.0*fx0, 4.0*fy0, W, H, 1.0, 10.0] + [np.inf]*(6*N)

print("Running non-Zhang bundle adjustment...")
res = least_squares(residuals, p0, method='trf', verbose=2, x_scale='jac', ftol=1e-12, xtol=1e-12,
                    bounds=(np.array(lower), np.array(upper)))

fx, fy, cx, cy, k1, k2, rvecs, tvecs = unpack_params(res.x, N)
K = np.array([[fx, 0, cx],[0, fy, cy],[0, 0, 1]], dtype=np.float64)

pred_all = []
for i in range(N):
    pred = project_points(X, rvecs[i], tvecs[i], fx, fy, cx, cy, k1, k2)
    pred_all.append(pred)
pred_all = np.stack(pred_all, axis=0)
err = (pred_all - obs_2d).reshape(-1,2)
rms = np.sqrt(np.mean(np.sum(err*err, axis=1)))
print(res.success)
print(res.message)
print(res.cost)
print(res.nfev)
ret = res.success
print("ret =", ret)
ret = rms
print("\nret (RMS reprojection error) =", ret)
print("Non-Zhang Calibration Results")
print("K =\n", np.round(K, 6))
print("k1, k2 =", float(k1), float(k2))
print(f"RMS reprojection error: {rms:.4f} px")

#save camera parameters
np.savez_compressed(os.path.join(SAVE_DETECTIONS_DIR, 'camera_parameters.npz'),
                    camera_matrix=K, dist_coeffs=np.array([k1, k2, 0, 0, 0], dtype=np.float64))
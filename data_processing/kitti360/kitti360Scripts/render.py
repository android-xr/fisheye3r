import sys
import glob
import os
import numpy as np
from kitti360scripts.helpers.csHelpers import Rodrigues
from kitti360scripts.devkits.commons.loadCalibration import loadCalibrationCameraToPose, loadCalibrationRigid
from kitti360scripts.helpers.project import CameraPerspective, CameraFisheye
from PIL import Image
from tqdm import trange
import argparse


CSUPPORT = True
if CSUPPORT:
    try:
        from kitti360scripts.helpers import curlVelodyneData
    except:
        CSUPPORT = False
        print('CSUPPORT is required for unwrapping the velodyne data!')
        print('Run ``CYTHONIZE_EVAL= python setup.py build_ext --inplace`` to build with cython')
        sys.exit(-1)

class Kitti360Viewer3DRaw(object):
    def __init__(self, seq=0, mode='velodyne'):
        if 'KITTI360_DATASET' in os.environ:
            kitti360Path = os.environ['KITTI360_DATASET']
        else:
            kitti360Path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..')

        if mode=='velodyne':
            self.sensor_dir='velodyne_points'
        elif mode=='sick':
            self.sensor_dir='sick_points'
        else:
            raise RuntimeError('Unknown sensor type!')

        sequence = '2013_05_28_drive_%04d_sync' % seq
        self.raw3DPcdPath = os.path.join(kitti360Path, 'data_3d_raw', sequence, self.sensor_dir, 'data')
        self.kitti360Path = kitti360Path
        self.sequence = sequence
        self.loadPoses()
        self.loadExtrinsics()

    # poses are required to unwrap velodyne points to compensate for ego-motion
    def loadPoses(self):
        # load poses
        filePoses = os.path.join(self.kitti360Path, 'data_poses', self.sequence, 'poses.txt')
        poses = np.loadtxt(filePoses)
        frames = poses[:,0]
        poses = np.reshape(poses[:,1:],[-1,3,4])
        self.Tr_pose_world = {}
        self.frames = frames
        for frame, pose in zip(frames, poses):
            pose = np.concatenate((pose, np.array([0.,0.,0.,1.]).reshape(1,4)))
            self.Tr_pose_world[frame] = pose

    def loadExtrinsics(self):
        # cam_0 to velo
        fileCameraToVelo = os.path.join(self.kitti360Path, 'calibration', 'calib_cam_to_velo.txt')
        TrCam0ToVelo = loadCalibrationRigid(fileCameraToVelo)

        # all cameras to system center
        fileCameraToPose = os.path.join(self.kitti360Path, 'calibration', 'calib_cam_to_pose.txt')
        TrCamToPose = loadCalibrationCameraToPose(fileCameraToPose)

        self.TrVeloToPose = TrCamToPose['image_00'] @ np.linalg.inv(TrCam0ToVelo)

        # velodyne to all cameras
        self.TrVeloToCam = {}
        for k, v in TrCamToPose.items():
            # Tr(cam_k -> velo) = Tr(cam_k -> cam_0) @ Tr(cam_0 -> velo)
            TrCamkToCam0 = np.linalg.inv(TrCamToPose['image_00']) @ TrCamToPose[k]
            TrCamToVelo = TrCam0ToVelo @ TrCamkToCam0
            # Tr(velo -> cam_k)
            self.TrVeloToCam[k] = np.linalg.inv(TrCamToVelo)

    def loadVelodyneData(self, frame=0):
        pcdFile = os.path.join(self.raw3DPcdPath, '%010d.bin' % frame)
        if not os.path.isfile(pcdFile):
            raise RuntimeError('%s does not exist!' % pcdFile)
        pcd = np.fromfile(pcdFile, dtype=np.float32)
        pcd = np.reshape(pcd,[-1,4])
        return pcd

    def loadSickData(self, frame=0):
        pcdFile = os.path.join(self.raw3DPcdPath, '%010d.bin' % frame)
        if not os.path.isfile(pcdFile):
            raise RuntimeError('%s does not exist!' % pcdFile)
        pcd = np.fromfile(pcdFile, dtype=np.float32)
        pcd = np.reshape(pcd,[-1,2])
        pcd = np.concatenate([np.zeros_like(pcd[:,0:1]), -pcd[:,0:1], pcd[:,1:2]], axis=1)
        return pcd

    def curlParameterFromPoses(self, frame):
        Tr_pose_pose = np.eye(4)

        if frame in self.Tr_pose_world.keys():
            if frame==1:
                if frame+1 in self.Tr_pose_world.keys():
                    Tr_pose_pose = np.linalg.inv(self.Tr_pose_world[frame+1]) @ self.Tr_pose_world[frame]
            else:
                if frame-1 in self.Tr_pose_world.keys():
                    Tr_pose_pose = np.linalg.inv(self.Tr_pose_world[frame]) @ self.Tr_pose_world[frame-1]
        Tr_delta = np.linalg.inv(self.TrVeloToPose) @ Tr_pose_pose @ self.TrVeloToPose

        r = Rodrigues(Tr_delta[0:3,0:3])
        t = Tr_delta[0:3,3]
        return r.flatten(),t


    def curlVelodyneData(self, frame, pcd):
        pcd=pcd.astype(np.float64)
        pcd_curled = np.copy(pcd)
        # get curl parameters
        r,t = self.curlParameterFromPoses(frame)
        # unwrap points to compensate for ego motion
        pcd_curled = curlVelodyneData.cCurlVelodyneData(pcd, pcd_curled, r, t)
        return pcd_curled.astype(np.float32)


def SaveVeloToImage(seq=0, cam=0):
    kitti360Path = os.environ['KITTI360_DATASET']

    sequence = f'2013_05_28_drive_{seq:04}_sync'

    if cam in [0, 1]:
        camera = CameraPerspective(kitti360Path, sequence, cam)
    elif cam in [2, 3]:
        camera = CameraFisheye(kitti360Path, sequence, cam)
    else:
        raise RuntimeError('Unknown camera ID!')

    velo = Kitti360Viewer3DRaw(mode='velodyne', seq=seq)

    if cam in [0, 1]:
        TrVeloToRect = np.matmul(camera.R_rect, velo.TrVeloToCam['image_%02d' % cam])
    else:
        TrVeloToRect = velo.TrVeloToCam['image_%02d' % cam]  # [4, 4]

    sub_dir = 'data_rect' if cam in [0, 1] else 'data_rgb'
    img_dir = os.path.join(kitti360Path, 'data_2d_raw', sequence, 'image_%02d' % cam, sub_dir)
    img_files = sorted(glob.glob(os.path.join(img_dir, '*.png')))
    min_id = int(os.path.splitext(os.path.basename(img_files[0]))[0])
    max_id = int(os.path.splitext(os.path.basename(img_files[-1]))[0])

    depth_dir = os.path.join(kitti360Path, 'data_2d_raw', sequence, 'image_%02d' % cam, 'depth_euclidean')
    os.makedirs(depth_dir, exist_ok=True)

    for frame in trange(min_id, max_id + 1, ncols=100, desc=f'{seq} {cam}'):
        points = velo.loadVelodyneData(frame)  # [N, 4]
        points = velo.curlVelodyneData(frame, points)  # [N, 4]
        points[:, 3] = 1  # [N, 4]

        pointsCam = np.matmul(TrVeloToRect, points.T).T  # [N, 4]
        pointsCam = pointsCam[:, :3]  # [N, 3]

        depth_z = pointsCam[:, 2]  # [N,]
        u, v, _ = camera.cam2image(pointsCam.T)  # [N,] [N,] [N,]
        u = u.astype(np.int32)  # [N,]
        v = v.astype(np.int32)  # [N,]
        depth_euclidean = np.linalg.norm(pointsCam, axis=1)  # [N,]
        mask = (u >= 0) & (u < camera.width) & (v >= 0) & (v < camera.height) & (depth_z > 0)  # [N,]

        depthMap = np.zeros((camera.height, camera.width))  # [H, W]
        depthMap[v[mask], u[mask]] = depth_euclidean[mask]  # [H, W]
        Image.fromarray((depthMap * 256).astype(np.int16)).save(os.path.join(depth_dir, '%010d.png' % frame))

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", type=int, required=True)
    parser.add_argument("--cam", type=int, required=True)
    args = parser.parse_args()
    SaveVeloToImage(seq=args.seq, cam=args.cam)

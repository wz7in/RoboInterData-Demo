# ==================== 配置文件 ====================
import lmdb
import pickle
import os

# LMDB 数据库路径
LMDB_PATH = "demo_data"

# 视频文件根目录 - 修改为你的视频存放路径
# 视频文件应该命名为: {video_name}.mp4
# 例如: 11947_exterior_image_1_left.mp4
VIDEO_ROOT = "videos"

# 坐标缩放函数
def scale_coordinates(annotations, scale_x=4.0, scale_y=4.0):
    """
    缩放标注数据中的坐标
    从 (180, 320) 到 (720, 1280)，缩放因子为4
    只对video_name中不包含'rh20t'的视频应用缩放
    """
    scaled_annotations = {}

    for video_name, video_data in annotations.items():
        # 检查video_name是否包含'rh20t'（忽略大小写）
        if 'rh20t' in video_name.lower():
            # 如果包含rh20t，不缩放，直接使用原始数据
            scaled_annotations[video_name] = video_data
            continue

        scaled_video_data = {}

        for frame_idx, frame_data in video_data.items():
            scaled_frame_data = frame_data.copy()

            # 缩放 box 类型的坐标 (格式: [[x1, y1], [x2, y2]])
            for box_key in ['object_box', 'placement_proposal', 'gripper_box', 'affordance_box']:
                if box_key in scaled_frame_data and scaled_frame_data[box_key] is not None:
                    box = scaled_frame_data[box_key]
                    if isinstance(box, list) and len(box) == 2:
                        scaled_frame_data[box_key] = [
                            [box[0][0] * scale_x, box[0][1] * scale_y],
                            [box[1][0] * scale_x, box[1][1] * scale_y]
                        ]

            # 缩放 trace 坐标 (格式: [[x1, y1], [x2, y2], ...])
            if 'trace' in scaled_frame_data and scaled_frame_data['trace'] is not None:
                trace = scaled_frame_data['trace']
                if isinstance(trace, list):
                    scaled_frame_data['trace'] = [
                        [point[0] * scale_x, point[1] * scale_y] for point in trace
                    ]

            # 缩放 contact_points 坐标 (格式: [[x1, y1], [x2, y2], ...])
            if 'contact_points' in scaled_frame_data and scaled_frame_data['contact_points'] is not None:
                points = scaled_frame_data['contact_points']
                if isinstance(points, list):
                    scaled_frame_data['contact_points'] = [
                        [point[0] * scale_x, point[1] * scale_y] for point in points
                    ]

            # 缩放 grasp_pose 坐标 (格式: [[x1, y1], [x2, y2], ...])
            if 'grasp_pose' in scaled_frame_data and scaled_frame_data['grasp_pose'] is not None:
                gp = scaled_frame_data['grasp_pose']
                if isinstance(gp, list):
                    scaled_frame_data['grasp_pose'] = [
                        [point[0] * scale_x, point[1] * scale_y] for point in gp
                    ]

            scaled_video_data[frame_idx] = scaled_frame_data

        scaled_annotations[video_name] = scaled_video_data

    return scaled_annotations


# 从 LMDB 加载标注数据
def load_annotations_from_lmdb(lmdb_path):
    """
    从LMDB数据库加载所有标注数据
    返回格式:
    {
        "video_name": {
            frame_idx: {
                "time_clip": list or None,
                "instruction_add": str or None,
                "substask": str or None,
                "primitive_skill": str or None,
                "segmentation": np.ndarray or None,
                "object_box": list or None,
                "placement_proposal": list or None,
                "trace": list or None,
                "gripper_box": list or None,
                "contact_frame": int or None,
                "state_affordance": list or None,
                "affordance_box": list or None,
                "contact_points": list or None,
            },
            ...
        },
        ...
    }
    """
    if not os.path.exists(lmdb_path):
        print(f"Error: LMDB path {lmdb_path} does not exist!")
        return {}

    annotations = {}
    env = lmdb.open(lmdb_path, readonly=True)

    with env.begin() as txn:
        cursor = txn.cursor()
        for key, value in cursor:
            video_name = key.decode('utf-8') if isinstance(key, bytes) else str(key)
            try:
                video_data = pickle.loads(value)
                annotations[video_name] = video_data
            except Exception as e:
                print(f"Error loading data for {video_name}: {e}")

    env.close()
    # print(f"Loaded {len(annotations)} videos from LMDB")

    # 应用坐标缩放（从 180x320 到 720x1280）
    annotations = scale_coordinates(annotations, scale_x=4.0, scale_y=4.0)
    # print(f"Applied 4x coordinate scaling to all annotations")

    return annotations

# 加载数据
ANNOTATIONS = load_annotations_from_lmdb(LMDB_PATH)

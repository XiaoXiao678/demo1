import cv2 # 图像处理（颜色转换、裁剪、缩放）
import numpy as np #数值计算和数组操作
import torch
import torch.nn.functional as F
import os
from facenet_pytorch import InceptionResnetV1
from ultralytics import YOLO

class FaceUtils:
    def __init__(self):
        # 强制使用CPU
        self.device = torch.device('cpu')
        print(f"初始化人脸识别参数: device={self.device}")
        
        # 强制设置环境变量以禁用CUDA
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
        
        # 加载YOLOv8模型用于人脸检测
        try:
            model_paths = [
                'yolov8n-face.pt',  # 当前目录
                os.path.join(os.path.dirname(__file__), 'yolov8n-face.pt'),
                os.path.abspath('yolov8n-face.pt')
            ]
            
            model_path = None #搜索
            for path in model_paths:
                if os.path.exists(path):
                    model_path = path
                    print(f"找到YOLO模型文件: {model_path}")
                    break
            
            self.yolo_model = YOLO(model_path)
            # 明确设置为CPU模式
            self.yolo_model.to('cpu')

            #self.yolo_model.connect = False
            
        except Exception as e:
            print(f"YOLO模型加载失败: {str(e)}")
            import traceback
            traceback.print_exc()
            self.yolo_model = None
        
        # 初始化FaceNet模型用于特征提取
        try:
            self.facenet = InceptionResnetV1(
                pretrained='vggface2',
                device=self.device,
                classify=False
            ).eval()
            print("FaceNet模型加载成功")
        except Exception as e:
            print(f"FaceNet模型加载失败: {str(e)}")
            self.facenet = None
        
        # 设置特征维度为512
        self.feature_dim = 512
        print(f"特征维度设置为: {self.feature_dim}")
        
    
    def detect_and_encode_face(self, frame):
        """使用YOLOv8检测人脸并用FaceNet提取特征"""
        try:
            face_locations = []
            face_encodings = []
            
            # 检查输入图像有效性
            if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0 or len(frame.shape) < 3:
                print("输入图像无效，无法检测人脸")
                return [], []
            
            # 使用YOLOv8检测人脸
            with torch.no_grad():
                # 确保在CPU上运行
                results = self.yolo_model.predict(frame, device='cpu', conf=0.55, verbose=False)
            
            # 处理检测结果
            if results and len(results) > 0:
                # 获取检测框
                result = results[0]  # 取第一个批次结果
                
                # 确保结果有效
                if not hasattr(result, 'boxes') or not hasattr(result.boxes, 'conf'):
                    print("YOLO模型返回的结果格式无效")
                    return [], []
                
                boxes = result.boxes  # 获取边界框
                
                if len(boxes) == 0:
                    print("未检测到人脸")
                    return [], []
                
                # 过滤低置信度的检测框
                valid_boxes = []
                for box in boxes:
                    conf = box.conf.cpu().numpy()[0] if hasattr(box, 'conf') else 0
                    if conf >= 0.55:  # 使用相同的置信度阈值
                        valid_boxes.append(box)
                
                if not valid_boxes:
                    print("没有足够置信度的人脸检测框")
                    return [], []
                
                boxes = valid_boxes  # 使用有效的检测框
                
                # 当检测到多个人脸时，只处理最大的人脸
                if len(boxes) > 1:
                    
                    # 找出最大的人脸框（面积最大）
                    max_area = 0
                    max_box_idx = 0
                    
                    for i, box in enumerate(boxes):
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                        area = (x2 - x1) * (y2 - y1)
                        if area > max_area:
                            max_area = area
                            max_box_idx = i
                    
                    # 只处理最大的人脸
                    box = boxes[max_box_idx]
                    
                    # 获取边界框坐标
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    
                    # 确保坐标有效
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                    
                    # 检查框的有效性
                    if x2 <= x1 or y2 <= y1:
                        print(f"无效的人脸框: ({x1}, {y1}, {x2}, {y2})")
                        return [], []
                    
                    # 转换为face_recognition格式(top, right, bottom, left)
                    face_location = (y1, x2, y2, x1)
                    face_locations.append(face_location)
                    
                    # 裁剪人脸区域
                    face_img = frame[y1:y2, x1:x2]
                    if face_img.size == 0:
                        print(f"人脸区域无效: {face_location}")
                        return [], []
                        
                    # 调整大小为160x160（FaceNet输入尺寸）
                    face_img = cv2.resize(face_img, (160, 160))
                    
                    # 转换为RGB并处理为PyTorch张量
                    face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                    face_tensor = torch.from_numpy(face_rgb.transpose((2, 0, 1))).float().unsqueeze(0) / 255.0
                    face_tensor = face_tensor.to(self.device)
                    
                    # 使用FaceNet提取特征
                    with torch.no_grad():
                        embedding = self.facenet(face_tensor)
                        # L2标准化
                        embedding = F.normalize(embedding, p=2, dim=1)
                        # 转换为numpy数组
                        face_encoding = embedding.squeeze().cpu().numpy()
                        # 再次确保L2归一化，防止数值精度问题
                        face_encoding = face_encoding / np.linalg.norm(face_encoding)
                        face_encodings.append(face_encoding)
                    
                    print(f"成功提取 1 个人脸特征")
                    return face_locations, face_encodings
                
                # 只有一个人脸时的处理逻辑
                else:
                    # 遍历检测到的每个人脸
                    for i, box in enumerate(boxes):
                        try:
                            # 获取边界框坐标，YOLOv8返回的是[x1, y1, x2, y2]格式
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                            
                            # 确保坐标有效
                            x1, y1 = max(0, x1), max(0, y1)
                            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                            
                            # 检查框的有效性
                            if x2 <= x1 or y2 <= y1:
                                print(f"无效的人脸框: ({x1}, {y1}, {x2}, {y2})")
                                continue
                            
                            # 转换为face_recognition格式(top, right, bottom, left)
                            face_location = (y1, x2, y2, x1)
                            face_locations.append(face_location)
                            
                            # 裁剪人脸区域
                            face_img = frame[y1:y2, x1:x2]
                            if face_img.size == 0:
                                print(f"人脸区域无效: {face_location}")
                                continue
                                
                            # 调整大小为160x160（FaceNet输入尺寸）
                            face_img = cv2.resize(face_img, (160, 160))
                            
                            # 转换为RGB并处理为PyTorch张量
                            face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                            face_tensor = torch.from_numpy(face_rgb.transpose((2, 0, 1))).float().unsqueeze(0) / 255.0
                            face_tensor = face_tensor.to(self.device)
                            
                             # 使用FaceNet提取特征
                            with torch.no_grad():
                                embedding = self.facenet(face_tensor)
                                # L2标准化
                                embedding = F.normalize(embedding, p=2, dim=1)
                                # 转换为numpy数组
                                face_encoding = embedding.squeeze().cpu().numpy()
                                # 再次确保L2归一化，防止数值精度问题
                                face_encoding = face_encoding / np.linalg.norm(face_encoding)
                                face_encodings.append(face_encoding)
                            print(f"人脸 {i+1} 特征维度: {len(face_encoding)}")
                            
                        except Exception as e:
                            print(f"处理人脸 {i+1} 时出错: {str(e)}")
                            continue
                    
                    if not face_encodings:
                        return [], []
                    
                    print(f"成功提取 {len(face_encodings)} 个人脸特征")
                    return face_locations, face_encodings
            else:
                print("YOLOv8未返回有效结果")
                return [], []
                
        except Exception as e:
            print(f"人脸检测和编码出错: {str(e)}")
            import traceback
            traceback.print_exc()
            return [], []
    
    def compare_faces(self, known_encoding, face_encoding):
        """使用欧式距离比较两个人脸特征"""
        try: #强制转为CPU张量
            if isinstance(known_encoding, np.ndarray):
                known_encoding = torch.from_numpy(known_encoding).float()
            if isinstance(face_encoding, np.ndarray):
                face_encoding = torch.from_numpy(face_encoding).float()
                
            # 确保数据在CPU上
            known_encoding = known_encoding.to(self.device)
            face_encoding = face_encoding.to(self.device)
            
            # 确保维度匹配
            if known_encoding.dim() == 1:
                known_encoding = known_encoding.unsqueeze(0)
            if face_encoding.dim() == 1:
                face_encoding = face_encoding.unsqueeze(0)
            
            # 确保两个特征向量的维度相同
            if known_encoding.size(1) != face_encoding.size(1):
                print(f"特征维度不匹配: known={known_encoding.size()}, face={face_encoding.size()}")
                return 0.0
            
            # 计算余弦相似度
            with torch.no_grad():
                cos_similarity = F.cosine_similarity(known_encoding, face_encoding)
                similarity = cos_similarity.item()
                
            print(f"人脸特征相似度: {similarity:.4f}")
            
            return max(0.0, similarity)  # 确保相似度在 0-1 之间
            
        except Exception as e:
            print(f"计算人脸特征距离时出错: {str(e)}")
            return 0.0
    
    def has_face(self, image):
        """
        使用YOLO模型判断图像中是否包含人脸
        
        Args:
            image: 输入图像
            
        Returns:
            bool: 如果包含人脸则返回True，否则返回False
        """
        try:
            if image is None or not isinstance(image, np.ndarray):
                print("输入图像无效")
                return False
                
            # 检查图像质量，确保有足够的信息进行人脸检测
            if image.size == 0 or len(image.shape) < 3:
                print("图像数据不完整或无效")
                return False
                
            # 使用YOLOv8检测人脸
            with torch.no_grad():
                # 确保在CPU上运行
                results = self.yolo_model.predict(image, device='cpu', conf=0.4, verbose=False)  # 提高置信度阈值
            
            # 处理检测结果
            if results and len(results) > 0:
                # 获取检测框
                result = results[0]  # 取第一个批次结果
                
                # 确保结果有效
                if not hasattr(result, 'boxes') or not hasattr(result.boxes, 'conf'):
                    print("YOLO模型返回的结果格式无效")
                    return False
                    
                boxes = result.boxes  # 获取边界框
                
                # 如果没有边界框，表示没有检测到人脸
                if len(boxes) == 0:
                    print("YOLO模型未检测到人脸")
                    return False
                
                # 检查每个边界框的置信度
                valid_faces = 0
                max_face_ratio = 0
                
                for i, box in enumerate(boxes):
                    try:
                        # 获取置信度
                        conf = box.conf.cpu().numpy()[0] if hasattr(box, 'conf') else 0
                        
                        # 输出调试信息
                        print(f"检测对象 {i+1} 的置信度: {conf:.4f}")
                        
                        # 获取边界框坐标
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                        
                        # 计算人脸面积与图像面积比例
                        face_width = x2 - x1
                        face_height = y2 - y1
                        
                        if face_width <= 0 or face_height <= 0:
                            print(f"检测对象 {i+1} 的框尺寸无效: {face_width}x{face_height}")
                            continue
                            
                        face_area = face_width * face_height
                        image_area = image.shape[0] * image.shape[1]
                        face_ratio = face_area / image_area
                        
                        # 记录最大的人脸比例
                        if face_ratio > max_face_ratio:
                            max_face_ratio = face_ratio
                        
                        print(f"检测对象 {i+1} 尺寸: {face_width}x{face_height}, 占比: {face_ratio:.4f}")
                        aspect_ratio = face_width / face_height if face_height > 0 else 0
                        is_valid_ratio = 0.7 <= aspect_ratio <= 1.5
                        is_valid_size = face_width >= 40 and face_height >= 40 and face_ratio >= 0.01
                        if conf >= 0.4 and is_valid_size and is_valid_ratio:  # 提高置信度阈值
                            print(f"检测对象 {i+1} 被判定为有效人脸")
                            valid_faces += 1
                        else:
                            print(f"检测对象 {i+1} 不满足人脸条件: 置信度={conf:.4f}, 宽高比={aspect_ratio:.2f}, 尺寸检查={is_valid_size}")
                    except Exception as e:
                        print(f"处理检测对象 {i+1} 时出错: {e}")
                        continue
                
                # 如果检测到至少一个有效的人脸，则返回True
                if valid_faces > 0:
                    print(f"YOLO模型检测到 {valid_faces} 个有效人脸，总检测框数: {len(boxes)}")
                    return True
                else:
                    print(f"YOLO模型未检测到有效人脸")
                    return False
            
            print("YOLO模型未检测到人脸")
            return False
                
        except Exception as e:
            print(f"人脸检测出错: {str(e)}")
            import traceback
            traceback.print_exc()
            return False
    
    def extract_features_directly(self, face_img):
        """直接从人脸图像中提取特征
        
        Args:
            face_img: 已裁剪并调整大小的人脸图像 (160x160)，已归一化
            
        Returns:
            numpy数组: 512维的人脸特征向量，如果提取失败则返回None
        """
        try:
            # 确保图像格式正确(RGB)
            if len(face_img.shape) == 3 and face_img.shape[2] == 3:
                # 如果是BGR格式（OpenCV默认），转换为RGB
                if face_img.dtype != np.float32:

                    face_img = face_img.astype(np.float32) / 255.0
                    
                face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            else:
                # 如果已经是RGB或其他格式，直接使用
                face_rgb = face_img
                
            # 转换为PyTorch张量
            face_tensor = torch.from_numpy(face_rgb.transpose((2, 0, 1))).float().unsqueeze(0)
            face_tensor = face_tensor.to(self.device)
            
            # 使用FaceNet提取特征
            with torch.no_grad():
                embedding = self.facenet(face_tensor)
                # L2标准化
                embedding = F.normalize(embedding, p=2, dim=1)
                # 转换为numpy数组
                face_encoding = embedding.squeeze().cpu().numpy()
                
            print(f"直接特征提取成功，特征维度: {len(face_encoding)}")
            return face_encoding
            
        except Exception as e:
            print(f"直接提取人脸特征时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            return None
    

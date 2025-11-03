import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional

class EyeCircleDetector:
    """Advanced Circle Detection System for Iris/Pupil Detection"""
    
    def __init__(self):
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
    
    def preprocess_image(self, gray: np.ndarray) -> np.ndarray:
        """Enhanced preprocessing pipeline"""
        denoised = cv2.bilateralFilter(gray, 9, 75, 75)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)
        blurred = cv2.GaussianBlur(enhanced, (7, 7), 1.5)
        return blurred
    
    def detect_eye_regions(self, img: np.ndarray, gray: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect eye regions using cascade classifier"""
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        eye_regions = []
        
        if len(faces) > 0:
            for (fx, fy, fw, fh) in faces:
                face_roi_gray = gray[fy:fy+fh, fx:fx+fw]
                eyes = self.eye_cascade.detectMultiScale(face_roi_gray, 1.1, 5)
                for (ex, ey, ew, eh) in eyes:
                    eye_regions.append((fx + ex, fy + ey, ew, eh))
        else:
            eyes = self.eye_cascade.detectMultiScale(gray, 1.1, 5)
            eye_regions.extend(eyes)
        
        return eye_regions
    
    def is_valid_iris_color(self, img: np.ndarray, x: int, y: int, r: int) -> bool:
        """Validate if detected circle has iris-like color properties"""
        mask = np.zeros(img.shape[:2], dtype=np.uint8)
        cv2.circle(mask, (x, y), r, 255, -1)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mean_hsv = cv2.mean(hsv, mask=mask)
        hue, sat, val = mean_hsv[0], mean_hsv[1], mean_hsv[2]
        
        if sat < 20:
            return False
        if val > 240:
            return False
        return True
    
    def calculate_circularity(self, img: np.ndarray, x: int, y: int, r: int) -> float:
        """Calculate how circular the detected region actually is"""
        mask = np.zeros(img.shape[:2], dtype=np.uint8)
        cv2.circle(mask, (x, y), r, 255, -1)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edge_pixels = cv2.countNonZero(cv2.bitwise_and(edges, edges, mask=mask))
        circularity = edge_pixels / (2 * np.pi * r) if r > 0 else 0
        return circularity
    
    def select_best_circles_per_eye(self, circles: List[Tuple[int, int, int, float]], 
                                   eye_regions: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, float]]:
        """Select only the best circle per eye region"""
        if len(eye_regions) == 0 or len(circles) == 0:
            return circles
        
        best_circles = []
        for (ex, ey, ew, eh) in eye_regions:
            circles_in_region = []
            for (x, y, r, conf) in circles:
                if ex <= x <= ex + ew and ey <= y <= ey + eh:
                    circles_in_region.append((x, y, r, conf))
            
            if circles_in_region:
                best_circle = max(circles_in_region, key=lambda c: c[3])
                best_circles.append(best_circle)
        
        return best_circles
    
    def non_maximum_suppression(self, circles: np.ndarray, overlap_threshold: float = 0.3) -> np.ndarray:
        """Remove overlapping circles using NMS"""
        if len(circles) == 0:
            return circles
        
        circles = sorted(circles, key=lambda x: x[2], reverse=True)
        keep = []
        
        for i, (x1, y1, r1) in enumerate(circles):
            should_keep = True
            for (x2, y2, r2) in keep:
                dist = np.sqrt((x1 - x2)**2 + (y1 - y2)**2)
                if dist + min(r1, r2) < max(r1, r2):
                    should_keep = False
                    break
                if dist < max(r1, r2) * 0.4:
                    should_keep = False
                    break
                if dist < (r1 + r2) * overlap_threshold:
                    should_keep = False
                    break
            if should_keep:
                keep.append((x1, y1, r1))
        
        return np.array(keep)
    
    def detect_circles_in_roi(self, img: np.ndarray, gray_preprocessed: np.ndarray, 
                             roi: Tuple[int, int, int, int]) -> List[Tuple[int, int, int, float]]:
        """Detect circles within a specific ROI"""
        ex, ey, ew, eh = roi
        roi_gray = gray_preprocessed[ey:ey+eh, ex:ex+ew]
        roi_img = img[ey:ey+eh, ex:ex+ew]
        
        min_radius = max(int(ew * 0.15), 10)
        max_radius = min(int(ew * 0.45), eh // 2)
        min_dist = max(int(ew * 0.4), 30)
        
        all_circles = []
        param2_values = [25, 30, 35]
        
        for param2 in param2_values:
            circles = cv2.HoughCircles(
                roi_gray, cv2.HOUGH_GRADIENT, dp=1, minDist=min_dist,
                param1=50, param2=param2, minRadius=min_radius, maxRadius=max_radius
            )
            
            if circles is not None:
                for circle in circles[0]:
                    cx, cy, r = circle
                    abs_x, abs_y = int(ex + cx), int(ey + cy)
                    
                    if self.is_valid_circle(img, abs_x, abs_y, int(r), roi):
                        confidence = self.calculate_confidence(img, abs_x, abs_y, int(r))
                        all_circles.append((abs_x, abs_y, int(r), confidence))
        
        return all_circles
    
    def is_valid_circle(self, img: np.ndarray, x: int, y: int, r: int, 
                       roi: Tuple[int, int, int, int]) -> bool:
        """Comprehensive validation of detected circle"""
        ex, ey, ew, eh = roi
        
        if x - r < ex or x + r > ex + ew or y - r < ey or y + r > ey + eh:
            return False
        
        height, width = img.shape[:2]
        if x - r < 0 or x + r >= width or y - r < 0 or y + r >= height:
            return False
        
        if not self.is_valid_iris_color(img, x, y, r):
            return False
        
        return True
    
    def calculate_confidence(self, img: np.ndarray, x: int, y: int, r: int) -> float:
        """Calculate confidence score for detected circle"""
        circularity = self.calculate_circularity(img, x, y, r)
        
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = np.zeros(img.shape[:2], dtype=np.uint8)
        cv2.circle(mask, (x, y), r, 255, -1)
        
        roi_hsv = hsv[mask > 0]
        std_hue = np.std(roi_hsv[:, 0]) if len(roi_hsv) > 0 else 100
        color_consistency = max(0, 1 - std_hue / 50)
        
        outer_mask = np.zeros(img.shape[:2], dtype=np.uint8)
        cv2.circle(outer_mask, (x, y), int(r * 1.5), 255, -1)
        cv2.circle(outer_mask, (x, y), r, 0, -1)
        
        inner_mean = cv2.mean(img, mask=mask)[0]
        outer_mean = cv2.mean(img, mask=outer_mask)[0]
        contrast = min(abs(inner_mean - outer_mean) / 50, 1)
        
        confidence = (circularity * 0.3 + color_consistency * 0.4 + contrast * 0.3)
        return confidence
    
    def detect_circles(self, image_path: str, output_path: Optional[str] = None, 
                      min_confidence: float = 0.3) -> Tuple[np.ndarray, List[dict]]:
        """Main detection pipeline"""
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Cannot read image: {image_path}")
        
        output = img.copy()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray_preprocessed = self.preprocess_image(gray)
        eye_regions = self.detect_eye_regions(img, gray)
        
        all_circles = []
        
        if len(eye_regions) > 0:
            for roi in eye_regions:
                circles = self.detect_circles_in_roi(img, gray_preprocessed, roi)
                all_circles.extend(circles)
        else:
            height, width = img.shape[:2]
            roi = (0, 0, width, height)
            circles = self.detect_circles_in_roi(img, gray_preprocessed, roi)
            all_circles.extend(circles)
        
        high_confidence_circles = [c for c in all_circles if c[3] >= min_confidence]
        
        if len(eye_regions) > 0:
            filtered_circles = self.select_best_circles_per_eye(high_confidence_circles, eye_regions)
        else:
            filtered_circles = high_confidence_circles
        
        if len(filtered_circles) > 0:
            circles_array = np.array([(x, y, r) for x, y, r, _ in filtered_circles])
            final_circles_array = self.non_maximum_suppression(circles_array, overlap_threshold=0.35)
            
            final_circles = []
            for (x, y, r) in final_circles_array:
                conf = next((c[3] for c in filtered_circles 
                           if c[0] == x and c[1] == y and c[2] == r), 0.5)
                final_circles.append((x, y, r, conf))
        else:
            final_circles = []
        
        results = []
        for i, (x, y, r, conf) in enumerate(final_circles):
            color = (0, int(255 * min(conf, 1.0)), int(255 * (1 - min(conf, 1.0))))
            cv2.circle(output, (x, y), r, color, 3)
            cv2.circle(output, (x, y), 2, (0, 0, 255), 4)
            cv2.putText(output, f'{conf:.2f}', (x - 20, y - r - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            results.append({'center': (x, y), 'radius': r, 'confidence': conf})
            print(f"Circle {i+1}: Center=({x}, {y}), Radius={r}, Confidence={conf:.2f}")
        
        cv2.putText(output, f'Circles Detected: {len(final_circles)}', 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        if output_path:
            cv2.imwrite(output_path, output)
        
        return output, results


def process_images(image_paths: List[str], min_confidence: float = 0.35):
    """Process multiple images with advanced detection"""
    detector = EyeCircleDetector()
    results_list = []
    
    for i, img_path in enumerate(image_paths):
        print(f"\nProcessing: {img_path}")
        
        try:
            output, results = detector.detect_circles(
                img_path,
                output_path=f"output_advanced_{i+1}.jpg",
                min_confidence=min_confidence
            )
            results_list.append({'path': img_path, 'output': output, 'results': results})
        except Exception as e:
            print(f"Error: {e}")
    
    if results_list:
        fig, axes = plt.subplots(len(results_list), 2, figsize=(14, 7*len(results_list)))
        
        if len(results_list) == 1:
            axes = axes.reshape(1, -1)
        
        for i, result in enumerate(results_list):
            original = cv2.imread(result['path'])
            original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
            output_rgb = cv2.cvtColor(result['output'], cv2.COLOR_BGR2RGB)
            
            axes[i, 0].imshow(original_rgb)
            axes[i, 0].set_title(f'Original Image {i+1}', fontsize=14, fontweight='bold')
            axes[i, 0].axis('off')
            
            axes[i, 1].imshow(output_rgb)
            title = f'Detected: {len(result["results"])} circles\n'
            if result["results"]:
                avg_conf = np.mean([r['confidence'] for r in result["results"]])
                title += f'Avg Confidence: {avg_conf:.2f}'
            axes[i, 1].set_title(title, fontsize=14, fontweight='bold')
            axes[i, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig('advanced_detection_results.png', dpi=200, bbox_inches='tight')
        print("\nResults saved to: advanced_detection_results.png")
        plt.show()
    
    return results_list


if __name__ == "__main__":
    image_paths = [
        'ok.png',
        'matasendiri.jpg',
    ]
    
    results = process_images(image_paths, min_confidence=0.35)
    
    print("\nProcessing complete!")
    for i, result in enumerate(results):
        print(f"Image {i+1}: {len(result['results'])} circles detected")
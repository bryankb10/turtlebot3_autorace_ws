import cv2
import numpy as np
import rclpy

from rclpy.node import Node
from sensor_msgs.msg import Image
from sensor_msgs.msg import CompressedImage
from geometry_msgs.msg import Point
from std_msgs.msg import Float32
from cv_bridge import CvBridge


class ColorDetectionNode(Node):
    def __init__(self):
        super().__init__('color_detection_node')

        # ==================================================
        # Input mode parameters
        # ==================================================
        self.declare_parameter('use_compressed', False)
        self.declare_parameter('use_perspective', True)

        # Normal image input topics
        self.declare_parameter(
            'image_topic',
            '/camera/image_rect'
        )

        self.declare_parameter(
            'compressed_image_topic',
            '/camera/image_rect/compressed'
        )

        # Perspective image input topics
        self.declare_parameter(
            'perspective_image_topic',
            '/camera/perspective/image_raw'
        )

        self.declare_parameter(
            'compressed_perspective_image_topic',
            '/camera/perspective/image_raw/compressed'
        )

        # ==================================================
        # Normal color detection output topics
        # ==================================================
        self.declare_parameter(
            'result_image_topic',
            '/color_detection/image'
        )

        self.declare_parameter(
            'result_compressed_topic',
            '/color_detection/image/compressed'
        )

        self.declare_parameter(
            'center_topic',
            '/color_detection/center'
        )

        self.declare_parameter(
            'area_topic',
            '/color_detection/area'
        )

        # ==================================================
        # Perspective color detection output topics
        # ==================================================
        self.declare_parameter(
            'perspective_result_image_topic',
            '/color_detection/perspective/image'
        )

        self.declare_parameter(
            'perspective_result_compressed_topic',
            '/color_detection/perspective/image/compressed'
        )

        self.declare_parameter(
            'perspective_center_topic',
            '/color_detection/perspective/center'
        )

        self.declare_parameter(
            'perspective_area_topic',
            '/color_detection/perspective/area'
        )

        # ==================================================
        # Image compression setting
        # ==================================================
        self.declare_parameter('jpeg_quality', 80)

        # ==================================================
        # HSV color range
        # Default: yellow object detection
        # OpenCV HSV H range: 0 ~ 180
        # ==================================================
        self.declare_parameter('lower_h', 20)
        self.declare_parameter('lower_s', 80)
        self.declare_parameter('lower_v', 80)

        self.declare_parameter('upper_h', 40)
        self.declare_parameter('upper_s', 255)
        self.declare_parameter('upper_v', 255)

        self.declare_parameter('min_area', 500.0)

        # ==================================================
        # Detected pixel replacement color
        # OpenCV uses BGR, not RGB.
        # Default: red
        # ==================================================
        self.declare_parameter('replace_b', 0)
        self.declare_parameter('replace_g', 0)
        self.declare_parameter('replace_r', 255)

        # ==================================================
        # Outer contour line color
        # Default: blue
        # ==================================================
        self.declare_parameter('contour_b', 255)
        self.declare_parameter('contour_g', 0)
        self.declare_parameter('contour_r', 0)
        self.declare_parameter('contour_thickness', 2)

        # ==================================================
        # Center circle setting
        # Default: yellow
        # ==================================================
        self.declare_parameter('center_b', 0)
        self.declare_parameter('center_g', 255)
        self.declare_parameter('center_r', 255)
        self.declare_parameter('center_radius', 8)
        self.declare_parameter('center_thickness', -1)

        # ==================================================
        # Read parameters
        # ==================================================
        self.use_compressed = self.get_parameter('use_compressed').value
        self.use_perspective = self.get_parameter('use_perspective').value

        self.image_topic = self.get_parameter('image_topic').value
        self.compressed_image_topic = self.get_parameter(
            'compressed_image_topic'
        ).value

        self.perspective_image_topic = self.get_parameter(
            'perspective_image_topic'
        ).value

        self.compressed_perspective_image_topic = self.get_parameter(
            'compressed_perspective_image_topic'
        ).value

        self.result_image_topic = self.get_parameter(
            'result_image_topic'
        ).value

        self.result_compressed_topic = self.get_parameter(
            'result_compressed_topic'
        ).value

        self.center_topic = self.get_parameter('center_topic').value
        self.area_topic = self.get_parameter('area_topic').value

        self.perspective_result_image_topic = self.get_parameter(
            'perspective_result_image_topic'
        ).value

        self.perspective_result_compressed_topic = self.get_parameter(
            'perspective_result_compressed_topic'
        ).value

        self.perspective_center_topic = self.get_parameter(
            'perspective_center_topic'
        ).value

        self.perspective_area_topic = self.get_parameter(
            'perspective_area_topic'
        ).value

        self.jpeg_quality = self.get_parameter('jpeg_quality').value
        self.min_area = self.get_parameter('min_area').value

        self.bridge = CvBridge()

        # ==================================================
        # Select input topic
        # ==================================================
        if self.use_perspective:
            selected_raw_topic = self.perspective_image_topic
            selected_compressed_topic = self.compressed_perspective_image_topic
        else:
            selected_raw_topic = self.image_topic
            selected_compressed_topic = self.compressed_image_topic

        # ==================================================
        # Subscriber
        # ==================================================
        if self.use_compressed:
            self.image_sub = self.create_subscription(
                CompressedImage,
                selected_compressed_topic,
                self.compressed_image_callback,
                10
            )

            self.get_logger().info(
                f'Subscribing compressed image: {selected_compressed_topic}'
            )

        else:
            self.image_sub = self.create_subscription(
                Image,
                selected_raw_topic,
                self.image_callback,
                10
            )

            self.get_logger().info(
                f'Subscribing raw image: {selected_raw_topic}'
            )

        # ==================================================
        # Normal output publishers
        # ==================================================
        self.result_image_pub = self.create_publisher(
            Image,
            self.result_image_topic,
            10
        )

        self.result_compressed_pub = self.create_publisher(
            CompressedImage,
            self.result_compressed_topic,
            10
        )

        self.center_pub = self.create_publisher(
            Point,
            self.center_topic,
            10
        )

        self.area_pub = self.create_publisher(
            Float32,
            self.area_topic,
            10
        )

        # ==================================================
        # Perspective output publishers
        # ==================================================
        self.perspective_result_image_pub = self.create_publisher(
            Image,
            self.perspective_result_image_topic,
            10
        )

        self.perspective_result_compressed_pub = self.create_publisher(
            CompressedImage,
            self.perspective_result_compressed_topic,
            10
        )

        self.perspective_center_pub = self.create_publisher(
            Point,
            self.perspective_center_topic,
            10
        )

        self.perspective_area_pub = self.create_publisher(
            Float32,
            self.perspective_area_topic,
            10
        )

        self.get_logger().info('Color detection node started')
        self.get_logger().info(f'use_perspective: {self.use_perspective}')
        self.get_logger().info(f'use_compressed: {self.use_compressed}')

        self.get_logger().info('Input topics:')
        self.get_logger().info(f'  Raw: {selected_raw_topic}')
        self.get_logger().info(f'  Compressed: {selected_compressed_topic}')

        self.get_logger().info('Normal output topics:')
        self.get_logger().info(f'  {self.result_image_topic}')
        self.get_logger().info(f'  {self.result_compressed_topic}')
        self.get_logger().info(f'  {self.center_topic}')
        self.get_logger().info(f'  {self.area_topic}')

        self.get_logger().info('Perspective output topics:')
        self.get_logger().info(f'  {self.perspective_result_image_topic}')
        self.get_logger().info(f'  {self.perspective_result_compressed_topic}')
        self.get_logger().info(f'  {self.perspective_center_topic}')
        self.get_logger().info(f'  {self.perspective_area_topic}')

    # ==================================================
    # Raw Image callback
    # ==================================================
    def image_callback(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='bgr8'
            )

        except Exception as e:
            self.get_logger().error(
                f'Failed to convert Image message: {e}'
            )
            return

        self.process_frame(frame, msg.header)

    # ==================================================
    # Compressed Image callback
    # ==================================================
    def compressed_image_callback(self, msg):
        try:
            np_arr = np.frombuffer(msg.data, np.uint8)

            frame = cv2.imdecode(
                np_arr,
                cv2.IMREAD_COLOR
            )

            if frame is None:
                self.get_logger().warn(
                    'Failed to decode compressed image'
                )
                return

        except Exception as e:
            self.get_logger().error(
                f'Failed to convert CompressedImage message: {e}'
            )
            return

        self.process_frame(frame, msg.header)

    # ==================================================
    # Draw center circle
    # ==================================================
    def draw_center_circle(self, image, center_x, center_y):
        center_color = (
            int(self.get_parameter('center_b').value),
            int(self.get_parameter('center_g').value),
            int(self.get_parameter('center_r').value)
        )

        center_radius = int(
            self.get_parameter('center_radius').value
        )

        center_thickness = int(
            self.get_parameter('center_thickness').value
        )

        cv2.circle(
            image,
            (int(center_x), int(center_y)),
            center_radius,
            center_color,
            center_thickness
        )

        return image

    # ==================================================
    # Main image processing
    # ==================================================
    def process_frame(self, frame, header):
        result_frame = frame.copy()

        # --------------------------------------------------
        # 1. Convert BGR to HSV
        # --------------------------------------------------
        hsv = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2HSV
        )

        lower_color = np.array(
            [
                self.get_parameter('lower_h').value,
                self.get_parameter('lower_s').value,
                self.get_parameter('lower_v').value
            ],
            dtype=np.uint8
        )

        upper_color = np.array(
            [
                self.get_parameter('upper_h').value,
                self.get_parameter('upper_s').value,
                self.get_parameter('upper_v').value
            ],
            dtype=np.uint8
        )

        # --------------------------------------------------
        # 2. Create mask
        # --------------------------------------------------
        mask = cv2.inRange(
            hsv,
            lower_color,
            upper_color
        )

        # --------------------------------------------------
        # 3. Remove noise
        # --------------------------------------------------
        kernel = np.ones(
            (5, 5),
            np.uint8
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            kernel
        )

        # --------------------------------------------------
        # 4. Find contours
        # --------------------------------------------------
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        valid_contours = []
        total_area = 0.0

        for contour in contours:
            area = cv2.contourArea(contour)

            if area >= self.min_area:
                valid_contours.append(contour)
                total_area += area

        detected = False
        center_x = -1.0
        center_y = -1.0

        # --------------------------------------------------
        # 5. Process detected contours
        # --------------------------------------------------
        if len(valid_contours) > 0:
            detected = True

            valid_mask = np.zeros(
                mask.shape,
                dtype=np.uint8
            )

            # Fill contour area
            cv2.drawContours(
                valid_mask,
                valid_contours,
                -1,
                255,
                thickness=cv2.FILLED
            )

            # --------------------------------------------------
            # 6. Change only detected pixels
            # --------------------------------------------------
            replacement_color = np.array(
                [
                    self.get_parameter('replace_b').value,
                    self.get_parameter('replace_g').value,
                    self.get_parameter('replace_r').value
                ],
                dtype=np.uint8
            )

            result_frame[valid_mask == 255] = replacement_color

            # --------------------------------------------------
            # 7. Draw outer contour only
            # --------------------------------------------------
            contour_color = (
                int(self.get_parameter('contour_b').value),
                int(self.get_parameter('contour_g').value),
                int(self.get_parameter('contour_r').value)
            )

            contour_thickness = int(
                self.get_parameter('contour_thickness').value
            )

            cv2.drawContours(
                result_frame,
                valid_contours,
                -1,
                contour_color,
                contour_thickness
            )

            # --------------------------------------------------
            # 8. Calculate center from largest contour
            # --------------------------------------------------
            largest_contour = max(
                valid_contours,
                key=cv2.contourArea
            )

            moments = cv2.moments(largest_contour)

            if moments['m00'] != 0:
                center_x = float(
                    moments['m10'] / moments['m00']
                )

                center_y = float(
                    moments['m01'] / moments['m00']
                )

                result_frame = self.draw_center_circle(
                    result_frame,
                    center_x,
                    center_y
                )

            text = (
                f'Detected: x={int(center_x)}, '
                f'y={int(center_y)}, '
                f'area={int(total_area)}'
            )

            cv2.putText(
                result_frame,
                text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

        else:
            cv2.putText(
                result_frame,
                'Object not detected',
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        # --------------------------------------------------
        # 9. Create center message
        # --------------------------------------------------
        center_msg = Point()
        center_msg.x = center_x
        center_msg.y = center_y
        center_msg.z = 1.0 if detected else 0.0

        # --------------------------------------------------
        # 10. Create area message
        # --------------------------------------------------
        area_msg = Float32()
        area_msg.data = float(total_area) if detected else 0.0

        # --------------------------------------------------
        # 11. Create result raw image message
        # --------------------------------------------------
        result_msg = self.bridge.cv2_to_imgmsg(
            result_frame,
            encoding='bgr8'
        )

        result_msg.header = header

        # --------------------------------------------------
        # 12. Create result compressed image message
        # --------------------------------------------------
        compressed_msg = self.make_compressed_msg(
            result_frame,
            header
        )

        # --------------------------------------------------
        # 13. Publish result
        # --------------------------------------------------
        if self.use_perspective:
            self.perspective_result_image_pub.publish(result_msg)
            self.perspective_center_pub.publish(center_msg)
            self.perspective_area_pub.publish(area_msg)

            if compressed_msg is not None:
                self.perspective_result_compressed_pub.publish(
                    compressed_msg
                )

        else:
            self.result_image_pub.publish(result_msg)
            self.center_pub.publish(center_msg)
            self.area_pub.publish(area_msg)

            if compressed_msg is not None:
                self.result_compressed_pub.publish(
                    compressed_msg
                )

    # ==================================================
    # Make compressed image
    # ==================================================
    def make_compressed_msg(self, frame, header):
        encode_param = [
            int(cv2.IMWRITE_JPEG_QUALITY),
            int(self.jpeg_quality)
        ]

        success, encoded_image = cv2.imencode(
            '.jpg',
            frame,
            encode_param
        )

        if not success:
            self.get_logger().warn(
                'Failed to encode result image'
            )
            return None

        compressed_msg = CompressedImage()
        compressed_msg.header = header
        compressed_msg.format = 'jpeg'
        compressed_msg.data = encoded_image.tobytes()

        return compressed_msg


def main(args=None):
    rclpy.init(args=args)

    node = ColorDetectionNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .constant import color_palette, coco_categories


def draw_rounded_rectangle(draw, bbox, radius, fill):
    x1, y1, x2, y2 = bbox

    draw.rectangle([(x1 + radius, y1), (x2 - radius, y2)], fill=fill)
    draw.rectangle([(x1, y1 + radius), (x2, y2 - radius)], fill=fill)

    draw.ellipse([(x1, y1), (x1 + 2 * radius, y1 + 2 * radius)], fill=fill)
    draw.ellipse([(x2 - 2 * radius, y1), (x2, y1 + 2 * radius)], fill=fill)
    draw.ellipse([(x1, y2 - 2 * radius), (x1 + 2 * radius, y2)], fill=fill)
    draw.ellipse([(x2 - 2 * radius, y2 - 2 * radius), (x2, y2)], fill=fill)


def _display_name(category_name: str) -> str:
    if category_name == "couch":
        return "sofa"
    return category_name


# it is not doing detection. using contant segmnestation chennel and corresponding object
def build_rgb_to_object() -> dict[tuple[int, int, int], str]:
    """Build color lookup from constant.py palette + coco category indices."""
    rgb_to_object = {}
    for category_name, channel_idx in coco_categories.items():
        palette_index = channel_idx + 5
        rgb = (
            int(color_palette[palette_index * 3 + 0] * 255),
            int(color_palette[palette_index * 3 + 1] * 255),
            int(color_palette[palette_index * 3 + 2] * 255),
        )
        rgb_to_object[rgb] = _display_name(category_name)
    return rgb_to_object


RGB_TO_OBJECT = build_rgb_to_object()

_LABEL_FONT = None
_LABEL_FONT_TRIED = False


def _load_label_font(size: int = 11):
    global _LABEL_FONT, _LABEL_FONT_TRIED
    if _LABEL_FONT_TRIED:
        return _LABEL_FONT
    _LABEL_FONT_TRIED = True
    candidates = [
        "arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ]
    for path in candidates:
        try:
            _LABEL_FONT = ImageFont.truetype(path, size)
            return _LABEL_FONT
        except OSError:
            continue
    _LABEL_FONT = None
    return None


def _measure_text(text: str, font) -> tuple[int, int]:
    if font is not None:
        bbox = ImageDraw.Draw(Image.new("RGB", (1, 1))).textbbox((0, 0), text, font=font)
        return bbox[2] - bbox[0], bbox[3] - bbox[1]
    scale = 0.35
    thickness = 1
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    return tw, th


def _draw_label_on_rgb(
    img_rgb: np.ndarray,
    text: str,
    center_x: int,
    center_y: int,
    font,
) -> np.ndarray:
    height, width = img_rgb.shape[:2]
    text_width, text_height = _measure_text(text, font)
    x = max(0, min(center_x - text_width // 2, width - text_width))
    y = max(0, min(center_y - text_height // 2, height - text_height))

    if font is not None:
        pil_image = Image.fromarray(img_rgb)
        draw = ImageDraw.Draw(pil_image)
        padding = 4
        radius = 5
        bg_bbox = (
            x - padding,
            y - padding,
            x + text_width + padding,
            y + text_height + padding,
        )
        draw_rounded_rectangle(draw, bg_bbox, radius, fill=(255, 165, 0, 230))
        draw.text((x, y), text, fill=(0, 0, 0), font=font)
        return np.array(pil_image)

    scale = 0.35
    thickness = 1
    font_face = cv2.FONT_HERSHEY_SIMPLEX
    (_, th), baseline = cv2.getTextSize(text, font_face, scale, thickness)
    padding = 4
    top_left = (x - padding, y - padding)
    bottom_right = (x + text_width + padding, y + th + baseline + padding)
    cv2.rectangle(img_rgb, top_left, bottom_right, (0, 165, 255), -1)
    cv2.putText(
        img_rgb,
        text,
        (x, y + th),
        font_face,
        scale,
        (0, 0, 0),
        thickness,
        cv2.LINE_AA,
    )
    return img_rgb


def _area_threshold(object_name: str, area: int) -> bool:
    if object_name == "potted plant":
        return area >= 10
    if object_name == "toilet":
        return area >= 50
    return area >= 50


def annotate_semantic_map(img_rgb: np.ndarray) -> tuple[np.ndarray, list, list]:
    """
    Label colored semantic blobs on an RGB semantic map image.

    Returns:
        labeled RGB image, list of {'object': name}, flat object name list
    """
    output_img = img_rgb.copy()
    label_records = []
    objects = []
    font = _load_label_font()

    for rgb, object_name in RGB_TO_OBJECT.items():
        color_tolerance = 5
        lower_bound = np.array([max(0, x - color_tolerance) for x in rgb])
        upper_bound = np.array([min(255, x + color_tolerance) for x in rgb])
        mask = cv2.inRange(img_rgb, lower_bound, upper_bound)

        #getting center of segmnetation pixel
        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if not _area_threshold(object_name, area): continue


            center_x = int(centroids[i][0])
            center_y = int(centroids[i][1])
            label_records.append({"object": object_name})
            objects.append(object_name)

            # write rectangluar box with text
            output_img = _draw_label_on_rgb( output_img, object_name, center_x, center_y, font)

    return output_img, label_records, objects


def process_semantic_map_array(img_rgb: np.ndarray) -> tuple[np.ndarray, list, list]:
    """Annotate an in-memory RGB semantic map (no file I/O)."""
    return annotate_semantic_map(img_rgb)


def process_semantic_map(image_path, output_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Unable to read image: {image_path}")

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    output_img, labels, objects = annotate_semantic_map(img_rgb)
    cv2.imwrite(output_path, cv2.cvtColor(output_img, cv2.COLOR_RGB2BGR))
    return output_img, labels, objects





def process_semantic_map_wo_seg(img_rgb: np.ndarray) -> tuple[np.ndarray, list, list]:
    """Annotate using detection"""
    







if __name__ == "__main__":
    input_path = "/mnt/hpfs/baaiei/habitat/InstructNav_r2r_lf/tmp/dump/collect_val/episodes/thread_0/eps_18/94-sem_map.png"
    output_path = "/mnt/hpfs/baaiei/habitat/InstructNav_r2r_lf/tmp/dump/collect_val/episodes/thread_0/eps_18/94-labeled_map.png"

    try:
        labeled_image, labels, objects = process_semantic_map(input_path, output_path)
        print(labels)
        print(objects)
        print(f"Labeled map saved to {output_path}")
    except Exception as e:
        print(f"Error: {e}")




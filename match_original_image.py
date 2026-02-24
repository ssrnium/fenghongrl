import os
import cv2
import argparse
from pathlib import Path

def load_bboxes(bbox_file):
    """
    读取检测框：每行 x_min y_min x_max y_max class_id
    """
    boxes = []
    if not os.path.exists(bbox_file):
        return boxes
    with open(bbox_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            x_min, y_min, x_max, y_max = map(float, parts[:4])
            cls_id = parts[4]
            boxes.append((x_min, y_min, x_max, y_max, cls_id))
    return boxes


def load_captions(caption_file):
    """
    读取每个病斑的描述：每行一条
    """
    caps = []
    if not os.path.exists(caption_file):
        return caps
    with open(caption_file, 'r', encoding='utf-8') as f:
        for line in f:
            text = line.strip()
            if text:
                caps.append(text)
    return caps


def draw_boxes_with_indices(img, boxes):
    """
    在原图上画框，并在左上角标一个索引号（1,2,3,...）
    """
    vis_img = img.copy()
    h, w = vis_img.shape[:2]

    for idx, (x_min, y_min, x_max, y_max, cls_id) in enumerate(boxes, start=1):
        # 防止越界
        x_min = max(0, int(x_min))
        y_min = max(0, int(y_min))
        x_max = min(w - 1, int(x_max))
        y_max = min(h - 1, int(y_max))

        # 画矩形框和编号
        cv2.rectangle(vis_img, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
        label = f"{idx}"
        cv2.putText(vis_img, label, (x_min, max(0, y_min - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

    return vis_img


def process_one_image(img_path, images_dir, bboxes_dir, captions_dir, output_dir):
    img_name = os.path.basename(img_path)
    stem = os.path.splitext(img_name)[0]

    bbox_file = os.path.join(bboxes_dir, stem + ".txt")
    caption_file = os.path.join(captions_dir, stem + ".txt")

    boxes = load_bboxes(bbox_file)
    captions = load_captions(caption_file)

    if not boxes:
        print(f"[WARN] {img_name} 没有检测框，跳过。")
        return

    # 如果框和caption数量不一致，只取最小长度
    if captions:
        n = min(len(boxes), len(captions))
        boxes = boxes[:n]
        captions = captions[:n]
    else:
        n = len(boxes)

    img = cv2.imread(img_path)
    if img is None:
        print(f"[WARN] 无法读取图片 {img_path}")
        return

    vis_img = draw_boxes_with_indices(img, boxes)

    # 保存带框图片
    os.makedirs(output_dir, exist_ok=True)
    out_img_path = os.path.join(output_dir, stem + "_vis.jpg")
    cv2.imwrite(out_img_path, vis_img)

    # 保存“编号-类别-caption”的文本说明
    out_txt_path = os.path.join(output_dir, stem + "_captions.txt")
    with open(out_txt_path, 'w', encoding='utf-8') as f:
        for idx, (box, cap) in enumerate(zip(boxes, captions), start=1):
            x_min, y_min, x_max, y_max, cls_id = box
            f.write(f"[{idx}] cls={cls_id}, "
                    f"bbox=({int(x_min)}, {int(y_min)}, {int(x_max)}, {int(y_max)})\n")
            f.write(f"    caption: {cap}\n")
        # 也可以在最后拼一段整体描述
        if captions:
            f.write("\n整体说明：\n")
            joined = "；".join(captions)
            f.write(joined + "\n")

    print(f"[OK] 处理完成：{img_name} -> {out_img_path}")


def main():
    parser = argparse.ArgumentParser(
        description="匹配原图 + 病斑框 + 描述文本的小脚本（matching original image）"
    )
    parser.add_argument("--images_dir", required=True, help="原始图像文件夹")
    parser.add_argument("--bboxes_dir", required=True, help="第一阶段检测结果 txt 文件夹")
    parser.add_argument("--captions_dir", required=True, help="第二阶段 caption txt 文件夹")
    parser.add_argument("--output_dir", required=True, help="输出文件夹")
    args = parser.parse_args()

    images_dir = args.images_dir
    bboxes_dir = args.bboxes_dir
    captions_dir = args.captions_dir
    output_dir = args.output_dir

    img_paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        img_paths.extend(Path(images_dir).glob(ext))

    img_paths = sorted([str(p) for p in img_paths])

    print(f"共找到 {len(img_paths)} 张图片。")
    for img_path in img_paths:
        process_one_image(img_path, images_dir, bboxes_dir, captions_dir, output_dir)


if __name__ == "__main__":
    main()

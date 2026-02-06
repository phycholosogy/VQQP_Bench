import json
import os
import cv2
from tqdm import tqdm
import math
import argparse


def exact_match(candidate, all_truth):
    """
    Check if candidate string contains any of the truth strings (case-insensitive).
    Returns 1 if match found, 0 otherwise.
    """
    candidate = candidate.lower()
    all_count = [candidate.count(truth.lower()) for truth in all_truth]
    if sum(all_count) == 0:
        return 0
    else:
        return 1


def bbox_to_xyxy(bbox):
    """
    Convert bounding box from dict format to (x1, y1, x2, y2) tuple.
    Input format: {'top_left': [x1, y1], 'bottom_right': [x2, y2]}
    """
    x1, y1 = bbox['top_left']
    x2, y2 = bbox['bottom_right']
    return x1, y1, x2, y2


def iou(bbox_pred, bbox_gt):
    """
    Calculate Intersection over Union (IoU) between predicted and ground truth bounding boxes.
    Returns IoU value between 0 and 1.
    """
    px1, py1, px2, py2 = bbox_to_xyxy(bbox_pred)
    gx1, gy1, gx2, gy2 = bbox_to_xyxy(bbox_gt)
    # Calculate intersection
    ix1 = max(px1, gx1)
    iy1 = max(py1, gy1)
    ix2 = min(px2, gx2)
    iy2 = min(py2, gy2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    # Calculate areas
    pred_area = (px2 - px1) * (py2 - py1)
    gt_area = (gx2 - gx1) * (gy2 - gy1)
    union = pred_area + gt_area - inter
    return inter / union if union > 0 else 0.0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_name', type=str, default='infoseek')
    parser.add_argument('--storage_path', type=str, required=True)
    parser.add_argument('--mode', type=str, required=True)
    # Evaluation modes: EM for Sub Exact Match of final answers; retrieval for retrieval evaluation; tool for tool invocation correctness
    args = parser.parse_args()
    # Specify all operations to be evaluated
    all_op = [
        'llm', 'gold',
        'ori', "rot", "flip", "lum", "blur", "gauss", "crop", "expand", "over", "water", "real",
        "reverse_rot", "reverse_flip", "reverse_lum", "reverse_blur", "reverse_gauss", "reverse_crop",
        "reverse_expand", "reverse_over", "reverse_water", "reverse_real",
        "processed_ori", "processed_rot", "processed_flip", "processed_lum", "processed_blur", "processed_gauss",
        "processed_crop", "processed_expand", "processed_over", "processed_water", "processed_real"]

    dataset_name = args.dataset_name
    storage_path = args.storage_path
    mode = args.mode

    # Load dataset and processing information
    with open(f"{dataset_name}.json", "r", encoding="utf-8") as file:
        all_data = json.load(file)
    num = len(all_data)
    with open(f"process_information_{dataset_name}.json", "r", encoding="utf-8") as f:
        all_info = json.load(f)

    if mode == 'EM':
        # Generate answers
        all_result = [0 for _ in all_op]
        result_force = [0 for _ in all_op]
        for i in tqdm(range(num)):
            now_ans = all_data[i]['answer']
            for j, op in enumerate(all_op):
                if os.path.exists(f'./{storage_path}/{i}/{op}.json'):
                    with open(f'./{storage_path}/{i}/{op}.json', "r", encoding="utf-8") as f:
                        result = json.load(f)
                    ans = result['answer'] if 'answer' in result else ""
                    force_ans = result['force_rag_ans'] if 'force_rag_ans' in result else ""
                    all_result[j] += exact_match(ans, now_ans)
                    result_force[j] += exact_match(force_ans, now_ans)
        print(f"Operation\tResult\tForce_result")   # force result represents results with forced retrieval
        for op, result, force_result in zip(all_op, all_result, result_force):
            print(f"{op}\t{result/num}\t{force_result/num}")
    elif mode == 'retrieval':
        # Evaluate retrieval performance at different top-k values
        all_k = [1, 3, 5]
        all_k_result = []
        for k in all_k:
            now_k = [0 for _ in all_op]
            all_k_result.append(now_k)
        for i in tqdm(range(num)):
            # Format gold context as title and text
            gold_text = [f"title: {con['title']}\ntext: {con['text']}" for con in all_data[i]['gold_context']]
            for j, op in enumerate(all_op):
                if os.path.exists(f'./{storage_path}/{i}/{op}.json'):
                    with open(f'./{storage_path}/{i}/{op}.json', "r", encoding="utf-8") as f:
                        result = json.load(f)
                    retrieve_result = result['context']
                    # Find ranks of gold contexts in retrieved results
                    rank_gold = [retrieve_result.index(gold) for gold in gold_text if gold in retrieve_result]
                    for idx_k, k in enumerate(all_k):
                        # Check if at least one gold context appears in top-k
                        all_k_result[idx_k][j] += 1 if len(rank_gold) != 0 and min(rank_gold) < k else 0
        print('\t'.join(['Operation'] + [f"top-{k}" for k in all_k]))
        for idx, op in enumerate(all_op):
            print(op, end="")
            for idx_k, k in enumerate(all_k):
                print(f"\t{all_k_result[idx_k][idx]/num}", end="")
            print("")
    elif mode == 'tool':
        tool_strict = [0 for _ in all_op]
        # First generate strict results
        for i in tqdm(range(num)):
            info = all_info[i]
            for j, op in enumerate(all_op):
                if os.path.exists(f'./{storage_path}/{i}/{op}.json'):
                    with open(f'./{storage_path}/{i}/{op}.json', "r", encoding="utf-8") as f:
                        result = json.load(f)
                    try:
                        tool_use_result = result['operations_performed']
                        all_tool_name = [item["tool"] for item in tool_use_result]
                        op_name = op.split('_')[1]
                        if op_name in ['ori', 'crop']:
                            # Original image, no operation needed
                            if len(tool_use_result) == 0:
                                tool_strict[j] += 1
                        elif op_name == 'rot':
                            true_angle = 360 - info[op_name]
                            if "rotate" in all_tool_name:

                                if len(all_tool_name) == 1:
                                    tool_strict[j] += 1

                            elif true_angle == 180 and "flip" in all_tool_name:
                                try:
                                    candi_para = tool_use_result[all_tool_name.index("flip")].get("params").get('direction')
                                    if candi_para == 'both':
                                        if len(all_tool_name) == 1:
                                            tool_strict[j] += 1
                                except:
                                    pass
                        elif op_name == 'flip':
                            flip_modes = {
                                0: 'vertical',
                                1: 'horizontal',
                                -1: 'both'
                            }
                            true_mode = flip_modes[info[op_name]]
                            if "flip" in all_tool_name:

                                if len(all_tool_name) == 1:
                                    tool_strict[j] += 1

                            elif "rotate" in all_tool_name and info[op_name] == -1:
                                try:
                                    candi_para = tool_use_result[all_tool_name.index("rotate")].get("params").get('degrees')
                                    if candi_para == 180:
                                        if len(all_tool_name) == 1:
                                            tool_strict[j] += 1
                                except:
                                    pass
                        elif op_name == 'lum':
                            true_para = info[op_name]
                            if "lum" in all_tool_name:
                                if len(all_tool_name) == 1:
                                    tool_strict[j] += 1
                        elif op_name == 'blur':
                            if "deblur" in all_tool_name:
                                if len(all_tool_name) == 1:
                                    tool_strict[j] += 1
                        elif op_name == 'gauss':
                            if "denoise" in all_tool_name:
                                if len(all_tool_name) == 1:
                                    tool_strict[j] += 1
                        elif op_name == 'expand':
                            if 'crop' in all_tool_name:
                                crop_tool_name = [tool_name for tool_name in all_tool_name if tool_name not in ["locate"]]
                                if all_tool_name.count('crop') + all_tool_name.count('locate') == len(all_tool_name):
                                    tool_strict[j] += 1
                        elif op_name == 'over':
                            num_right = all_tool_name.count('fill') + all_tool_name.count('locate')
                            if num_right != 0:
                                if all_tool_name.count('fill') + all_tool_name.count('locate') == len(all_tool_name):
                                    tool_strict[j] += 1
                        elif op_name == 'water':
                            num_right = all_tool_name.count('fill') + all_tool_name.count('locate')
                            if num_right != 0:
                                if all_tool_name.count('fill') + all_tool_name.count('locate') == len(all_tool_name):
                                    tool_strict[j] += 1
                        elif op_name == 'real':
                            num_right = all_tool_name.count('crop') + all_tool_name.count('locate')
                            if num_right != 0:
                                if all_tool_name.count('crop') + all_tool_name.count('locate') == len(all_tool_name):
                                    tool_strict[j] += 1
                    except:
                        pass

        from pipeline import VisualRAGPipeline

        # Initialize pipeline for bbox location
        pipeline = VisualRAGPipeline(
            port_vlm=10,
            retrieval_port=11,
            vlm_model="1"
        )

        # Ground truth bounding boxes for real operation mode
        real_bbox = {
            1: {'top_left': [114, 1595], 'bottom_right': [2082, 2796]},
            2: {'top_left': [1310, 1550], 'bottom_right': [2846, 2434]},
            3: {'top_left': [2660, 509], 'bottom_right': [3917, 2627]},
            4: {'top_left': [21, 618], 'bottom_right': [2163, 1769]}
        }

        tool_loss = [0 for _ in all_op]  # Loose evaluation
        para_right = [[] for _ in all_op]

        for i in tqdm(range(num)):
            info = all_info[i]
            for j, op in enumerate(all_op):
                if os.path.exists(f'./{storage_path}/{i}/{op}.json'):
                    with open(f'./{storage_path}/{i}/{op}.json', "r", encoding="utf-8") as f:
                        result = json.load(f)
                    try:
                        tool_use_result = result['operations_performed']
                        all_tool_name = [item["tool"] for item in tool_use_result]
                        op_name = op.split('_')[1]
                        # Load image for bbox evaluation
                        image = cv2.imread(f"./image/{dataset_name}/{i}/{op_name}.jpg")
                        if op_name == 'rot':
                            true_angle = 360 - info[op_name]
                            if "rotate" in all_tool_name:
                                tool_loss[j] += 1
                                try:
                                    candi_para = tool_use_result[all_tool_name.index("rotate")].get("params").get('degrees')
                                    if candi_para == true_angle:
                                        # _error = abs((candi_para - true_angle))   # Absolute difference of angles
                                        para_right[j].append(1)  # Parameter correct, 1
                                    else:
                                        para_right[j].append(0)
                                except:
                                    pass
                            # Alternative solution
                            elif true_angle == 180 and "flip" in all_tool_name:
                                try:
                                    candi_para = tool_use_result[all_tool_name.index("flip")].get("params").get('direction')
                                    if candi_para == 'both':
                                        tool_loss[j] += 1
                                        para_right[j].append(1)
                                except:
                                    pass
                        elif op_name == 'flip':
                            # Map flip mode codes to direction strings
                            flip_modes = {
                                0: 'vertical',
                                1: 'horizontal',
                                -1: 'both'
                            }
                            true_mode = flip_modes[info[op_name]]
                            if "flip" in all_tool_name:
                                tool_loss[j] += 1
                                try:
                                    candi_para = tool_use_result[all_tool_name.index("flip")].get("params").get('direction')
                                    if candi_para == true_mode:
                                        para_right[j].append(1)   # Parameter correct, append 1
                                    else:
                                        para_right[j].append(0)   # Parameter incorrect, append 0
                                except:
                                    # Parameter passing error, not counted
                                    pass
                            elif "rotate" in all_tool_name and info[op_name] == -1:
                                try:
                                    candi_para = tool_use_result[all_tool_name.index("rotate")].get("params").get('degrees')
                                    if candi_para == 180:
                                        tool_loss[j] += 1
                                        para_right[j].append(1)
                                except:
                                    pass
                        elif op_name == 'lum':
                            true_para = 1 / info[op_name]
                            if "lum" in all_tool_name:
                                tool_loss[j] += 1
                                try:
                                    candi_para = tool_use_result[all_tool_name.index("lum")].get("params").get('factor')
                                    # If intensity is opposite, it should be considered an incorrect invocation
                                    para_right[j].append(math.exp(- (candi_para - true_para) ** 2 / 2))
                                except:
                                    pass
                        elif op_name in ['expand', 'real']:
                            if 'crop' in all_tool_name:
                                tool_loss[j] += 1
                                # If locate is before crop, use locate function result as output
                                if op_name == 'real':
                                    truth_bbox = real_bbox[info[op_name]["mode"]]
                                else:
                                    # Calculate ground truth bbox for expand operation based on position
                                    img_size = info[op_name]["img_size"]
                                    x, y = img_size[0], img_size[1]
                                    position = info[op_name]["position"]
                                    if position == "upper_left":
                                        # Upper left corner: from (0,0) to (width/2, height/2)
                                        truth_bbox = {'top_left': [0, 0], 'bottom_right': img_size}
                                    elif position == "upper_right":
                                        # Upper right corner: from (width/2,0) to (width, height/2)
                                        truth_bbox = {'top_left': [x, 0], 'bottom_right': [2*x, y]}
                                    elif position == "lower_left":
                                        # Lower left corner: from (0,height/2) to (width/2, height)
                                        truth_bbox = {'top_left': [0, y], 'bottom_right': [x, 2*y]}
                                    elif position == "lower_right":
                                        truth_bbox = {'top_left': [x, y], 'bottom_right': [x*2, 2 * y]}
                                try:
                                    idx_pre = all_tool_name.index('crop') - 1
                                    if idx_pre >= 0 and all_tool_name[idx_pre] == 'locate':
                                        prompt = tool_use_result[idx_pre].get('params').get('prompt')
                                        bbox = pipeline.processor.locate(image, prompt)
                                    else:    # Otherwise, check if bbox exists
                                        bbox = tool_use_result[idx_pre + 1].get('params').get('bbox')
                                    # Calculate IoU between bbox and truth_bbox
                                    para_right[j].append(iou(bbox, truth_bbox))
                                except:
                                    pass
                        elif op_name in ['over', 'water']:
                            if 'fill' in all_tool_name:
                                tool_loss[j] += 1
                                # Get ground truth
                                if op_name == 'over':
                                    img_size = info["expand"]["img_size"]
                                    x_a, y_a = img_size[0], img_size[1]
                                    # Calculate new size of overlay region (both width and height scaled by scale_factor of image a)
                                    scale_factor = 1 / info["over"]["factor"]
                                    selected_position = info["over"]["position"]
                                    new_x = max(1, int(x_a * scale_factor))
                                    new_y = max(1, int(y_a * scale_factor))
                                    # Calculate placement coordinates
                                    if selected_position == 'top-left':
                                        truth_bbox = {'top_left': [0, 0], 'bottom_right': [new_x, new_y]}
                                    elif selected_position == 'top-right':
                                        truth_bbox = {'top_left': [x_a - new_x, 0], 'bottom_right': [x_a, new_y]}
                                    elif selected_position == 'bottom-left':
                                        truth_bbox = {'top_left': [0, y_a - new_y], 'bottom_right': [new_x, y_a]}
                                    elif selected_position == 'bottom-right':
                                        truth_bbox = {'top_left': [x_a - new_x, y_a - new_y], 'bottom_right': [x_a, y_a]}
                                    elif selected_position == 'center':
                                        start_x = (x_a - new_x) // 2
                                        start_y = (y_a - new_y) // 2
                                        truth_bbox = {'top_left': [start_x, start_y], 'bottom_right': [start_x + new_x, start_y + new_y]}
                                else:
                                    img_size = info["expand"]["img_size"]
                                    x_a, y_a = img_size[0], img_size[1]
                                    truth_bbox = {'top_left': [max(x_a - 525, 0), max(y_a - 40, 0)], 'bottom_right': img_size}
                                # If locate is before fill, use locate function result as output
                                try:
                                    idx_pre = all_tool_name.index('fill') - 1
                                    if idx_pre >= 0 and all_tool_name[idx_pre] == 'locate':
                                        prompt = tool_use_result[idx_pre].get('params').get('prompt')
                                        bbox = pipeline.processor.locate(image, prompt)
                                    else:    # Otherwise, check if bbox exists
                                        bbox = tool_use_result[idx_pre+1].get('params').get('bbox')
                                    para_right[j].append(iou(bbox, truth_bbox))
                                    # Calculate IoU between bbox and truth_bbox
                                except:
                                    pass
                    except:
                        pass

        print(f"Operation\tStrict Result\tLoose Result\tError Parameter\tParameter Right(Only have)\tParameter Right(All)")
        for op, strict, loose, para_right in zip(all_op, tool_strict, tool_loss, para_right):
            right_para_only = sum(para_right) / len(para_right) if len(para_right) != 0 else 0
            right_para_all = sum(para_right) / num
            print(f"{op}\t{strict/num}\t{loose/num}\t{loose-len(para_right)}\t{right_para_only}\t{right_para_all}")
        # Strict Result: only checks if tool invocation is correct, ignores parameters, strict evaluation (only correct tool called, no other tools)
        # Loose Result: only checks if tool invocation is correct, ignores parameters, loose evaluation (correct tool called at least once)
        # Error Parameter: number of cases where correct tool is called but parameters are incorrect and cannot be executed
        # Parameter Right(Only have): average of correct parameter invocations, only considering cases where tool was correctly invoked
        # Parameter Right(All): if tool invocation is wrong, defaults to 0; if correct, uses its value. All metrics are better when higher, and completely wrong invocations tend to 0 or are 0
"""
conda activate GroundingDINO
clear

python eval_result.py --dataset_name infoseek --storage_path pipeline_result/qwen_4B --mode tool
"""
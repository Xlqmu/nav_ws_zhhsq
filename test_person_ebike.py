import cv2
from detect_module import detect_person, detect_ebike
from speak_moudle import speak

# 三张图片路径，分别代表三个方向
img_paths = [
    "/home/mowen/zhsq_ws/person_results/person_20251215_170903.jpg",  # 替换为你的图片路径
    "/home/mowen/zhsq_ws/person_results/person_test_1765701637.jpg",
    "/home/mowen/zhsq_ws/person_results/person_20251215_171008.jpg"
]

area_community = 0
area_non_community = 0
area_illegal_ebike = 0

for idx, img_path in enumerate(img_paths):
    print(f"\n===== 检测方向 {idx+1} =====")
    img = cv2.imread(img_path)
    if img is None:
        print(f"图片读取失败: {img_path}")
        continue

    # 人员检测
    person_result = detect_person(image=img)
    community_count = 0
    non_community_count = 0
    if person_result['success']:
        community_count = person_result['data'].get('community_count', 0)
        non_community_count = person_result['data'].get('non_community_count', 0)
        print(f"社区人员: {community_count}, 非社区人员: {non_community_count}")
    else:
        print(f"人员检测失败: {person_result['message']}")

    # 电动车违停检测
    ebike_result = detect_ebike(image=img, mode="person", conf_threshold=0.7)
    illegal_parking_count = 0
    if ebike_result['success']:
        illegal_parking_count = ebike_result['data'].get('illegal_parking_count', 0)
        print(f"违停电动车: {illegal_parking_count}")
    else:
        print(f"电动车检测失败: {ebike_result['message']}")

    # 累加统计
    area_community += community_count
    area_non_community += non_community_count
    area_illegal_ebike += illegal_parking_count

# 汇总结果
print("\n===== 统计汇总 =====")
print(f"社区人员总数: {area_community}")
print(f"非社区人员总数: {area_non_community}")
print(f"违停电动车总数: {area_illegal_ebike}")
speak(f"社区人员总数 {area_community} 人，非社区人员总数 {area_non_community} 人，违停电动车总数 {area_illegal_ebike} 辆。")
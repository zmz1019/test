import time
import heapq
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from datetime import datetime
import sys

# 目标状态（0表示空位）
goal_state = np.array([[1, 2, 3, 4], 
                       [5, 6, 7, 8], 
                       [9, 10, 11, 12], 
                       [13, 14, 15, 0]])

# -------------------------- 工具函数：状态合法性检查 --------------------------
def is_valid_state(state):
    """验证初始状态是否合法：4x4矩阵、包含0-15唯一数字"""
    # 检查矩阵尺寸
    if state.shape != (4, 4):
        return False, "状态矩阵必须为4×4的二维数组"
    # 检查数字范围和唯一性
    flattened = state.flatten()
    if not np.array_equal(np.sort(flattened), np.arange(16)):
        return False, "状态必须包含0-15的所有数字且不重复"
    return True, ""

# -------------------------- 工具函数：随机生成合法初始状态 --------------------------
def generate_random_state():
    """生成随机的、可解的4×4十五数码初始状态"""
    while True:
        # 生成0-15的随机排列
        state = np.random.permutation(np.arange(16)).reshape(4, 4)
        # 检查可解性和合法性
        if is_solvable(state)[0] and is_valid_state(state)[0]:
            return state

# -------------------------- 可解性判断函数（增强注释） --------------------------
def is_solvable(state):
    """
    判断4×4十五数码问题是否有解，基于逆序数和空位行号的规则：
    1. 计算除0外的数字逆序数（i<j且nums[i]>nums[j]的对数）
    2. 计算空位（0）从下往上数的行号（第4行=0，第3行=1，第2行=2，第1行=3）
    3. 可解条件：逆序数 + 空位行号 为偶数
    """
    # 1. 将状态展平为1维数组，过滤掉0（空位）
    flattened = state.flatten()
    filtered = [num for num in flattened if num != 0]
    
    # 2. 计算逆序数
    inversion_count = 0
    n = len(filtered)
    for i in range(n):
        for j in range(i + 1, n):
            if filtered[i] > filtered[j]:
                inversion_count += 1
    
    # 3. 计算空位（0）的行号（从下往上数）
    zero_x, _ = np.where(state == 0)
    zero_row_from_bottom = 3 - int(zero_x)  # 4行棋盘，从下往上索引0-3
    
    # 4. 可解条件判断
    return (inversion_count + zero_row_from_bottom) % 2 == 0, inversion_count, zero_row_from_bottom

# -------------------------- 启发式函数（多种选择） --------------------------
def manhattan_distance(state):
    """曼哈顿距离：每个数字到目标位置的横纵坐标差之和"""
    distance = 0
    for i in range(4):
        for j in range(4):
            value = state[i, j]
            if value != 0:
                target_x, target_y = divmod(value - 1, 4)
                distance += abs(target_x - i) + abs(target_y - j)
    return distance

def misplaced_tiles(state):
    """不在位元素个数：统计与目标状态位置不同的数字数量（0除外）"""
    count = 0
    for i in range(4):
        for j in range(4):
            value = state[i, j]
            if value != 0 and value != goal_state[i, j]:
                count += 1
    return count

def manhattan_with_linear_conflict(state):
    """曼哈顿距离 + 线性冲突：更精准的启发式函数"""
    distance = manhattan_distance(state)
    # 计算行冲突
    for i in range(4):
        row = state[i, :]
        for j in range(4):
            val1 = row[j]
            if val1 == 0 or divmod(val1 - 1, 4)[0] != i:
                continue
            for k in range(j + 1, 4):
                val2 = row[k]
                if val2 == 0 or divmod(val2 - 1, 4)[0] != i:
                    continue
                if val1 > val2:
                    distance += 2
    # 计算列冲突
    for j in range(4):
        col = state[:, j]
        for i in range(4):
            val1 = col[i]
            if val1 == 0 or divmod(val1 - 1, 4)[1] != j:
                continue
            for k in range(i + 1, 4):
                val2 = col[k]
                if val2 == 0 or divmod(val2 - 1, 4)[1] != j:
                    continue
                if val1 > val2:
                    distance += 2
    return distance

# -------------------------- 节点类（优化排序逻辑） --------------------------
class Node:
    def __init__(self, state, parent=None, g=0, h=0):
        self.state = state  # 当前状态（4×4数组）
        self.parent = parent  # 父节点（用于回溯路径）
        self.g = g  # 从初始状态到当前状态的实际代价（步数）
        self.h = h  # 从当前状态到目标的估计代价
        self.f = g + h  # 总代价（A*算法的排序依据）

    # 重写__lt__方法：f值优先，f值相等时h值小的优先（减少扩展节点数）
    def __lt__(self, other):
        if self.f == other.f:
            return self.h < other.h
        return self.f < other.f

    # 状态的哈希键（元组形式，高效且可哈希）
    def get_state_key(self):
        return tuple(self.state.flatten())

# -------------------------- 邻居节点生成 --------------------------
def get_neighbors(node):
    """生成当前节点的所有合法邻居（空位移动后的状态）"""
    neighbors = []
    state = node.state
    x, y = np.where(state == 0)
    x, y = int(x), int(y)

    # 定义移动方向
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    for dx, dy in directions:
        nx, ny = x + dx, y + dy
        if 0 <= nx < 4 and 0 <= ny < 4:
            new_state = state.copy()
            new_state[x, y], new_state[nx, ny] = new_state[nx, ny], new_state[x, y]
            neighbors.append(new_state)
    return neighbors

# -------------------------- 路径重建 --------------------------
def reconstruct_path(node):
    """从目标节点回溯到初始节点，重建求解路径"""
    path = []
    while node:
        path.append(node.state)
        node = node.parent
    return path[::-1]  # 反转路径，从初始到目标

# -------------------------- A*算法求解器（增加超时控制） --------------------------
def a_star_solver(start_state, heuristic_func=manhattan_distance, max_time=10.0, max_nodes=100000):
    """
    A*算法求解十五数码问题
    :param start_state: 初始状态（4×4数组）
    :param heuristic_func: 启发式函数（默认曼哈顿距离）
    :param max_time: 最大运行时间（秒），默认10秒
    :param max_nodes: 最大扩展节点数，默认100000
    :return: 求解路径、扩展节点数、生成节点数、运行时间
    """
    # 1. 合法性和可解性检查
    valid, msg = is_valid_state(start_state)
    if not valid:
        print(f"❌ 初始状态不合法：{msg}")
        return None, 0, 0, 0.0

    solvable, inv_count, zero_row = is_solvable(start_state)
    if not solvable:
        print(f"❌ 该初始状态无解（逆序数：{inv_count}，空位行号（从下往上）：{zero_row}）")
        return None, 0, 0, 0.0

    start_time = time.time()

    # 2. 初始化节点和数据结构
    start_h = heuristic_func(start_state)
    start_node = Node(start_state, g=0, h=start_h)
    open_list = []
    heapq.heappush(open_list, start_node)

    # 开放集合：键为状态元组，值为最小g值（高效哈希）
    open_set = {start_node.get_state_key(): start_node.g}
    closed_set = set()  # 关闭集合：存储已处理的状态键

    expanded_nodes = 0  # 已扩展节点数
    generated_nodes = 1  # 已生成节点数

    # 3. A*主循环（增加超时和最大节点控制）
    while open_list:
        # 检查超时或超出最大扩展节点数
        if time.time() - start_time > max_time:
            print(f"⚠️ 算法运行超时（超过{max_time}秒），终止求解")
            return None, expanded_nodes, generated_nodes, time.time() - start_time
        if expanded_nodes >= max_nodes:
            print(f"⚠️ 扩展节点数超过{max_nodes}，终止求解")
            return None, expanded_nodes, generated_nodes, time.time() - start_time

        # 取出f值最小的节点
        current_node = heapq.heappop(open_list)
        current_key = current_node.get_state_key()
        expanded_nodes += 1

        # 到达目标状态
        if np.array_equal(current_node.state, goal_state):
            end_time = time.time()
            solution_path = reconstruct_path(current_node)
            return solution_path, expanded_nodes, generated_nodes, end_time - start_time

        # 跳过已处理的节点（避免重复扩展）
        if current_key in closed_set:
            continue
        closed_set.add(current_key)

        # 生成邻居节点
        for neighbor_state in get_neighbors(current_node):
            neighbor_node = Node(neighbor_state, parent=current_node, g=current_node.g + 1)
            neighbor_node.h = heuristic_func(neighbor_state)
            neighbor_node.f = neighbor_node.g + neighbor_node.h
            neighbor_key = neighbor_node.get_state_key()
            generated_nodes += 1

            # 跳过已处理的状态
            if neighbor_key in closed_set:
                continue

            # 优化：若邻居状态已在开放列表且g值不更小，跳过
            if neighbor_key in open_set:
                if neighbor_node.g >= open_set[neighbor_key]:
                    continue

            # 更新开放列表和开放集合
            open_set[neighbor_key] = neighbor_node.g
            heapq.heappush(open_list, neighbor_node)

    # 理论上不会执行到此处（可解性已预判）
    return None, expanded_nodes, generated_nodes, time.time() - start_time

# -------------------------- 结果可视化（ASCII动画+Matplotlib动画） --------------------------
def print_solution_text(solution_path):
    """文本形式打印求解路径（带ASCII动画效果）"""
    print("✅ 求解成功！")
    print(f"求解路径（共{len(solution_path) - 1}步）：")
    for i, state in enumerate(solution_path):
        print(f"\n步骤 {i}:")
        for row in state:
            print("| " + " | ".join(f"{x:2d}" if x != 0 else "  " for x in row) + " |")
        # 简单的ASCII动画延迟
        time.sleep(0.2)

def plot_solution_animation(solution_path, save_gif=False):
    """使用Matplotlib生成状态转换动画（可选保存为GIF）"""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_axis_off()
    frames = []

    # 生成每个步骤的帧
    for i, state in enumerate(solution_path):
        frame = ax.text(0.5, 0.9, f"步骤 {i}/{len(solution_path)-1}", ha="center", va="top", fontsize=14)
        # 绘制4x4网格
        for x in range(4):
            for y in range(4):
                val = state[x, y]
                rect = plt.Rectangle((y/4, 1 - (x+1)/4), 1/4, 1/4, fill=True, 
                                    color="white" if val == 0 else "#4CAF50", edgecolor="black", linewidth=2)
                ax.add_patch(rect)
                if val != 0:
                    text = ax.text(y/4 + 1/8, 1 - (x+1)/4 + 1/8, str(val), ha="center", va="center", 
                                  fontsize=16, color="white" if val != 0 else "black")
                    frames.append([frame, rect, text])
                else:
                    frames.append([frame, rect])

    # 创建动画
    ani = animation.ArtistAnimation(fig, frames, interval=500, blit=True, repeat_delay=1000)
    plt.title("十五数码问题求解过程", fontsize=16)
    
    # 保存为GIF（需要imageio库）
    if save_gif:
        gif_name = f"fifteen_puzzle_solution_{datetime.now().strftime('%Y%m%d%H%M%S')}.gif"
        ani.save(gif_name, writer='pillow', fps=2)
        print(f"🎬 动画已保存为：{gif_name}")
    
    plt.show()

# -------------------------- 批量测试功能 --------------------------
def batch_test(heuristic_funcs, test_states):
    """批量测试不同启发式函数在多个状态上的性能"""
    results = []
    for idx, state in enumerate(test_states):
        print(f"\n=== 测试实例 {idx+1} ===")
        for func in heuristic_funcs:
            path, expanded, generated, runtime = a_star_solver(state, heuristic_func=func)
            results.append({
                "state_idx": idx+1,
                "heuristic": func.__name__,
                "solved": path is not None,
                "steps": len(path)-1 if path else 0,
                "expanded_nodes": expanded,
                "generated_nodes": generated,
                "runtime": runtime
            })
    # 打印测试报告
    print("\n=== 批量测试报告 ===")
    for res in results:
        print(f"实例{res['state_idx']} | 启发式：{res['heuristic']} | 求解：{res['solved']} | "
              f"步数：{res['steps']} | 扩展节点：{res['expanded_nodes']} | 运行时间：{res['runtime']:.4f}秒")
    return results

# -------------------------- 主函数（增强用户交互） --------------------------
def main():
    print("===== 十五数码问题A*求解器 =====")
    print("请选择操作：")
    print("1. 手动输入初始状态")
    print("2. 随机生成初始状态")
    print("3. 批量测试不同启发式函数")
    choice = input("输入选项（1/2/3）：").strip()

    # 选择启发式函数
    print("\n请选择启发式函数：")
    print("1. 曼哈顿距离")
    print("2. 不在位元素个数")
    print("3. 曼哈顿距离+线性冲突")
    heuristic_choice = input("输入选项（1/2/3）：").strip()
    heuristic_map = {
        "1": manhattan_distance,
        "2": misplaced_tiles,
        "3": manhattan_with_linear_conflict
    }
    heuristic_func = heuristic_map.get(heuristic_choice, manhattan_distance)

    # 1. 手动输入初始状态
    if choice == "1":
        print("\n请输入4×4的初始状态（每行4个数字，用空格分隔，0表示空位）：")
        state_rows = []
        for i in range(4):
            while True:
                row = input(f"第{i+1}行：").strip()
                try:
                    row_nums = list(map(int, row.split()))
                    if len(row_nums) == 4:
                        state_rows.append(row_nums)
                        break
                    else:
                        print("每行必须输入4个数字，请重新输入")
                except ValueError:
                    print("请输入整数数字，用空格分隔")
        start_state = np.array(state_rows)

    # 2. 随机生成初始状态
    elif choice == "2":
        print("\n正在生成随机可解的初始状态...")
        start_state = generate_random_state()
        print("生成的初始状态：")
        print(start_state)

    # 3. 批量测试
    elif choice == "3":
        print("\n正在生成3个随机测试状态...")
        test_states = [generate_random_state() for _ in range(3)]
        heuristic_funcs = [manhattan_distance, misplaced_tiles, manhattan_with_linear_conflict]
        batch_test(heuristic_funcs, test_states)
        return

    else:
        print("无效选项，退出程序")
        return

    # 调用A*求解
    solution_path, expanded_nodes, generated_nodes, runtime = a_star_solver(
        start_state, heuristic_func=heuristic_func
    )

    # 输出结果
    if solution_path:
        print_solution_text(solution_path)
        print(f"\n=== 性能统计 ===")
        print(f"扩展节点数: {expanded_nodes}")
        print(f"生成节点数: {generated_nodes}")
        print(f"运行时间: {runtime:.8f} 秒")
        print(f"最优步数: {len(solution_path) - 1}")
        
        # 可视化选择
        vis_choice = input("\n是否生成动画可视化？（y/n）：").strip()
        if vis_choice.lower() == "y":
            plot_solution_animation(solution_path, save_gif=True)

if __name__ == "__main__":
    main()
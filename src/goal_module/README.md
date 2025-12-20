# Goal Module

这是一个用于发送导航目标点的 ROS 1 功能包。它封装了 `move_base` 的 Action Client，简化了导航调用的过程。

## 功能

- 发送 (x, y, theta) 目标点到 `move_base`。
- 等待导航完成并返回结果。

## 依赖

- ROS 1 (Noetic/Melodic)
- `move_base`
- `actionlib`

## 接口

### Python API

```python
from goal_module import goto

# 发送导航目标点 (x, y, theta)
# theta 为目标朝向 (弧度)
result = goto(1.0, 2.0, 0.0)
print(result)
```

### 返回值

函数返回一个字典：

```python
{
    "success": bool,  # 是否成功到达目标点
    "message": str    # 状态信息或错误描述
}
```

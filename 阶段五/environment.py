"""阶段五：二维网格环境，只负责真实的单步状态转移。

从 ../python_only_project/main.py 提取移动与边界规则。
坐标采用数学方向：右为 +x，上为 +y；不是屏幕向下为 +y。
"""
from enum import IntEnum
from numbers import Integral


class Action(IntEnum):
    STAY = 0
    UP = 1
    DOWN = 2
    LEFT = 3
    RIGHT = 4


DELTAS = {
    Action.STAY: (0, 0),
    Action.UP: (0, 1),
    Action.DOWN: (0, -1),
    Action.LEFT: (-1, 0),
    Action.RIGHT: (1, 0),
}


class GridWorld:
    """固定大小、无障碍、无噪声网格；状态是整数坐标 (x, y)。

这里学习位置转移，不设置目标、奖励和到达目标终止条件。
每段采集轨迹的长度由 data.py 控制。若恢复原项目的任务结束规则，
应在 done 后 reset，并在生成配置中记录该变化。
"""

    def __init__(self, width: int = 7, height: int = 7):
        for name, size in (("width", width), ("height", height)):
            if isinstance(size, bool) or not isinstance(size, Integral) or size < 2:
                raise ValueError(f"{name} must be an integer >= 2")
        self.width, self.height = int(width), int(height)
        self.position = (0, 0)

    def check_state(self, state):
        if len(state) != 2:
            raise ValueError("state must contain exactly x and y")
        x, y = state
        if any(isinstance(v, bool) or not isinstance(v, Integral) for v in state):
            raise ValueError("raw coordinates must be integers")
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise ValueError("state is outside the grid")
        return int(x), int(y)

    def reset(self, state=(0, 0)):
        self.position = self.check_state(state)
        return self.position

    def transition(self, state, action):
        """纯函数式查询：不修改环境，供数据检查和后续单元测试使用。"""
        x, y = self.check_state(state)
        if isinstance(action, bool) or not isinstance(action, Integral):
            raise ValueError("action must be an integer in [0, 4]")
        try:
            action = Action(action)
        except ValueError as error:
            raise ValueError("action must be an integer in [0, 4]") from error
        dx, dy = DELTAS[action]
        next_x = min(self.width - 1, max(0, x + dx))
        next_y = min(self.height - 1, max(0, y + dy))
        return next_x, next_y

    def step(self, action):
        self.position = self.transition(self.position, action)
        return self.position


if __name__ == "__main__":
    env = GridWorld()
    print("reset:", env.reset((2, 3)))
    print("RIGHT:", env.step(Action.RIGHT))  # (3, 3)
    env.reset((6, 3))
    print("RIGHT at edge:", env.step(Action.RIGHT))  # (6, 3)

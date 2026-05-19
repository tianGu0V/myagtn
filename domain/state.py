from enum import Enum


class State(Enum):
    """Agent 运行状态机枚举"""
    IDLE = "idle"          # 初始化完成，未开始
    RUNNING = "running"    # 思考/工具调用中
    DONE = "done"          # 成功结束
    ERROR = "error"        # 发生不可恢复错误

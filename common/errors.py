class GestureRecogError(Exception):
    """项目基础异常。"""


class ConfigError(GestureRecogError):
    """配置文件缺失、字段不完整或数值不合法。"""


class ModelNotReadyError(GestureRecogError):
    """真实模型权重或训练依赖未就绪，禁止伪造识别结果。"""


class TransportError(GestureRecogError):
    """串口或模拟传输打开、读写、关闭失败。"""

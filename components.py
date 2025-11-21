import os
import asyncio

class Object:
    def __init__(
        self,
        name: str,
        num_context_tokens: int,
        size: float,
        rate: float = 0.0,
        rate_score: dict | None = None,
    ):
        """
        name: 唯一标识
        size: 原始大小 (GB)
        rate: 压缩率 (0=不压缩，0.5=压50%)
        context_tokens: 全量 tokens，不考虑压缩
        rate_score: 字典 {rate: score}，记录不同压缩率下的得分
        """
        self.name = name
        self.size = size
        self.rate = rate
        self.device = None  # 'cpu' / 'ssd' / 'remote'
        self.rate_score = rate_score if rate_score is not None else {}
        self.num_context_tokens = num_context_tokens

    @property
    def effective_size(self) -> float:
        """考虑压缩之后真实占用大小 (GB)。"""
        return self.size * (1.0 - self.rate)


class StorageManager:
    def __init__(self):
        # 容量 (GB)
        self.cpu_size = 0.8
        self.ssd_size = 8.0
        # remote 无限容量，这里只做统计，不做约束
        self.cpu_used = 0.0
        self.ssd_used = 0.0
        self.remote_used = 0.0

        self.cpu_objects = {}     # name -> Object
        self.ssd_objects = {}     # name -> Object
        self.remote_objects = {}  # name -> Object
        self.storages = {}        # 全局表：name -> Object

        self._lock = asyncio.Lock()

    # ---------- low-level: 只做操作 & 更新 size，不负责策略 ----------

    def insert(self, obj: Object, device: str, rate: float | None = None):
        """
        低层操作：把一个“新对象”放到指定 device，并更新 used 容量。
        - 不做容量检查
        - 不做策略
        - 如果传入 rate，则覆盖 obj.rate

        注意：如果同名对象已经存在，会报错；更新请用 change()。
        """
        if obj.name in self.storages:
            raise ValueError(f"Object {obj.name} already exists; use change() instead.")

        # Compress the object
        if rate is not None:
            obj.rate = rate

        obj.device = device
        eff = obj.effective_size

        if device == "cpu":
            self.cpu_objects[obj.name] = obj
            self.cpu_used += eff
        elif device == "ssd":
            self.ssd_objects[obj.name] = obj
            self.ssd_used += eff
        elif device == "remote":
            self.remote_objects[obj.name] = obj
            self.remote_used += eff
        else:
            raise ValueError(f"Unknown device: {device!r}")

        self.storages[obj.name] = obj
        return obj

    def change(self, name: str, device: str | None = None, rate: float | None = None):
        """
        低层操作：更新已有对象的 device / rate，并同步更新各层 used 容量。
        - device / rate 任意一个可以为 None，表示“不改这个字段”
        - 不做容量检查，不做策略。

        返回更新后的 Object；如果找不到该 name 则返回 None。
        """
        obj = self.storages.get(name)
        if obj is None:
            return None

        # 旧占用
        old_eff = obj.effective_size
        old_device = obj.device

        # 从旧层移除占用
        if old_device == "cpu":
            self.cpu_used -= old_eff
            self.cpu_objects.pop(name, None)
        elif old_device == "ssd":
            self.ssd_used -= old_eff
            self.ssd_objects.pop(name, None)
        elif old_device == "remote":
            self.remote_used -= old_eff
            self.remote_objects.pop(name, None)

        # 更新属性 (contains compression)
        if rate is not None:
            obj.rate = rate
        if device is None:
            device = old_device
        obj.device = device

        # 新占用
        new_eff = obj.effective_size

        # 挂到新层
        if device == "cpu":
            self.cpu_objects[name] = obj
            self.cpu_used += new_eff
        elif device == "ssd":
            self.ssd_objects[name] = obj
            self.ssd_used += new_eff
        elif device == "remote":
            self.remote_objects[name] = obj
            self.remote_used += new_eff
        else:
            raise ValueError(f"Unknown device: {device!r}")

        return obj

    # ---------- policy: TODO: Replace with real policy later ----------

    def policy(self, obj: Object):
        """
        当前 dummy 策略：
          - 一律压缩率=0.5
          - 一律放到 CPU
        """
        return self.insert(obj, device="cpu", rate=0.5)

    # ---------- existence check + record + lazy create ----------

    async def get_or_create(
        self,
        name: str,
        num_context_tokens: int,
        rate_score: dict | None = None,
    ) -> tuple[bool, tuple[float, str]]:
        """
        原子操作：
          - 如果已存在：hit=True，返回已有 (rate, device)
          - 如果不存在：创建、放置，hit=False，返回新 (rate, device)
        """
        obj = self.storages.get(name)
        if obj is not None:
            # 已经有了，直接返回
            return True, (obj.rate, obj.device)

        async with self._lock:
            # MISS -> 创建并放置
            size = kv_cache_calculator(num_context_tokens)
            obj = Object(
                name=name,
                size=size,
                num_context_tokens=num_context_tokens,
                rate=0.0,
                rate_score=rate_score,
            )
            self.policy(obj)  # policy 里调用 insert

            return False, (obj.rate, obj.device)

def kv_cache_calculator(length: int) -> float:
    model = os.getenv("MODEL", "meta-llama/Llama-3.1-8B-Instruct")
    if model == "meta-llama/Llama-3.1-8B-Instruct":
        gb_per_token = 0.1221 / 1000  # GB
    total_gb = length * gb_per_token
    return total_gb

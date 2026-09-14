# memory_manager.py
from typing import Any, Dict, List, Optional, Callable
class MemoryManager:
    """管理对话历史，并支持可选的系统提示词。"""

    # --- 修改：system_prompt现在是可选的，默认为None ---
    def __init__(self, system_prompt: Optional[str] = None, stateful: bool = False):
        """
        初始化MemoryManager。

        参数：
            system_prompt (Optional[str]): 初始系统提示词。如果为None或空，
                                           则不使用系统提示词。
            stateful (bool): 是否存储对话历史。
        """
        self.system_prompt = system_prompt
        self.stateful = stateful
        self._conversation_history: List[Dict[str, Any]] = []

        # --- 修改：有条件地添加系统提示词 ---
        # 仅在提供了非空提示词时才添加系统消息。
        if self.system_prompt:
            self._conversation_history.append({"role": 'system', "content": self.system_prompt})

    def append_message(self, msg: Dict[str, Any]):
        if not self.stateful:
            self.reset_conversation()
        self._conversation_history.append(msg)

    def reset_conversation(self):
        """重置对话历史，保留初始系统提示词（如果存在）。"""
        self._conversation_history = []
        # --- 修改：在重置时有条件地重新添加系统提示词 ---
        if self.system_prompt:
            self._conversation_history.append({"role": "system", "content": self.system_prompt})

    def get_conversation_history(self) -> List[Dict[str, Any]]:
        return self._conversation_history
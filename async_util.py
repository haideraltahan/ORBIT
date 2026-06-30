import asyncio
from collections import deque


class AsyncClass:
    def __init__(self, task_count=5):
        self.task_count = task_count
        self.running = set()
        self.waiting = deque()

    @property
    def running_task_count(self):
        return len(self.running)

    def add_task(self, job_func):
        if len(self.running) >= self.task_count:
            self.waiting.append(job_func)
        else:
            self._start_task(job_func)

    def _start_task(self, job_func):
        self.running.add(job_func)
        asyncio.create_task(self._task(job_func))

    async def _task(self, job_func):
        try:
            return await job_func
        finally:
            self.running.remove(job_func)
            if self.waiting:
                job_func_tmp = self.waiting.popleft()
                self._start_task(job_func_tmp)

from abc import ABC, abstractmethod


class AbstractModel(ABC):
    @abstractmethod
    def forward_batch(self, images):
        pass

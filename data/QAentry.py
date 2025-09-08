

class QAEntry:
    def __init__(self, raw: dict):
        # assign every key as an attribute
        self.raw = raw
        for k, v in raw.items():
            setattr(self, k, v)

    def to_dict(self):
        # convert attributes back to dict
        return self.__dict__

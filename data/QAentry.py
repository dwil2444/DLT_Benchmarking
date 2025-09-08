

class QAEntry:
    def __init__(self, **kwargs):
        # assign every key as an attribute
        for k, v in kwargs.items():
            setattr(self, k, v)

    def to_dict(self):
        # convert attributes back to dict
        return self.__dict__

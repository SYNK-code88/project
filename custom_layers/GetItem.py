from tensorflow.keras.layers import Layer

class GetItem(Layer):
    def __init__(self, index, **kwargs):
        super(GetItem, self).__init__(**kwargs)
        self.index = index

    def call(self, inputs):
        return inputs[self.index]

    def get_config(self):
        config = super(GetItem, self).get_config()
        config.update({"index": self.index})
        return config

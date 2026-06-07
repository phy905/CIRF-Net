MODEL_REGISTRY = {}


def register_model(name_or_cls=None):

    def decorator(cls):
        name = cls.__name__
        MODEL_REGISTRY[name] = cls

        if isinstance(name_or_cls, str):
            alias = name_or_cls
            if alias in MODEL_REGISTRY:
                raise ValueError(f"Model alias duplicate registration: {alias}")
            MODEL_REGISTRY[alias] = cls
        return cls

    if callable(name_or_cls):
        return decorator(name_or_cls)
    return decorator


def get_model(name):
    if name not in MODEL_REGISTRY:
        raise KeyError(f"The model named '{name}' was not found. Please confirm if it has been registered.")
    return MODEL_REGISTRY[name]


def list_models():
    return list(MODEL_REGISTRY.keys())


if __name__ == "__main__":
    from models.registry import list_models, get_model

    print(list_models())
    model = get_model("LSTMMambaLightModel")
    print(model(enc_in=7, input_size=64, pred_steps=12))

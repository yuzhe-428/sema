def get_model(model_name, args):
    name = model_name.lower()
    if name == "sema":
        from models.sema import Learner
        return Learner(args)
    else:
        raise NotImplementedError("目前仅支持 SEMA 模型重构")
import pickle


class Params(pickle.Unpickler):
    def find_class(self, module, name):
        if (module,name) not in {("numpy","ndarray"),("numpy","dtype"),("numpy.core.multiarray","_reconstruct")}:
            raise pickle.UnpicklingError((module,name))
        return super().find_class(module,name)
